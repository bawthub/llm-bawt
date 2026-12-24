"""Codex bridge: Redis command listener + Codex SDK event translator.

Mirrors ``src/claude_code_bridge/bridge.py`` but talks to the OpenAI Codex
SDK (``openai_codex_sdk``) instead of the Claude Agent SDK. Architectural
decisions are documented in the project's contextPrompt and the section
headers below.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from pathlib import Path

from agent_bridge.publisher import RedisPublisher
from agent_bridge.session_queue import SessionQueue

from .transport import CodexTransport, validate_auth_json
from .rollout_usage import RolloutUsageReader
from ._bridge_helpers import (
    _ModelInfoCache,
)
from .session_ops import CodexSessionMixin
from .command_ops import CodexCommandMixin
from .event_ops import CodexEventMixin

logger = logging.getLogger(__name__)

# --- Bridge -----------------------------------------------------------------


class CodexBridge(
    CodexSessionMixin,
    CodexCommandMixin,
    CodexEventMixin,
):
    """Reads chat.send commands from Redis, runs them through the Codex
    SDK, and publishes AgentEvent-formatted results back to Redis."""

    DEFAULT_REQUEST_TIMEOUT = 900

    # TASK-209: cache cleanup parameters
    _CLEANUP_INTERVAL = 6 * 3600  # every 6 hours
    _CACHE_MAX_AGE = 24 * 3600
    _CACHE_DIRS = (
        "cache",
        "log",
        "tmp",
        ".tmp",
        "shell_snapshots",
    )
    # auth/config files we never delete:
    _PRESERVE_FILENAMES = frozenset(
        {"auth.json", "config.toml", "installation_id", "version.json"}
    )

    def __init__(
        self,
        publisher: RedisPublisher,
        *,
        backend_name: str = "codex",
        app_api_url: str = "",
        default_model: str = "gpt-5.4",
        cwd: str = "/home/bridge/dev",
        codex_bin: str | None = None,
        request_timeout: float | None = None,
    ) -> None:
        self._publisher = publisher
        self._backend_name = backend_name
        self._app_api_url = app_api_url
        self._default_model = default_model
        self._cwd = cwd
        self._request_timeout = request_timeout or self.DEFAULT_REQUEST_TIMEOUT
        self._command_task: asyncio.Task | None = None
        self._cleanup_task: asyncio.Task | None = None
        self._redis = None
        self._session_queue = SessionQueue()
        self._transport = CodexTransport(codex_bin=codex_bin)
        self._model_info = _ModelInfoCache(app_api_url)
        self._rollout_usage = RolloutUsageReader()
        # request_id → frontend user-message UUID, populated in _handle_send
        # and read by _publish_event so every emitted AgentEvent (tool_*,
        # assistant_*, etc.) carries the originating message id.  Cleared on
        # the end of the send.
        self._trigger_message_ids: dict[str, str] = {}

    # ----- Public properties (used by __main__ for log lines) -------------

    @property
    def default_model(self) -> str:
        return self._default_model

    @property
    def cwd(self) -> str:
        return self._cwd

    # ----- Lifecycle ------------------------------------------------------

    async def start(self) -> None:
        await super().start()
        self._cleanup_task = asyncio.create_task(self._periodic_cache_cleanup())

    async def stop(self) -> None:
        for task in (self._command_task, self._cleanup_task):
            if task:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        self._transport.reset()
        self._publisher.close()
        logger.info("CodexBridge stopped")

    # ----- TASK-204: supervisor / self-heal -------------------------------

    def _ensure_codex(self):
        """Return the shared ``Codex`` SDK handle (lazy-built on first use)."""
        return self._transport.ensure_codex()

    def _supervisor_teardown(self) -> None:
        """Drop the cached ``Codex`` so the next ensure rebuilds.

        Re-validates auth.json defensively — useful when a fresh
        ``codex login`` is the recovery path. The codex Rust binary is
        spawned per-turn, so there's no subprocess to kill here; the next
        ``run_streamed`` will pick up the rewritten ``auth.json`` on disk.
        """
        try:
            validate_auth_json()
        except RuntimeError as e:
            logger.warning("auth.json still invalid during teardown: %s", e)
        self._transport.reset()

    # ----- TASK-209: cache cleanup --------------------------------------

    async def _periodic_cache_cleanup(self) -> None:
        codex_dir = Path.home() / ".codex"
        sessions_dir = codex_dir / "sessions"
        while True:
            try:
                await asyncio.sleep(self._CLEANUP_INTERVAL)
                now = time.time()
                total_removed = 0

                # Per-name top-level dirs to prune
                for dirname in self._CACHE_DIRS:
                    cache_path = codex_dir / dirname
                    if not cache_path.is_dir():
                        continue
                    for entry in cache_path.iterdir():
                        if entry.name in self._PRESERVE_FILENAMES:
                            continue
                        try:
                            age = now - entry.stat().st_mtime
                            if age > self._CACHE_MAX_AGE:
                                if entry.is_dir():
                                    shutil.rmtree(entry, ignore_errors=True)
                                else:
                                    entry.unlink()
                                total_removed += 1
                        except OSError:
                            pass

                # NEVER prune rollout JSONLs under sessions/YYYY/MM/DD/*.jsonl.
                # They are the transcripts `resume=` replays — each thread's
                # memory. A 24h sweep here lobotomizes any thread idle for a
                # day (same bug as the claude-code bridge, fixed together).
                    # Best-effort empty-dir cleanup
                    self._prune_empty_dirs(sessions_dir)

                if total_removed:
                    logger.info(
                        "Cache cleanup: removed %d stale entries", total_removed,
                    )

            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Cache cleanup error")

    @staticmethod
    def _prune_empty_dirs(root: Path) -> None:
        # Walk bottom-up; rmdir empty leaves.
        for path in sorted(root.rglob("*"), reverse=True):
            try:
                if path.is_dir() and not any(path.iterdir()):
                    path.rmdir()
            except OSError:
                pass
