"""Claude Code bridge: Redis command listener + Agent SDK event translator."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

from agent_bridge.abort_contract import HOST_SHUTDOWN
from agent_bridge.publisher import RedisPublisher
from agent_bridge.run_contract import TeardownReport
from agent_bridge.session_queue import SessionQueue
from .session_ops import ClaudeSessionMixin
from .event_ops import ClaudeEventMixin
from ._bridge_helpers import _get_fresh_oauth_token as _get_fresh_oauth_token  # facade re-export for __main__
from .command_ops import ClaudeCommandMixin
from .run_terminal import RunTerminalLatch
from .proxy_runs import ProxyRuns
from .send_handler import ClaudeSendMixin
from .tool_approvals import ToolApprovals
from .tool_hooks import ClaudeToolHooksMixin
from .workspace_turn import Workspace

logger = logging.getLogger(__name__)


class ClaudeCodeBridge(
    ClaudeSessionMixin,
    ClaudeToolHooksMixin,
    ClaudeEventMixin,
    ClaudeCommandMixin,
    ClaudeSendMixin,
):
    """Reads chat.send commands from Redis, runs them through the Claude Agent
    SDK, and publishes AgentEvent-formatted results back to Redis."""

    # Default timeout for a single query() call (seconds).
    # The CLI's internal API_TIMEOUT_MS is 600s; we cut shorter to fail fast.
    DEFAULT_REQUEST_TIMEOUT = 300

    def __init__(
        self,
        publisher: RedisPublisher,
        *,
        backend_name: str = "claude-code",
        app_api_url: str = "",
        cwd: str = "/home/bridge/dev",
        permission_mode: str = "bypassPermissions",
        add_dirs: list[str] | None = None,
        request_timeout: float | None = None,
    ) -> None:
        self._publisher = publisher
        self._backend_name = backend_name
        self._app_api_url = app_api_url
        self._cwd = cwd
        self._permission_mode = permission_mode
        self._add_dirs = add_dirs or []
        self._request_timeout = request_timeout or self.DEFAULT_REQUEST_TIMEOUT
        self._cleanup_task: asyncio.Task | None = None
        self._redis = None  # set in _command_listener
        # Shared session queue — serializes sends per session and tracks
        # active tasks for abort support.
        self._session_queue = SessionQueue()
        # request_id → frontend user-message UUID, populated in _handle_send
        # and read by _publish_event so every emitted AgentEvent (tool_*,
        # assistant_*, etc.) carries the originating message id.
        # _forget_request drops this and the other per-request entries below.
        self._trigger_message_ids: dict[str, str] = {}
        self.proxy = ProxyRuns(app_api_url=app_api_url, publish_event=self._publish_event)
        self.approvals = ToolApprovals(
            backend_name=backend_name, app_api_url=app_api_url, cwd=cwd,
            publish_event=self._publish_event,
        )
        # (model, compact setting) -> the limits the CLI last reported (TASK-3780).
        self._native_limits: dict[tuple[str, int | None], dict] = {}
        # request_id -> RunTeardown of its live SDK client (TASK-1232 P4), so
        # chat.abort can await the send-owned teardown instead of disconnecting.
        self._run_teardowns: dict[str, Any] = {}
        # request_id -> RunTerminalLatch of each admitted send (TASK-1233), so
        # host shutdown can publish a done a teardown is still holding back.
        self._run_terminals: dict[str, RunTerminalLatch] = {}
        # Tool-use id -> Future for a live AskUserQuestion on this process.
        # Only the matching command may resolve it; cleaned up on timeout/abort.
        # Result: dict = native answers (allow), str = deny text (dismissal).
        self._pending_question_futures: dict[str, tuple[str, asyncio.Future[str | dict]]] = {}
        # Where locked turns run, on an install that has it; set before the first command.
        self.workspace: Workspace | None = None
        self._forgetting = asyncio.Lock()
        # Load MCP servers from settings file
        self._mcp_servers = self._load_mcp_servers()

    @staticmethod
    def _model_provider_prefix(model: str) -> str | None:
        """Return the provider prefix if ``model`` is a proxy-routed name
        (``"<provider>/<upstream>"`` where provider is registered), else None."""
        if not model or "/" not in model:
            return None
        provider, _, upstream = model.partition("/")
        if not provider or not upstream:
            return None
        # Local import keeps the proxy subpackage off the bridge's import
        # graph until needed (it pulls in openai, fastapi, etc.).
        from .proxy.adapters import REGISTRY

        return provider if provider in REGISTRY else None

    def _load_mcp_servers(self) -> dict:
        """Load MCP server configs from ~/.claude/settings.json."""
        settings_path = Path.home() / ".claude" / "settings.json"
        try:
            if settings_path.exists():
                data = json.loads(settings_path.read_text())
                servers = data.get("mcpServers", {})
                if servers:
                    logger.info("Loaded MCP servers from settings: %s", list(servers.keys()))
                    return servers
        except Exception as e:
            logger.warning("Failed to load MCP servers from %s: %s", settings_path, e)
        return {}

    # ----- Periodic cache cleanup -----

    _CLEANUP_INTERVAL = 6 * 3600  # every 6 hours
    _CACHE_DIRS = ("shell-snapshots", "file-history", "debug", "paste-cache")
    _CACHE_MAX_AGE = 24 * 3600  # delete files older than 24h

    async def _periodic_cache_cleanup(self) -> None:
        """Periodically prune ~/.claude/ cache dirs to prevent unbounded growth."""
        import shutil

        claude_dir = Path.home() / ".claude"
        while True:
            try:
                await asyncio.sleep(self._CLEANUP_INTERVAL)
                now = time.time()
                total_removed = 0

                for dirname in self._CACHE_DIRS:
                    cache_path = claude_dir / dirname
                    if not cache_path.is_dir():
                        continue
                    for entry in cache_path.iterdir():
                        try:
                            age = now - entry.stat().st_mtime
                            if age > self._CACHE_MAX_AGE:
                                if entry.is_dir():
                                    shutil.rmtree(entry)
                                else:
                                    entry.unlink()
                                total_removed += 1
                        except OSError:
                            pass

                # NEVER prune ~/.claude/projects/**/*.jsonl here. Those are the
                # SDK transcripts that `resume=` replays — they ARE each
                # thread's memory (see reference/agent-system-prompt.md). A
                # 24h sweep here silently lobotomized every thread idle for a
                # day ("No conversation found with session ID" → cold-start
                # with no seed). Retention must first detach the thread
                # (POST /v1/sessions/release-agent-sessions), so that it
                # reopens seeded from its history, and only then delete.

                if total_removed:
                    logger.info("Cache cleanup: removed %d stale entries", total_removed)

            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Cache cleanup error")

    async def start(self) -> None:
        await super().start()
        self._cleanup_task = asyncio.create_task(self._periodic_cache_cleanup())

    # Bounded wait for host-shutdown-cancelled sends to publish their
    # terminal events. Only a host-shutdown cancel publishes ASSISTANT_DONE +
    # done before its bounded run teardown (run_teardown.py, run_terminal.py);
    # every other end publishes done after it. So this only needs to cover
    # that first step; it must stay well inside Docker's 10s stop grace. A
    # send already past its stream (finished or user-Stopped, now tearing
    # down) gets the same grace, then a done with exited=false if its
    # teardown is still running.
    SHUTDOWN_SEND_GRACE_SECONDS = 5.0

    async def _cancel_sends_for_shutdown(self) -> None:
        """TASK-1231B: cancel queued/running sends as ``host_shutdown``.

        Runs after the command listener stops (so no new send can register
        behind ``cancel_all``) and before the publisher closes. Otherwise the
        sends are only cancelled by ``asyncio.run``'s teardown, after the
        publisher is closed, and are stamped like a user Stop.
        """
        tasks = set(self._session_queue.cancel_all(cause=HOST_SHUTDOWN))
        # cancel_all skips a send already being cancelled (a user Stop now in
        # its teardown); its done is still owed, so the grace covers it too.
        tasks.update(
            terminal.owner for terminal in self._run_terminals.values()
            if not terminal.published and terminal.owner is not None
        )
        pending: set[asyncio.Task] = set()
        if tasks:
            _done, pending = await asyncio.wait(
                tasks, timeout=self.SHUTDOWN_SEND_GRACE_SECONDS,
            )
        if pending:
            logger.warning(
                "%d send(s) still cleaning up after %.0fs shutdown grace",
                len(pending), self.SHUTDOWN_SEND_GRACE_SECONDS,
            )
        # A send whose stream had already ended (it finished or was Stopped)
        # is now in its bounded teardown, which a shutdown cannot cut short
        # (PE1). Its done must not wait on it past the publisher's close:
        # teardown was attempted and has not proven an exit.
        for request_id, terminal in list(self._run_terminals.items()):
            if not terminal.published:
                logger.warning("Publishing done for %s before its teardown finished", request_id)
                terminal.publish(TeardownReport(exited=False))

    async def stop(self) -> None:
        # Single-flight: __main__ awaits stop() while run_forever's finally
        # also calls it. A second caller must not close the listener and
        # publisher while the first is still waiting on shutdown publication.
        if self._stopping is None:
            self._stopping = asyncio.ensure_future(self._stop_once())
        await asyncio.shield(self._stopping)

    async def _stop_once(self) -> None:
        # Listener first: a chat.send read during the shutdown grace would
        # otherwise register after cancel_all and outlive the publisher.
        await self._cancel_and_wait(self._command_task)
        await self._cancel_sends_for_shutdown()
        for task in (self._cleanup_task, self.approvals.reload_task):
            await self._cancel_and_wait(task)
        self._publisher.close()
        logger.info("ClaudeCodeBridge stopped")

    @staticmethod
    async def _cancel_and_wait(task: asyncio.Task | None) -> None:
        if task:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
