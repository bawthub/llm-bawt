"""Standalone Codex bridge service.

Usage:
    python -m codex_bridge

Environment:
    LLM_BAWT_REDIS_URL              — Redis connection; falls back to REDIS_URL, then redis://localhost:6379/0
    LLM_BAWT_API_URL                — main app base URL for /v1/bots calls
    CODEX_AUTH_PATH                 — auth.json path (default /home/bridge/.codex/auth.json)
    CODEX_HOME                      — exported as CODEX_HOME for the SDK (default /home/bridge/.codex)
    CODEX_MODEL                     — default model when chat.send omits it
    CODEX_BACKEND_NAME              — backend filter on commands stream (default 'codex')
    CODEX_BRIDGE_HEALTH_PORT        — HTTP port for /health + /models (default 8682)
    CODEX_BRIDGE_LOG_LEVEL          — log level (default INFO)
    CODEX_BRIDGE_REQUEST_TIMEOUT    — per-call SDK timeout, seconds (default 900)
    CODEX_BRIDGE_CWD                — codex thread cwd (default /home/bridge/dev)
    CODEX_BIN                       — explicit codex binary path (default bundled)
    CODEX_LOCAL_PLUGINS_ENABLED     — stage repo-managed local plugins into ~/.agents + ~/plugins
    CODEX_LOCAL_PLUGINS_SRC         — source mapping root (default /home/bridge/dev/agent-skills/codex)
    CODEX_DEV_ROOT                  — dev root used to resolve repo-managed skills (default /home/bridge/dev)
    CODEX_BAWTHUB_MCP_URL           — BawtHub MCP endpoint for Codex tools (default http://app:8001/mcp)
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
from pathlib import Path

from agent_bridge.bridge_shell import wait_for_shutdown
from agent_bridge.chatgpt_models import (
    CHATGPT_MODELS_CLIENT_VERSION,
    parse_chatgpt_models,
)
from agent_bridge.publisher import RedisPublisher
from agent_bridge.health_http import serve_health

from .auth_broker import ensure_auth_file
from .bridge import CodexBridge
from .exec_patch import install as install_exec_patch
from .local_plugins import install_repo_local_plugins
from .parser_patch import install as install_parser_patch
from .transport import auth_path, scrub_api_key_env, validate_auth_json

logger = logging.getLogger("codex_bridge")


# Fallback client version if the codex binary can't be probed. The backend
# hard-requires the ``client_version`` query param and HIDES models whose
# ``minimal_client_version`` exceeds it — so reporting a version below what the
# installed binary actually is would silently drop newer models (e.g. gpt-5.6
# needs >=0.144.0). We derive the real version from the binary at runtime so the
# listing always matches what turns can actually run; this is only the floor,
# shared with the app's own ChatGPT discovery (agent_bridge.chatgpt_models).
_CODEX_CLIENT_VERSION_FALLBACK = CHATGPT_MODELS_CLIENT_VERSION


async def _codex_client_version() -> str:
    """Report the installed codex CLI version to the backend's /models gate.

    Order: explicit ``CODEX_CLIENT_VERSION`` env override → the real binary's
    ``--version`` (so a host ``npm update @openai/codex`` auto-unlocks newer
    models with no code/env change) → a sane fallback. Never fake a version the
    binary can't back up: the backend would list models the 5.5-era binary
    can't actually run.
    """
    override = os.getenv("CODEX_CLIENT_VERSION")
    if override:
        return override.strip()
    bin_path = os.getenv("CODEX_BIN") or "codex"
    try:
        proc = await asyncio.create_subprocess_exec(
            bin_path, "--version",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=10.0)
        # Output looks like "codex-cli 0.141.0" — take the trailing token.
        token = out.decode().strip().split()[-1]
        if token and token[0].isdigit():
            return token
    except Exception:  # binary missing, timeout, odd output
        pass
    return _CODEX_CLIENT_VERSION_FALLBACK


async def _fetch_codex_models() -> list[dict]:
    """Return live Codex models for the authenticated ChatGPT plan.

    Source of truth is the codex backend's own ``/models`` endpoint — the exact
    surface the codex CLI hits — reached over plain HTTP with the ChatGPT OAuth
    bearer. We deliberately do NOT use the SDK: the installed package is
    ``openai_codex_sdk`` and its ``Codex`` class exposes no ``models()`` method,
    so the old ``from openai_codex import AsyncCodex`` path always 503'd and the
    app silently fell back to a stale hardcoded catalog.

    The proxy's ``OpenAIChatGPTAdapter`` handles token load + auto-refresh and
    supplies the mandatory ``chatgpt-account-id`` header. Returns dicts carrying
    ``id`` and ``context_window`` (hidden models are filtered out) through the
    parser shared with the app's own ChatGPT discovery
    (``agent_bridge.chatgpt_models``), so both sides shape rows identically.
    """
    import httpx
    from agent_bridge.shared_tls import shared_tls

    from claude_code_bridge.proxy.adapters.openai_chatgpt import (
        OpenAIChatGPTAdapter,
    )

    adapter = OpenAIChatGPTAdapter()
    bearer, base_url = await adapter.authorize()
    headers = {"Authorization": f"Bearer {bearer}", **adapter.extra_headers({})}
    client_version = await _codex_client_version()

    async with httpx.AsyncClient(verify=shared_tls(), timeout=20.0) as client:
        resp = await client.get(
            f"{base_url.rstrip('/')}/models",
            params={"client_version": client_version},
            headers=headers,
        )
    resp.raise_for_status()
    return parse_chatgpt_models(resp.json())


async def _health_server(bridge: CodexBridge, publisher: RedisPublisher, port: int) -> None:
    """Internal health, model discovery and workspace HTTP surface."""
    await serve_health(publisher, port, _fetch_codex_models,
                       consumer_ready=lambda: bridge.command_consumer_ready)


def _redact(s: str | None, *, keep: int = 6) -> str:
    if not s:
        return "<unset>"
    if len(s) <= keep:
        return "*" * len(s)
    return s[:keep] + "*" * (len(s) - keep)


def main() -> None:
    # TASK-2842: secrets arrive as NAME_FILE mounts.
    import llm_bawt.secret_files as secret_files

    secret_files.load()
    from llm_bawt.api_auth.outbound import install as _install_api_key  # TASK-2380

    _install_api_key()
    log_level = os.getenv("CODEX_BRIDGE_LOG_LEVEL", "INFO")
    from agent_bridge.logfmt import configure_logging

    # The standard one-line format (TASK-2225); layout lives in logfmt.py.
    configure_logging(
        "bridge",
        level=getattr(logging, log_level.upper(), logging.INFO),
        stream=sys.stdout,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # Patch the SDK's strict-literal parser so a single mismatched item
    # status doesn't kill the whole turn (see parser_patch.py).
    install_parser_patch()
    install_exec_patch()
    from agent_bridge.command_limits import limit_command_memory  # TASK-3901

    limit_command_memory()

    # --- TASK-204: scrub API key env vars before constructing the SDK ---
    scrubbed = scrub_api_key_env()
    if scrubbed:
        logger.warning(
            "Removed %s from environment — Codex bridge is OAuth-only.",
            ", ".join(scrubbed),
        )

    # --- TASK-204: validate auth.json before any SDK call ---
    auth_file = auth_path()

    # The app owns the refresh chain. A reconnect replaces its bundle but not
    # this container-local file, so fetch it even when auth.json already exists.
    # Preserve the last valid copy if the broker is transiently unavailable.
    if not ensure_auth_file(auth_file):
        logger.error(
            "auth.json missing at %s and broker unreachable — "
            "cannot start. Ensure the app is running and the ChatGPT "
            "provider is connected.",
            auth_file,
        )
        sys.exit(1)

    try:
        auth_data = validate_auth_json(auth_file)
    except RuntimeError as e:
        logger.error("Auth bootstrap failed: %s", e)
        sys.exit(1)

    tokens = auth_data.get("tokens") or {}
    logger.info(
        "Codex OAuth ok: path=%s auth_mode=%s account_id=%s last_refresh=%s",
        auth_file,
        (tokens.get("auth_mode") or auth_data.get("auth_mode") or "chatgpt"),
        _redact(tokens.get("account_id") or auth_data.get("account_id")),
        auth_data.get("last_refresh") or tokens.get("last_refresh") or "<unknown>",
    )

    # Make sure CODEX_HOME points at the dir containing auth.json so the SDK
    # picks up the same files we just validated.
    codex_home = os.getenv("CODEX_HOME") or str(auth_file.parent)
    os.environ["CODEX_HOME"] = codex_home
    install_repo_local_plugins(
        logger=logger,
        codex_home=Path(codex_home),
    )

    # LLM_BAWT_REDIS_URL carries the Redis password (see claude_code_bridge).
    redis_url = os.getenv("LLM_BAWT_REDIS_URL") or os.getenv("REDIS_URL", "redis://localhost:6379/0")
    publisher = RedisPublisher(
        redis_url,
        default_provider=os.getenv("CODEX_BACKEND_NAME", "codex"),
    )
    if not publisher.connected:
        logger.error("Cannot connect to Redis at %s", redis_url.rsplit("@", 1)[-1])
        sys.exit(1)

    bridge = CodexBridge(
        publisher=publisher,
        backend_name=os.getenv("CODEX_BACKEND_NAME", "codex"),
        app_api_url=os.getenv("LLM_BAWT_API_URL", ""),
        default_model=os.getenv("CODEX_MODEL", "gpt-5.4"),
        cwd=os.getenv("CODEX_BRIDGE_CWD", "/home/bridge/dev"),
        codex_bin=os.getenv("CODEX_BIN") or None,
        request_timeout=float(os.getenv("CODEX_BRIDGE_REQUEST_TIMEOUT", "900")),
    )

    health_port = int(os.getenv("CODEX_BRIDGE_HEALTH_PORT", "8682"))

    logger.info(
        "Starting Codex bridge (backend=%s, model=%s, cwd=%s, codex_home=%s)",
        bridge.backend_name,
        bridge.default_model,
        bridge.cwd,
        codex_home,
    )

    async def _run() -> None:
        shutdown_event = asyncio.Event()

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, shutdown_event.set)

        health_task = asyncio.create_task(_health_server(bridge, publisher, health_port))
        bridge_task = asyncio.create_task(bridge.run_forever())

        try:
            await wait_for_shutdown(bridge_task, shutdown_event)
        finally:
            logger.info("Shutting down...")
            bridge_task.cancel()
            health_task.cancel()
            await bridge.stop()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
