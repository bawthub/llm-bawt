"""Standalone Claude Code bridge service.

Usage:
    python -m claude_code_bridge
"""

import asyncio
import logging
import os
import signal
import sys

from agent_bridge.bridge_shell import wait_for_shutdown
from agent_bridge.publisher import RedisPublisher
from agent_bridge.health_http import serve_health

from .bootstrap import bootstrap_claude_home
from .bridge import ClaudeCodeBridge
from .codex_sidecar import CodexSidecar, enabled as codex_sidecar_enabled
from .proxy import ProxyServer
from .sdk_internals import log_sdk_layout
from .workspace_turn import SECRET_FILE_ENV, Workspace


async def _health_server(bridge: ClaudeCodeBridge, publisher: RedisPublisher, port: int) -> None:
    """Internal health and bridge-owned workspace HTTP surface."""
    await serve_health(publisher, port, consumer_ready=lambda: bridge.command_consumer_ready)


def main() -> None:
    # TASK-4889: first, before anything here can start a child process.
    from agent_bridge.own_secrets import protect

    protect()
    # TASK-2842: secrets arrive as NAME_FILE mounts.
    import llm_bawt.secret_files as secret_files

    secret_files.load()
    from llm_bawt.api_auth.outbound import install as _install_api_key  # TASK-2380

    _install_api_key()
    log_level = os.getenv("CLAUDE_CODE_BRIDGE_LOG_LEVEL", "INFO")
    from agent_bridge.logfmt import configure_logging

    # The standard one-line format (TASK-2225); layout lives in logfmt.py.
    configure_logging(
        "bridge",
        level=getattr(logging, log_level.upper(), logging.INFO),
        stream=sys.stdout,
    )
    # Suppress noisy httpx request logging
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logger = logging.getLogger("claude_code_bridge")
    log_sdk_layout()

    bootstrap_claude_home()
    from agent_bridge.ssh_identity import ensure_ssh_identity  # TASK-2520

    ensure_ssh_identity()
    from agent_bridge.memory_guard import MemoryGuard

    # The Codex bridge is a child of this process, so its bots' commands count too.
    MemoryGuard().start()

    # LLM_BAWT_REDIS_URL carries the Redis password; the ops renderer refuses a
    # secret repeated under a second name, so Compose passes only this one.
    redis_url = os.getenv("LLM_BAWT_REDIS_URL") or os.getenv("REDIS_URL", "redis://localhost:6379/0")
    # One name for event provider, RPC reply identity and command filtering.
    backend_name = os.getenv("CLAUDE_CODE_BACKEND_NAME", "claude-code")
    publisher = RedisPublisher(redis_url, default_provider=backend_name)
    if not publisher.connected:
        logger.error("Cannot connect to Redis at %s", redis_url.rsplit("@", 1)[-1])
        sys.exit(1)

    # Check for OAuth token (broker endpoint or legacy file). The
    # Anthropic subscription token is still required for the default
    # (api.anthropic.com) path; the proxy path gets ChatGPT OAuth from the
    # app's token broker, but the SDK still needs *some* ANTHROPIC_AUTH_TOKEN
    # to send (the proxy ignores its value).
    from .bridge import _get_fresh_oauth_token
    if not _get_fresh_oauth_token(wait_s=0):  # only a boot warning; don't hold up startup
        # TASK-835: warn, don't exit. A fresh tenant boots this stack BEFORE
        # anyone has run the setup wizard, so there is legitimately no Claude
        # credential yet. Exiting here turned that into a crash-loop with no
        # health endpoint to curl and no obvious cause — strictly worse to
        # diagnose than a running bridge that reports the problem.
        #
        # Nothing is lost by continuing: the token is re-fetched from the
        # broker on every send (it is deliberately uncached, see
        # _get_fresh_oauth_token), so the bridge starts working the moment the
        # provider is connected, with no restart. A turn attempted before then
        # fails with the broker's own error.
        logger.warning(
            "No OAuth token available yet — starting anyway; turns will fail "
            "until the Claude provider is connected. Ensure the app (llm-bawt) "
            "is running and Claude is connected (the bridge fetches tokens via "
            "the /v1/providers/claude/token broker endpoint, TASK-636), or mount a legacy "
            "~/.claude/.credentials.json into the container."
        )

    add_dirs_raw = os.getenv("CLAUDE_CODE_ADD_DIRS", "")
    add_dirs = [d.strip() for d in add_dirs_raw.split(",") if d.strip()]

    if os.getenv("CLAUDE_CODE_MODEL"):
        logger.warning(
            "CLAUDE_CODE_MODEL env var is set but ignored: the bridge no longer "
            "accepts a default model. The model MUST be passed per-request, "
            "resolved from the bot's default_model catalog entry."
        )

    bridge = ClaudeCodeBridge(
        publisher=publisher,
        backend_name=backend_name,
        app_api_url=os.getenv("LLM_BAWT_API_URL", ""),
        cwd=os.getenv("CLAUDE_CODE_CWD", "/home/bridge/dev"),
        permission_mode=os.getenv("CLAUDE_CODE_PERMISSION_MODE", "bypassPermissions"),
        add_dirs=add_dirs,
        request_timeout=float(os.getenv("CLAUDE_CODE_REQUEST_TIMEOUT", "300")),
    )

    health_port = int(os.getenv("CLAUDE_CODE_BRIDGE_HEALTH_PORT", "8681"))

    # Anthropic-compatible proxy for non-Anthropic providers (OpenAI ChatGPT
    # subscription, future Grok/Kimi/etc.). Bound 127.0.0.1 only; ephemeral
    # port by default. Set CLAUDE_CODE_BRIDGE_PROXY_PORT to pin (e.g. 8691)
    # if you want to curl-test it.
    proxy_port = int(os.getenv("CLAUDE_CODE_BRIDGE_PROXY_PORT", "0"))
    proxy_disabled = os.getenv("CLAUDE_CODE_BRIDGE_PROXY_DISABLED", "").lower() in (
        "1", "true", "yes",
    )
    proxy_server: ProxyServer | None = None
    if not proxy_disabled:
        proxy_server = ProxyServer(
            host="127.0.0.1",
            port=proxy_port,
            status_callback=bridge.proxy.publish_status,
            egress_callback=bridge.proxy.publish_egress,
        )

    logger.info(
        "Starting Claude Code bridge (backend=%s)",
        os.getenv("CLAUDE_CODE_BACKEND_NAME", "claude-code"),
    )

    async def _run() -> None:
        shutdown_event = asyncio.Event()

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, shutdown_event.set)

        # Start the proxy first so its base_url is available when the bridge
        # spawns the SDK subprocess. Start failure is fatal — no point
        # running a bridge that can't route to its proxy when needed.
        if proxy_server is not None:
            await proxy_server.start()
            bridge.proxy.connect(
                proxy_server.base_url,
                cancel=proxy_server.cancel_request,
                clear_cancel=proxy_server.clear_request,
                passes=proxy_server.passes,
            )
            logger.info("Anthropic-compat proxy active at %s", proxy_server.base_url)

        if os.getenv(SECRET_FILE_ENV):
            bridge.workspace = Workspace.from_env()
            await bridge.workspace.start()

        health_task = asyncio.create_task(
            _health_server(bridge, publisher, health_port)
        )
        bridge_task = asyncio.create_task(bridge.run_forever())
        codex = CodexSidecar() if codex_sidecar_enabled() else None
        codex_task = asyncio.create_task(codex.run_forever()) if codex else None

        try:
            await wait_for_shutdown(bridge_task, shutdown_event)
        finally:
            logger.info("Shutting down...")
            bridge_task.cancel()
            health_task.cancel()
            # Concurrently, so Codex never eats the Claude turns' shutdown grace
            # inside Docker's 10 s stop window.
            await asyncio.gather(
                bridge.stop(),
                *([codex.stop(timeout=5)] if codex is not None else []),
                return_exceptions=True,
            )
            if codex_task is not None:
                codex_task.cancel()
            await asyncio.gather(bridge_task, health_task, *([codex_task] if codex_task else []),
                                 return_exceptions=True)
            if bridge.workspace is not None:
                await bridge.workspace.close()
            if proxy_server is not None:
                await proxy_server.stop()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
