"""Start the MCP server that serves the bots' tools, unless one already runs.

Only app startup imports this: it pulls in every tool module.
"""

import os
import socket
import threading
import time
from urllib.parse import urlparse

from ..utils.config import Config
from .logging import get_service_logger

log = get_service_logger(__name__)

_EXTERNAL_MCP_WAIT_SECONDS = 30


def _is_tcp_listening(host: str, port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            return sock.connect_ex((host, port)) == 0
    except OSError:
        return False


_mcp_thread: threading.Thread | None = None


def ensure_mcp_server(config: Config) -> None:
    """Make sure the llm-bawt MCP server, which serves the bots' tools, is running."""
    global _mcp_thread

    # Default to local llm-bawt MCP server for llm-service if not configured.
    if not config.MCP_SERVER_URL:
        config.MCP_SERVER_URL = "http://127.0.0.1:8001"

    parsed = urlparse(config.MCP_SERVER_URL)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8001

    # If something is already listening, assume it's the llm-bawt MCP server.
    if _is_tcp_listening(host, port):
        log.info("llm-bawt MCP server already listening at %s", config.MCP_SERVER_URL)
        return

    # TASK-3694: server.sh starts its own MCP server alongside this service.
    # Wait for it, and never start a second one on the same port: a server that
    # is only slow would then find its port taken and exit, and server.sh stops
    # the container when either process ends. A crashed one is restarted that way.
    if os.environ.get("LLM_BAWT_MCP_EXTERNAL") == "1":
        deadline = time.monotonic() + _EXTERNAL_MCP_WAIT_SECONDS
        while time.monotonic() < deadline:
            time.sleep(0.2)
            if _is_tcp_listening(host, port):
                log.info("llm-bawt MCP server listening at %s", config.MCP_SERVER_URL)
                return
        log.error("llm-bawt MCP server still not listening at %s after %ss; bot tools fail until it is",
                  config.MCP_SERVER_URL, _EXTERNAL_MCP_WAIT_SECONDS)
        return

    # Start the MCP server in-process (HTTP transport) on a daemon thread.
    def _run():
        try:
            from ..mcp_server.server import serve
            serve(host=host, port=port)
        except Exception as e:
            log.error("Failed to start llm-bawt MCP server: %s", e)

    _mcp_thread = threading.Thread(target=_run, daemon=True, name="llm-bawt-mcp")
    _mcp_thread.start()
    log.info("Started llm-bawt MCP server at %s", config.MCP_SERVER_URL)
