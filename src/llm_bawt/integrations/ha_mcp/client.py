"""Home Assistant MCP client.

Two modes:
1. Native MCP — connects directly to HA's /api/mcp via Streamable HTTP.
   Discovers tools dynamically. This is the preferred mode.
2. Legacy MCP — connects to the custom FastMCP server via SSE (backward compat).
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from ...utils.config import Config
from ..ha_credentials import (
    HACredentials,
    resolve_ha_credentials,
)

from llm_bawt.providers.connection_secrets import ConnectionUnavailable

logger = logging.getLogger(__name__)


class CallStopped(RuntimeError):
    """The user stopped the turn while this call was running (TASK-3483)."""


class CallTimedOut(TimeoutError):
    """The call didn't finish in time; it may still take effect on the other side."""

    def __init__(self, timeout: float):
        super().__init__(f"no answer within {timeout:g} seconds; it may still take effect")


def error_text(error: BaseException) -> str:
    """An error's message, or its type when it has none (a bare TimeoutError)."""
    return str(error).strip() or type(error).__name__


#: How often a running call checks whether the user pressed Stop.
_STOP_POLL_SECONDS = 0.1


def run_bounded(coro, timeout: float, stop: threading.Event | None = None):
    """Run a coroutine from sync code with a hard timeout.

    Raises CallTimedOut when the call doesn't finish in time; the outcome on
    the other side is then unknown (the request may still apply).
    With ``stop``, setting it cancels the call and raises CallStopped.
    """

    async def _bounded():
        task = asyncio.ensure_future(coro)
        deadline = asyncio.get_running_loop().time() + timeout
        while not task.done():
            if stop is not None and stop.is_set():
                task.cancel()
                raise CallStopped("stopped by the user")
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                task.cancel()
                raise CallTimedOut(timeout)
            await asyncio.wait({task}, timeout=remaining if stop is None else min(_STOP_POLL_SECONDS, remaining))
        return task.result()

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_bounded())

    result: Any = None
    error: BaseException | None = None

    def _runner():
        nonlocal result, error
        try:
            result = asyncio.run(_bounded())
        except BaseException as exc:
            error = exc

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    # _bounded cancels local work at the deadline; allow a short grace for cleanup.
    thread.join(timeout=timeout + 5)
    if thread.is_alive():
        raise CallTimedOut(timeout)
    if error is not None:
        raise error
    return result


class HAToolError(RuntimeError):
    """A native HA tool call failed; the message is safe to show the model."""


@dataclass
class HAToolDefinition:
    """A tool discovered from HA's native MCP server."""

    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)


class HomeAssistantNativeClient:
    """Client that connects to HA's native MCP server at /api/mcp.

    On init, connects via Streamable HTTP, calls list_tools() to discover
    available tools, caches them, and provides call_tool() for execution.
    """

    def __init__(self, config: Config):
        # URL and token are resolved for every discover/call (TASK-1476), so a
        # token saved or rotated under Integrations is used without a restart.
        self._config = config
        self._timeout = float(max(1, int(getattr(config, "HA_MCP_TIMEOUT", 10) or 10)))

        # Parse exclude list from config
        exclude_str = (getattr(config, "HA_MCP_TOOL_EXCLUDE", "") or "").strip()
        self._exclude_names: set[str] = set()
        if exclude_str:
            self._exclude_names = {n.strip() for n in exclude_str.split(",") if n.strip()}

        # Cached tool definitions (populated by discover_tools())
        self._tools: list[HAToolDefinition] = []
        self._tool_names: set[str] = set()
        self._initialized = False

    def _credentials(self) -> HACredentials | None:
        """Current credentials; ``None`` when none are configured or usable."""
        try:
            return resolve_ha_credentials(self._config)
        except ConnectionUnavailable as error:
            logger.warning("HA native MCP unavailable: %s", error.code)
            return None

    @property
    def available(self) -> bool:
        """True if URL and token are configured."""
        return self._credentials() is not None

    @property
    def initialized(self) -> bool:
        """True if tools have been discovered."""
        return self._initialized

    @property
    def tools(self) -> list[HAToolDefinition]:
        """Return cached tool definitions."""
        return self._tools

    @property
    def tool_names(self) -> set[str]:
        """Return set of available tool names."""
        return self._tool_names

    def is_ha_tool(self, name: str) -> bool:
        """Check if a tool name belongs to HA native tools."""
        return name in self._tool_names

    def discover_tools(self) -> list[HAToolDefinition]:
        """Connect to HA MCP, list tools, cache and return them.

        Filters out tools in the exclude list. Safe to call multiple times
        (will re-discover each time).
        """
        credentials = self._credentials()
        if credentials is None:
            logger.warning("HA native MCP not configured (missing URL or token)")
            return []

        try:
            raw_tools = self._run_async(self._discover_tools_async(credentials))
            self._tools = []
            self._tool_names = set()

            raw_tool_names = {t.name for t in raw_tools}
            for t in raw_tools:
                if t.name in self._exclude_names:
                    logger.debug(f"Excluding HA tool: {t.name}")
                    continue
                tool_def = HAToolDefinition(
                    name=t.name,
                    description=t.description or "",
                    input_schema=t.input_schema or {"type": "object", "properties": {}},
                )
                self._tools.append(tool_def)
                self._tool_names.add(t.name)

            self._initialized = True
            excluded_count = len(self._exclude_names & raw_tool_names)
            logger.info(
                f"Discovered {len(self._tools)} HA native MCP tools "
                f"(excluded {excluded_count})"
            )
            return self._tools

        except Exception as e:
            logger.error(f"Failed to discover HA native MCP tools: {e}")
            self._initialized = False
            return []

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Call an HA tool by name and return the text result.

        Raises:
            HAToolError: the call could not run or HA reported it failed.
        """
        credentials = self._credentials()
        if credentials is None:
            raise HAToolError("HA native MCP not configured")
        if not self._initialized:
            raise HAToolError("HA native MCP tools not discovered yet")
        if name not in self._tool_names:
            raise HAToolError(f"Unknown HA tool '{name}'")

        try:
            result = self._run_async(self._call_tool_async(credentials, name, arguments))
        except Exception as e:
            logger.error(f"HA tool call failed: {name}({', '.join(arguments)}): {error_text(e)}")
            raise HAToolError(f"Error calling HA tool {name}: {error_text(e)}") from e
        text = self._extract_text(result)
        if getattr(result, "is_error", False) is True:
            raise HAToolError(text or f"HA tool {name} reported an error")
        return text

    # --- Async internals ---

    @staticmethod
    @asynccontextmanager
    async def _session(credentials: HACredentials):
        """An initialized MCP session to HA's streamable HTTP endpoint."""
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client
        from mcp.shared._httpx_utils import create_mcp_http_client

        headers = {"Authorization": f"Bearer {credentials.token}"}
        async with create_mcp_http_client(headers=headers) as http_client:
            async with streamable_http_client(
                credentials.mcp_url, http_client=http_client,
            ) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session

    async def _discover_tools_async(self, credentials: HACredentials):
        async with self._session(credentials) as session:
            result = await session.list_tools()
            return result.tools

    async def _call_tool_async(self, credentials: HACredentials, name: str, arguments: dict[str, Any]):
        async with self._session(credentials) as session:
            return await session.call_tool(name, arguments)

    # --- Sync/async bridge ---

    def _run_async(self, coro):
        return run_bounded(coro, self._timeout)

    @staticmethod
    def _extract_text(result: Any) -> str:
        """Extract text content from MCP tool result."""
        if hasattr(result, "content"):
            parts: list[str] = []
            for item in getattr(result, "content", []) or []:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    parts.append(text)
            joined = "\n".join(p for p in parts if p).strip()
            if joined:
                return joined

        if isinstance(result, dict):
            content = result.get("content")
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(item.get("text", ""))
                joined = "\n".join(p for p in parts if p).strip()
                if joined:
                    return joined

        if isinstance(result, str):
            return result.strip()

        return json.dumps(result, default=str, ensure_ascii=False)


# --- Legacy client kept for backward compatibility ---
