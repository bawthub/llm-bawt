"""Granted remote MCP servers as chat tools for regular bots (TASK-2610).

A tool-using regular bot reaches the remote MCP servers granted to it (or to
one of its tags) through the same deferred ``tool_search`` discovery as the
BawtHub MCP tools: a search loads matching ``<slug>__<tool>`` schemas into
the following rounds, and a call goes to that server with a fresh credential.

The bot-level :class:`RemoteMcpTools` is cached on the bot instance, so it
keeps only tool catalogs (keyed by server and URL, never credentials). Each
turn gets a :class:`RemoteMcpTurn`, which resolves the bot's servers once for
discovery, only if the model uses them; every call re-resolves its server's
grant and credential, so a sign-out, disable or revoked grant applies at once.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any

from ..bawthub_mcp.client import BawtHubMcpClient, McpToolDefinition, rank_tools
from ..ha_mcp.client import run_bounded
from .service import (TOOL_SEPARATOR, McpServers, ResolvedServer, failure_reason, list_all_tools, open_session,
                      tool_name)

logger = logging.getLogger(__name__)

CATALOG_TTL_SECONDS = 300.0
GRANTS_TTL_SECONDS = 30.0
LIST_TIMEOUT_SECONDS = 15.0
CALL_TIMEOUT_SECONDS = 60.0
READY_LIST_TIMEOUT_SECONDS = 5.0  # a turn waits at most this long for ready tools
READY_RETRY_SECONDS = 60.0  # and doesn't wait again for a server that just failed
_EMPTY_SCHEMA = {"type": "object", "properties": {}}


class RemoteMcpToolError(RuntimeError):
    """A remote MCP call failed; the message is safe to show the model."""


def split_tool_name(name: str) -> tuple[str, str] | None:
    """``(slug, tool)`` for a namespaced remote tool name, else None."""
    slug, sep, tool = (name or "").partition(TOOL_SEPARATOR)
    return (slug, tool) if sep and slug and tool else None


class RemoteMcpTools:
    """One bot's granted remote MCP servers; shared by its turns."""

    def __init__(self, servers: Callable[[], McpServers], bot_slug: str):
        self._servers = servers
        self.bot_slug = bot_slug
        self._lock = threading.Lock()
        self._catalogs: dict[tuple[str, str], tuple[float, list[McpToolDefinition]]] = {}
        self._granted: tuple[float, bool] = (0.0, False)
        self._ready: list[McpToolDefinition] = []
        self._ready_failed: dict[str, float] = {}

    def has_servers(self) -> bool:
        """Whether any enabled server is granted to this bot (cached briefly).

        Deliberately ignores credentials: a server that needs sign-in still
        offers discovery, and the turn reports it as unavailable.
        """
        now = time.monotonic()
        at, granted = self._granted
        if now - at < GRANTS_TTL_SECONDS:
            return granted
        try:
            servers = self._servers()
            from ...bot_tags.store import BotTagStore
            tags = BotTagStore(servers.store.engine).tags_for(self.bot_slug)
            granted = bool(servers.store.servers_for(self.bot_slug, tags))
        except Exception as exc:  # noqa: BLE001 - storage outage: no remote tools this turn
            logger.warning("Remote MCP grants unavailable for %s: %s", self.bot_slug, type(exc).__name__)
            granted = False
        self._granted = (now, granted)
        return granted

    def for_turn(self) -> RemoteMcpTurn:
        return RemoteMcpTurn(self)

    # --- ready tools (TASK-4143) --------------------------------------------

    def warm_ready(self, names: Iterable[str], capability: str,
                   expose: Callable[[Any], None] | None = None) -> None:
        """Fetch the listed servers' tools the bot has ready, before its turn is built.

        Their definitions are server-supplied and reach the model, so the turn is
        recorded as exposed first; if it can't be, none are offered.
        """
        wanted = {name for name in names if split_tool_name(name)}
        found: list[McpToolDefinition] = []
        for slug in sorted({split_tool_name(name)[0] for name in wanted}):
            found += [t for t in self._ready_catalog(slug) if t.name in wanted]
        if found:
            try:
                from ...task_turn_context import open_task_turn_context
                from .gateway import record_exposure

                (expose or record_exposure)(open_task_turn_context(capability))
            except Exception as exc:  # noqa: BLE001 - fail closed: nothing upstream is offered
                logger.warning("Ready remote MCP tools withheld: %s", type(exc).__name__)
                found = []
        self._ready = sorted(found, key=lambda t: t.name)

    def ready(self, names: Iterable[str]) -> list[McpToolDefinition]:
        """The definitions :meth:`warm_ready` fetched, without a server call."""
        names = set(names)
        return [t for t in self._ready if t.name in names]

    def _ready_catalog(self, slug: str) -> list[McpToolDefinition]:
        try:
            server = self._servers().resolve_one(self.bot_slug, slug)
        except Exception as exc:  # noqa: BLE001 - storage outage
            logger.warning("Remote MCP server %s unavailable: %s", slug, type(exc).__name__)
            return []
        if server is None:  # not granted, turned off or signed out
            return []
        if time.monotonic() >= self._ready_failed.get(slug, 0.0):
            try:
                return self.catalog(server, READY_LIST_TIMEOUT_SECONDS)
            except Exception as exc:  # noqa: BLE001 - one unreachable server never fails the turn
                logger.warning("Remote MCP server %s tool listing failed: %s", slug, failure_reason(exc)[1])
                self._ready_failed[slug] = time.monotonic() + READY_RETRY_SECONDS
        # The last list keeps the bot's tools, and so its cached prompt, unchanged.
        with self._lock:
            return self._catalogs.get((server.slug, server.url), (0.0, []))[1]

    # --- catalog cache (no credentials) -------------------------------------

    def catalog(self, server: ResolvedServer, timeout: float = LIST_TIMEOUT_SECONDS) -> list[McpToolDefinition]:
        key = (server.slug, server.url)
        now = time.monotonic()
        with self._lock:
            cached = self._catalogs.get(key)
        if cached and now - cached[0] < CATALOG_TTL_SECONDS:
            return cached[1]
        raw = run_bounded(_list(server), timeout)
        tools = [
            McpToolDefinition(
                name=tool_name(server.slug, t.name),
                description=f"[{server.name}] {(t.description or '').strip()}"[:1000],
                input_schema=(getattr(t, "input_schema", None) or getattr(t, "inputSchema", None)
                              or dict(_EMPTY_SCHEMA)),
            )
            for t in raw
            if t.name and TOOL_SEPARATOR not in t.name
        ]
        with self._lock:
            self._catalogs[key] = (now, tools)
        return tools


class RemoteMcpTurn:
    """The bot's remote servers for one turn, resolved lazily and at most once."""

    def __init__(self, tools: RemoteMcpTools):
        self._tools = tools
        self._resolved: dict[str, ResolvedServer] | None = None
        self.unavailable: list[str] = []

    @property
    def servers(self) -> dict[str, ResolvedServer]:
        if self._resolved is None:
            try:
                found = self._tools._servers().resolve_for_bot(self._tools.bot_slug)
            except Exception as exc:  # noqa: BLE001 - no remote tools this turn
                logger.warning("Remote MCP servers unavailable for %s: %s",
                               self._tools.bot_slug, type(exc).__name__)
                found = []
            self._resolved = {s.slug: s for s in found}
        return self._resolved

    def allows(self, name: str) -> bool:
        parts = split_tool_name(name)
        return parts is not None and parts[0] in self.servers

    def _current(self, slug: str) -> ResolvedServer | None:
        """The server's current grant and credential, never the turn's discovery snapshot."""
        try:
            return self._tools._servers().resolve_one(self._tools.bot_slug, slug)
        except Exception as exc:  # noqa: BLE001 - storage outage
            logger.warning("Remote MCP server %s unavailable: %s", slug, type(exc).__name__)
            return None

    def _catalog(self, server: ResolvedServer) -> list[McpToolDefinition]:
        # Checked before cached metadata is returned or a cold catalog is fetched,
        # so a sign-out or revocation mid-turn hides the server's tools too.
        current = self._current(server.slug)
        if current is None:
            if server.slug not in self.unavailable:
                self.unavailable.append(server.slug)
            return []
        server = current
        try:
            return self._tools.catalog(server)
        except Exception as exc:  # noqa: BLE001 - one unreachable server never hides the others
            logger.warning("Remote MCP server %s tool listing failed: %s", server.slug, failure_reason(exc)[1])
            if server.slug not in self.unavailable:
                self.unavailable.append(server.slug)
            return []

    def search_tools(self, query: str = "", limit: int = 5) -> list[McpToolDefinition]:
        return rank_tools((t for s in self.servers.values() for t in self._catalog(s)), query, limit)

    def select(self, names: list[str]) -> list[McpToolDefinition]:
        found = []
        for name in names:
            parts = split_tool_name(name)
            server = self.servers.get(parts[0]) if parts else None
            if server is None:
                continue
            found.extend(t for t in self._catalog(server) if t.name == name)
        return found

    def call_tool(self, name: str, arguments: dict[str, Any], *, images: list[str] | None = None) -> str:
        parts = split_tool_name(name)
        if parts is None or parts[0] not in self.servers:
            raise RemoteMcpToolError(f"Tool '{name}' is not enabled for this bot")
        server = self._current(parts[0])
        if server is None:
            raise RemoteMcpToolError(f"Tool '{name}' is not available right now")
        try:
            result = run_bounded(_call(server, parts[1], arguments), CALL_TIMEOUT_SECONDS)
        except Exception as exc:  # never echo transport details or credentials
            _code, reason = failure_reason(exc)
            logger.warning("Remote MCP call %s failed: %s", name, reason)
            raise RemoteMcpToolError(f"{server.name} could not run {parts[1]}: {reason}") from exc
        text, structured = BawtHubMcpClient._result_parts(result)
        body = text or BawtHubMcpClient._serialize_structured(structured)
        if getattr(result, "isError", False) is True or getattr(result, "is_error", False) is True:
            raise RemoteMcpToolError(body or f"{name} reported an error")
        return BawtHubMcpClient._with_images(result, body, images) or f"{name} returned no content"


async def _list(server: ResolvedServer):
    async with open_session(server.url, server.transport, server.headers) as session:
        return await list_all_tools(session)


async def _call(server: ResolvedServer, tool: str, arguments: dict[str, Any]):
    async with open_session(server.url, server.transport, server.headers) as session:
        return await session.call_tool(tool, arguments)
