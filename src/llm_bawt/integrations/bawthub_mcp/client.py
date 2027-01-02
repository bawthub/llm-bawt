"""BawtHub MCP client for regular chat bots (TASK-2599).

Regular bots call the app's own MCP server under their own per-turn identity:
every request carries the signed task-turn context minted for this bot and
user, so the server applies that bot's grants, never the service principal's.
By default the model may discover and call every tool the server offers that
caller, as an agent bot can (TASK-2807); an optional per-bot allowlist narrows
that set.

The client is shared by a cached bot instance across turns, so it holds no
per-turn state: the capability is passed in on every call, and the set of
schemas a turn has loaded lives in the turn's ToolExecutor.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from agent_bridge.mcp_call_context import (
    MCP_CALL_CONTEXT_KEY,
    McpCallContextError,
    mint_mcp_call_context,
)

from ...ready_tools import READY_WHILE_LISTED
from ...task_turn_context import TASK_TURN_CONTEXT_HEADER
from ..ha_mcp.client import CallStopped, CallTimedOut, error_text, run_bounded

logger = logging.getLogger(__name__)

# Backend label in the per-call stamp for regular (non-agent) chat turns.
CALL_CONTEXT_BACKEND = "llm-bawt-chat"

DEFAULT_MCP_BASE_URL = "http://127.0.0.1:8001"
CATALOG_TTL_SECONDS = 300.0
_forgotten_at = 0.0


def forget_catalogs() -> None:
    """Make every client list its tools again on its next turn.

    A saved or removed provider key adds or removes the tools that need it
    (``SETUP_GATED_TOOLS``), and the user tries them right away (TASK-4501).
    """
    global _forgotten_at
    _forgotten_at = time.monotonic()


# Tools that wait on something slow for longer than the default call timeout
# (TASK-3837). Each limit is a little over the tool's own, so the tool's answer,
# or its own error, arrives before the call is given up (TASK-4124).
TOOL_TIMEOUT_SECONDS = {
    "pdf_convert": 300.0,
    "generate_image": 240.0,  # OpenAI's picture client waits up to 180 s
    "speech_generate": 210.0,  # voice server: 190 s
    "youtube_upload": 660.0,  # 600 s for the video itself
    "web_browse": 130.0,  # 110 s: the user's own browser may wait for its screen
    "computer_use": 60.0,  # 4 s for a computer to take it, 45 s to finish
    "context_recall": 40.0,  # 30 s
    "topic_report": 150.0,  # 120 s: every source is searched more than once
    "dreams": 165.0,  # 150 s: several calls to the bot's own model
    "monitors_test": 45.0,  # 35 s
    "admin_change": 75.0,  # 65 s: the change itself, 60 s through the relay
    "provider_key": 60.0,  # 50 s: the provider checks the key
    "web_fetch": 40.0,  # 30 s
    "calendar_events": 45.0,  # 25 s to fetch, then a big calendar takes seconds to read
    # One slow answer from the outside service takes these to 20-30 s.
    **dict.fromkeys(("email_search", "email_read", "email_draft", "email_send"), 60.0),
    "web_search": 45.0,  # plan 5 s, search 8 + 8 s, read 5 s, sort 15 s
}
# A send that waits for the other bot's reply takes as long as it asked to.
SEND_WAIT_DEFAULT_SECONDS = 300.0
SEND_WAIT_MARGIN_SECONDS = 30.0


def call_timeout(name: str, arguments: dict[str, Any], default: float) -> float:
    """How long this call may take before the client gives up on it."""
    if name == "bots_send_message" and (
            arguments.get("wait_for_reply") or arguments.get("fire_and_forget") is False):
        try:
            wait = float(arguments.get("timeout_seconds") or SEND_WAIT_DEFAULT_SECONDS)
        except (TypeError, ValueError):
            wait = SEND_WAIT_DEFAULT_SECONDS
        return max(default, wait + SEND_WAIT_MARGIN_SECONDS)
    return TOOL_TIMEOUT_SECONDS.get(name, default)


class BawtHubMcpToolError(RuntimeError):
    """A BawtHub MCP call failed; the message is safe to show the model."""


@dataclass
class McpToolDefinition:
    """One MCP tool the server offered this bot (narrowed by any allowlist)."""

    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    # The server's readOnlyHint: safe to run beside other reads (TASK-3483).
    read_only: bool = False


def _read_only_hint(tool: Any) -> bool:
    annotations = getattr(tool, "annotations", None)
    # mcp SDK 1.x names it readOnlyHint; 2.x read_only_hint.
    return bool(getattr(annotations, "read_only_hint", None)
                or getattr(annotations, "readOnlyHint", None))


# Filler words in a plain-language search ("can you message the reviewer") match
# nearly every description, so they would rank noise above the real hit.
STOP_WORDS = frozenset(
    "a an and are can could do for from i in is it me my of on or please the "
    "to with would you your".split())


def _singular(word: str) -> str:
    """Strip a plural ending so substring matching finds both forms.

    Matching is by substring, so the singular query word also hits the plural
    in a name or description ("messages" finds "message" and "messages").
    """
    if len(word) <= 3 or word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    return word[:-1] if word.endswith("s") else word


def rank_tools(tools: Iterable[McpToolDefinition], query: str, limit: int) -> list[McpToolDefinition]:
    """Best matches for a keyword query, covering as many of its words as possible.

    A tool qualifies when any query word appears in its name or description;
    a name hit counts double. Models often send several keywords at once, so
    requiring every word would hide tools that plainly match. Each pick
    favours the words earlier picks haven't covered yet, then tools matching
    every query word (strongest first), then a tool family (name prefix) not
    shown yet, so a mixed-intent query isn't filled by near-identical tools.
    Filler words and words no tool mentions are ignored, and plural query
    words also match their singular. An empty query lists everything, by name.
    """
    tools, limit = list(tools), max(1, limit)
    words = list(dict.fromkeys(
        _singular(w) for w in re.findall(r"[\w-]+", (query or "").lower()) if w not in STOP_WORDS))
    if not words:
        return sorted(tools, key=lambda t: t.name)[:limit]
    texts = {id(t): (t.name.lower(), f"{t.name} {t.description}".lower()) for t in tools}

    def hits(tool: McpToolDefinition, wanted: Iterable[str]) -> int:
        name, text = texts[id(tool)]
        return sum(2 if w in name else 1 for w in wanted if w in text)

    # Words no tool mentions (such as a bot's name) can't help rank anything.
    words = [w for w in words if any(w in text for _, text in texts.values())] or words

    def complete(tool: McpToolDefinition) -> bool:
        return all(w in texts[id(tool)][1] for w in words)

    def family(tool: McpToolDefinition) -> str:
        return tool.name.split("_", 1)[0]

    pool = sorted((t for t in tools if hits(t, words)), key=lambda t: (-hits(t, words), t.name))
    picked: list[McpToolDefinition] = []
    uncovered, families = set(words), set()
    while pool and len(picked) < limit:
        # Tools matching every query word come first, strongest first, before
        # family variety: "message bot" shows the bot-messaging tools ahead of
        # loose matches. max() keeps the first of equals (overall score, name).
        best = max(pool, key=lambda t: (
            hits(t, uncovered), hits(t, words) if complete(t) else 0, family(t) not in families))
        pool.remove(best)
        picked.append(best)
        families.add(family(best))
        uncovered -= {w for w in words if w in texts[id(best)][1]}
    return picked


def parse_allowlist(value: Any) -> frozenset[str] | None:
    """Tool names from a comma/space separated string or a list.

    None means the setting is absent; an explicitly empty value is an empty set.
    """
    if value is None:
        return None
    if not value:
        return frozenset()
    items = value if isinstance(value, (list, tuple, set, frozenset)) else str(value).replace(",", " ").split()
    return frozenset(str(item).strip() for item in items if str(item).strip())


class BawtHubMcpClient:
    """Turn-authenticated access to the app's MCP tools.

    ``allowlist=None`` offers every tool the server lists for the caller;
    a set narrows discovery and calls to those names. ``hidden`` names the
    tools the bot's settings switch off right now; it is asked on every
    listing, so a setting change applies without a new client. ``usable_now``
    names which of ``READY_WHILE_LISTED`` the server should offer now; a cached
    list that disagrees is read again, so those come and go with their call.
    """

    def __init__(self, server_url: str | None, allowlist: frozenset[str] | None = None, *,
                 timeout: float = 20.0, hidden: Callable[[], frozenset[str]] = frozenset,
                 usable_now: Callable[[], frozenset[str]] = frozenset):
        self._hidden = hidden
        self._usable_now = usable_now
        base = (server_url or DEFAULT_MCP_BASE_URL).rstrip("/")
        self._url = base if base.endswith("/mcp") else f"{base}/mcp"
        self._allowlist = None if allowlist is None else frozenset(allowlist)
        self._timeout = timeout
        self._catalog: list[McpToolDefinition] = []
        self._catalog_at = 0.0

    @property
    def allowlist(self) -> frozenset[str] | None:
        """The narrowing allowlist, or None when every offered tool is allowed."""
        return self._allowlist

    def allows(self, name: str, capability: str | None = None) -> bool:
        """Whether ``name`` dispatches to BawtHub MCP.

        Without an allowlist this is the server's catalog: the cached copy, or
        a fresh discovery when a capability is supplied and the cache is cold.
        """
        if self._allowlist is not None:
            return name in self._allowlist
        if not self._catalog and capability:
            try:
                self._load_catalog(capability)
            except BawtHubMcpToolError:
                return False
        return any(t.name == name for t in self._catalog)

    def catalog(self, capability: str | None) -> list[McpToolDefinition]:
        """Every tool this bot may discover."""
        return self._visible(self._load_catalog(capability))

    def cached_names(self) -> list[str]:
        """Names from the last discovered catalog, without a server call."""
        return sorted(t.name for t in self.cached_catalog())

    def cached_catalog(self) -> list[McpToolDefinition]:
        """The last discovered catalog, without a server call."""
        return self._visible(self._catalog)

    def _visible(self, tools: list[McpToolDefinition]) -> list[McpToolDefinition]:
        hidden = self._hidden() if tools else ()
        return [t for t in tools if t.name not in hidden]

    def search_tools(self, capability: str | None, query: str = "", limit: int = 5) -> list[McpToolDefinition]:
        """Offered tools ranked by how many query words they match.

        An empty query lists the catalog (bounded by ``limit``).
        """
        return rank_tools(self.catalog(capability), query, limit)

    def call_tool(
        self, capability: str | None, name: str, arguments: dict[str, Any], *, tool_use_id: str = "",
        stop: threading.Event | None = None, images: list[str] | None = None,
    ) -> str:
        """Call one tool. Setting ``stop`` (the user's Stop) abandons the call.

        Pictures in the result are added to ``images`` as data URLs.
        """
        if self._allowlist is not None and name not in self._allowlist:
            raise BawtHubMcpToolError(f"Tool '{name}' is not enabled for this bot")
        # Approval-gated tools (ops_run, gated sends) go through like any other:
        # the server holds the call, publishes the approval card and returns
        # approval_required; the decision comes back as a continuation turn.
        headers = self._headers(capability)
        stamped = {**arguments, MCP_CALL_CONTEXT_KEY: self._call_context(capability, name, arguments, tool_use_id)}
        limit = call_timeout(name, arguments, self._timeout)
        try:
            result = run_bounded(self._call_async(headers, name, stamped), limit, stop=stop)
        except CallStopped as error:
            raise BawtHubMcpToolError(f"Stopped: the user stopped the turn while {name} was running") from error
        except CallTimedOut as error:
            logger.warning("BawtHub MCP call gave up: %s: no answer within %g s", name, limit)
            read_only = any(t.name == name and t.read_only for t in self._catalog)
            raise BawtHubMcpToolError(
                f"{name} took longer than {limit:g} seconds, so this call stopped waiting. " + (
                    "It only reads, so it is safe to try again." if read_only else
                    "It may still finish: tell the user, and check for its result before running it again.")
            ) from error
        except Exception as error:
            logger.warning("BawtHub MCP call failed: %s: %s", name, error_text(error))
            raise BawtHubMcpToolError(f"Error calling {name}: {error_text(error)}") from error
        text, structured = self._result_parts(result)
        body = text or self._serialize_structured(structured)
        # Policy refusals arrive as is_error inside the structured content.
        if (getattr(result, "isError", False) is True or getattr(result, "is_error", False) is True
                or (isinstance(structured, dict) and structured.get("is_error") is True)):
            raise BawtHubMcpToolError(body or f"{name} reported an error")
        return self._with_images(result, body, images) or f"{name} returned no content"

    # --- result formatting ---

    _ABSENT = object()

    @staticmethod
    def _with_images(result: Any, body: str, images: list[str] | None) -> str:
        """The result's text; its pictures go to ``images`` instead."""
        from ...tools.result_images import take_images

        note = take_images(result, images)
        if not body and images:
            body = f"[{len(images)} picture(s) returned]"
        return "\n".join(part for part in (body, note) if part)

    @classmethod
    def _result_parts(cls, result: Any) -> tuple[str, Any]:
        """Nonblank joined text items, and the structured payload or _ABSENT.

        Never falls back to the SDK object's repr. An explicitly empty dict or
        list is a real (empty) payload, distinct from an absent one.
        """
        parts = []
        for item in getattr(result, "content", None) or []:
            item_text = getattr(item, "text", None)
            if isinstance(item_text, str) and item_text.strip():
                parts.append(item_text)
        text = "\n".join(parts).strip()
        structured = cls._ABSENT
        for attr in ("structured_content", "structuredContent"):
            value = getattr(result, attr, None)
            if value is not None:
                structured = value
                break
        return text, structured

    @classmethod
    def _serialize_structured(cls, structured: Any) -> str:
        if structured is cls._ABSENT:
            return ""
        import json

        try:
            return json.dumps(structured, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return ""

    # --- internals ---

    @staticmethod
    def _call_context(capability: str | None, name: str, arguments: dict[str, Any], tool_use_id: str) -> dict[str, Any]:
        """Signed stamp binding this provider tool call to its final arguments.

        The request identity comes from the server-minted turn capability, never
        from the model. The stamp travels only in the MCP request; callers keep
        the unstamped arguments for events, persistence and logs.
        """
        from ...task_turn_context import TaskTurnContextError, open_task_turn_context

        if not capability:
            raise BawtHubMcpToolError("BawtHub tools need a signed turn identity, which this turn lacks")
        if not str(tool_use_id or "").strip():
            raise BawtHubMcpToolError("BawtHub tools need the provider's tool call id, which this call lacks")
        try:
            turn = open_task_turn_context(capability)
            return mint_mcp_call_context(
                capability=capability, tool_name=name, tool_input=arguments,
                tool_use_id=tool_use_id, agent_request_id=turn.turn_id,
                session_key=turn.session_id, backend=CALL_CONTEXT_BACKEND,
            )
        except (TaskTurnContextError, McpCallContextError) as error:
            raise BawtHubMcpToolError(f"This turn's signed identity is unusable: {error}") from error

    @staticmethod
    def _headers(capability: str | None) -> dict[str, str]:
        if not capability:
            # Never fall back to an anonymous or service identity.
            raise BawtHubMcpToolError("BawtHub tools need a signed turn identity, which this turn lacks")
        # The signed turn alone authenticates at the :8001 gate, which refuses
        # a turn sent together with a service key as ambiguous.
        return {TASK_TURN_CONTEXT_HEADER: capability}

    def _offers_what_is_usable(self) -> bool:
        usable = self._usable_now()
        if self._allowlist is not None:
            usable &= self._allowlist
        return usable == READY_WHILE_LISTED & {t.name for t in self._catalog}

    def _load_catalog(self, capability: str | None) -> list[McpToolDefinition]:
        headers = self._headers(capability)  # identity first, even on a warm cache
        now = time.monotonic()
        if (self._catalog and self._catalog_at > _forgotten_at and now - self._catalog_at < CATALOG_TTL_SECONDS
                and self._offers_what_is_usable()):
            return self._catalog
        try:
            raw = run_bounded(self._list_async(headers), self._timeout)
        except Exception as error:
            logger.warning("BawtHub MCP discovery failed: %s", error_text(error))
            raise BawtHubMcpToolError(f"BawtHub tools are unavailable: {error_text(error)}") from error
        self._catalog = [
            McpToolDefinition(
                name=t.name,
                description=t.description or "",
                # mcp SDK 2.x names it input_schema; 1.x used inputSchema.
                input_schema=(getattr(t, "input_schema", None) or getattr(t, "inputSchema", None)
                              or {"type": "object", "properties": {}}),
                read_only=_read_only_hint(t),
            )
            for t in raw
            if self._allowlist is None or t.name in self._allowlist
        ]
        self._catalog_at = now
        return self._catalog

    @asynccontextmanager
    async def _session(self, headers: dict[str, str], limit: float):
        import httpx2
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client
        from mcp.shared._httpx_utils import (
            MCP_DEFAULT_SSE_READ_TIMEOUT,
            MCP_DEFAULT_TIMEOUT,
            create_mcp_http_client,
        )

        async with create_mcp_http_client(
            headers=headers,
            # The SDK stops reading after 300 s, less than some tools take.
            timeout=httpx2.Timeout(MCP_DEFAULT_TIMEOUT, read=max(limit, MCP_DEFAULT_SSE_READ_TIMEOUT)),
        ) as http_client:
            async with streamable_http_client(self._url, http_client=http_client) as (read, write, *_):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session

    async def _list_async(self, headers: dict[str, str]):
        async with self._session(headers, self._timeout) as session:
            return (await session.list_tools()).tools

    async def _call_async(self, headers: dict[str, str], name: str, arguments: dict[str, Any]):
        async with self._session(headers, call_timeout(name, arguments, self._timeout)) as session:
            return await session.call_tool(name, arguments)
