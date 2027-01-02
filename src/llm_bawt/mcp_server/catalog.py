"""Compact discovery metadata without changing dispatch or validation.

FastMCP still owns callable signatures and validation. Each tool declares its
model-facing description, access and published fields where it is registered; the
public list_tools seam only trims the published schema. Schema titles are
annotations, not field names; never recursively strip arbitrary keys.

TASK-1555: call_tool also re-emits JSON result text without whitespace.
FastMCP renders a tool's dict/list result with ``indent=2``, and every
newline and indent is a model token: the same payload costs ~45% more.
"""

import asyncio
import json
import logging
from collections.abc import Callable, Iterable
from copy import deepcopy
from typing import Any

from mcp.types import CallToolResult, TextContent, Tool

from .approval_interceptor import ApprovalAwareFastMCP, PolicyResult, policy_result
from .. import computer_access
from ..renaming import renamed_bots
from .bot_access import ToolBotAccess
from .bot_access_identity import trusted_caller
from .content_provenance import ToolContentProvenance
from .inter_bot_sender import with_identity_note
from .tool_access import Access
from agent_bridge.computer_lock import HELD_MCP_TOOLS, HELD_MESSAGE
from agent_bridge.content_provenance import external_source, provenance_envelope
from agent_bridge.mcp_call_context import MCP_CALL_CONTEXT_KEY
from llm_bawt.ready_tools import READY_WHILE_LISTED
from llm_bawt.ready_tools.preload import mark_ready, resolve_always_loaded

logger = logging.getLogger(__name__)

# A compact pointer on every tool works even when discovery loads one schema only.
# Group references are loaded on demand, not injected with the whole catalog.
REFERENCE_GROUPS: dict[str, tuple[str, ...]] = {
    "tasks": ("tasks_", "steps_", "projects_", "activity_", "initiative_", "inspect_bawthub_"),
    "memory-history": ("messages_", "context_", "system_", "profile", "working_memory_", "tool_calls", "companion_", "dreams"),
    "sessions-delivery": ("sessions_", "bots_", "agent_", "self_", "schedule_", "topic_", "call_"),
    "ops-media": ("email_", "calendar_", "youtube_", "ops_", "host_access_", "secret_", "provider_key", "admin_change", "monitors_", "media_", "generate_", "web_", "speech_", "home_audio_", "home_look_at", "avatar_", "vrchat", "notify_", "notifications_", "browser_", "attachment_", "pdf_", "usage_", "playground_", "ui_", "computer_", "bug_report"),
}


def tool_reference(name: str) -> str:
    """Return a skill-relative reference for a known tool family."""
    for group, prefixes in REFERENCE_GROUPS.items():
        if name.startswith(prefixes):
            return f"bawthub-mcp/references/{group}.md"
    raise ValueError(f"No skill reference for MCP tool {name!r}")


def published_schema(schema: dict[str, Any], keep: frozenset[str] | None) -> dict[str, Any]:
    """The schema with only the ``keep`` fields; all of it when ``keep`` is None."""
    if keep is None:
        return schema
    result = dict(schema)
    result["properties"] = {k: v for k, v in schema.get("properties", {}).items() if k in keep}
    if "required" in schema:
        result["required"] = [k for k in schema["required"] if k in keep]
    refs = json.dumps(result["properties"])
    if "$defs" in schema:
        defs = {k: v for k, v in schema["$defs"].items() if f'"#/$defs/{k}"' in refs}
        if defs:
            result["$defs"] = defs
        else:
            result.pop("$defs")
    return result


def _caller_bot() -> str | None:
    try:
        caller = trusted_caller()
        if caller is not None:
            return caller.bot_id or None
    except Exception:
        pass  # bad/expired header: unknown caller
    return None


def _image_generation_ready() -> bool:
    from llm_bawt.media.availability import configured_providers  # noqa: PLC0415 — keep catalog imports light

    return bool(configured_providers("image"))


# TASK-3682: tools that need the operator's own setup (an API key) aren't
# listed until it exists, so a bot never offers one that can only fail.
# Checked per listing: connecting the key turns the tool on without a restart.
SETUP_GATED_TOOLS = {"generate_image": _image_generation_ready}
SETUP_CHECK_TIMEOUT = 2.0  # seconds; a slow or failed check keeps the tool listed


async def unavailable_setup_tools() -> frozenset[str]:
    """Setup-gated tools whose setup is missing right now. Never raises."""
    async def missing(name, ready) -> str | None:
        try:
            ok = await asyncio.wait_for(asyncio.to_thread(ready), SETUP_CHECK_TIMEOUT)
        except Exception as exc:
            logger.warning("Setup check for %s failed (%s); keeping it listed", name, type(exc).__name__)
            return None
        return None if ok else name
    results = await asyncio.gather(*(missing(n, r) for n, r in SETUP_GATED_TOOLS.items()))
    return frozenset(name for name in results if name)

# JSON Schema locations that hold schemas (not arbitrary user data/defaults).
_SCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SCHEMA_LISTS = ("allOf", "anyOf", "oneOf", "prefixItems")
_SCHEMA_SINGLES = (
    "additionalProperties", "unevaluatedProperties", "propertyNames", "items",
    "contains", "not", "if", "then", "else", "additionalItems", "unevaluatedItems",
)


def compact_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Copy a schema, dropping only presentation titles at schema nodes."""
    result = deepcopy(schema)

    def visit(node: Any) -> None:
        if not isinstance(node, dict):
            return
        node.pop("title", None)
        # TASK-2972: published-only filler. Validation still uses the
        # registered schema, so explicit null stays accepted.
        options = node.get("anyOf")
        if isinstance(options, list) and len(options) == 2 and {"type": "null"} in options:
            other = next(o for o in options if o != {"type": "null"})
            if isinstance(other, dict) and not (set(other) & set(node) - {"anyOf"}):
                del node["anyOf"]
                node.update(other)
                node.pop("title", None)
        if "default" in node:
            value = node["default"]
            if value is None or value is False or value == "" or value == []:
                del node["default"]
        for key in _SCHEMA_MAPS:
            children = node.get(key)
            if isinstance(children, dict):
                for child in children.values():
                    visit(child)
        for key in _SCHEMA_LISTS:
            children = node.get(key)
            if isinstance(children, list):
                for child in children:
                    visit(child)
        for key in _SCHEMA_SINGLES:
            child = node.get(key)
            if isinstance(child, list):  # draft-07 tuple items
                for entry in child:
                    visit(entry)
            else:
                visit(child)

    visit(result)
    return result


def compact_json_text(block: Any) -> Any:
    """``block`` with JSON text re-serialized without whitespace; else as-is.

    Only text that parses as a JSON object or array changes, and it decodes to
    the same value: nothing is dropped or reordered. Non-ASCII stays literal,
    as FastMCP wrote it.
    """
    if not isinstance(block, TextContent) or block.text[:1] not in ("{", "["):
        return block
    try:
        value = json.loads(block.text)
    except ValueError:
        return block
    compact = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return block if compact == block.text else block.model_copy(update={"text": compact})


def reports_failure(content: list[Any]) -> bool:
    """Whether a result says nothing but that the call failed.

    Tools refuse with ``{"error": ...}`` (a list tool with ``[{"error": ...}]``).
    A record with its own ``id`` is an answer: its error is about that job.
    """
    values: list[Any] = []
    for block in content:
        try:
            value = json.loads(block.text) if isinstance(block, TextContent) else None
        except ValueError:
            value = None
        values += value if isinstance(value, list) else [value]
    return bool(values) and all(
        isinstance(value, dict) and value.get("error") and "id" not in value for value in values)


def finished_call_result(result: Any) -> Any:
    """A tool's ``CallToolResult`` as the caller gets it: every JSON text block
    compacted, and ``is_error`` set when the tool answered with an error.

    Structured content and any other shape (an input-required result) pass
    through unchanged.
    """
    if not isinstance(result, CallToolResult) or isinstance(result, PolicyResult):
        return result
    content = [compact_json_text(block) for block in result.content]
    failed = bool(result.is_error) or reports_failure(content)
    if failed == bool(result.is_error) and all(new is old for new, old in zip(content, result.content)):
        return result
    return result.model_copy(update={"content": content, "is_error": failed})


def label_external_result(result: Any, source: str | None) -> Any:
    """Keep output schemas and image blocks intact; label every result view."""
    if source is None or not isinstance(result, CallToolResult) or isinstance(result, PolicyResult):
        return result
    provenance = {
        "untrusted_content": True, "source": source,
        "applies_to": ["content", "structuredContent"],
    }
    content = [
        block.model_copy(update={"text": provenance_envelope(block.text, source)})
        if isinstance(block, TextContent) else block
        for block in result.content
    ]
    # Standard MCP result metadata scopes provenance over BOTH representations.
    # Do not change structuredContent: clients validate it against outputSchema.
    return result.model_copy(update={
        "content": content,
        "meta": {**(result.meta or {}), "content_provenance": provenance},
    })


#: The description and fields (None: its own) to publish now; None leaves the tool out.
Listing = Callable[[], "tuple[str, dict[str, Any] | None] | None"]


class CatalogFastMCP(ApprovalAwareFastMCP):
    """Approval-aware server with a compact, skill-linked discovery catalog."""

    def __init__(self, *args, bot_policy_resolver=None, content_store_provider=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.bot_access = ToolBotAccess(bot_policy_resolver)
        self.content_provenance = ToolContentProvenance(content_store_provider)
        self.published_fields: dict[str, frozenset[str]] = {}
        self.listings: dict[str, Listing] = {}
        self._last_listed: dict[str, tuple[str, dict[str, Any] | None] | None] = {}

    def end_listen_streams(self) -> None:
        """End every open ``subscriptions/listen`` stream, for a server stop.

        Claude clients hold one open to notice when this server goes away. The
        library doesn't end them at shutdown, so an open one blocks the exit.
        """
        entry = self._lowlevel_server.get_request_handler("subscriptions/listen")
        if entry is not None:
            entry.handler.close()

    def add_tool(self, fn, name=None, *, access: Access, description: str | None = None,
                 published_fields: Iterable[str] | None = None, listing: Listing | None = None, **kwargs):
        """Register one tool with everything the server needs to know about it.

        ``description`` is what bots read (at most 100 tokens; the docstring is
        for developers and stands in only when there is none). Keep side effects
        and call-critical constraints in it, not types, defaults or tutorials.
        ``published_fields``: the heavy tools publish only the fields bots
        actually use. Hidden fields stay registered and accepted, so a pinned
        session that still sends one keeps working (TASK-2973).
        ``listing``: for a tool whose choices depend on what is connected. It is
        asked at every listing for the description and fields to publish, or None
        to leave the tool out. Calls are still checked against ``fn``.
        Names and fields are contracts: approval policies and saved calls use
        them. See docs/MCP_TOOL_DESIGN.md.
        """
        name = name or fn.__name__
        if description is not None:
            description = f"{description} Details: {tool_reference(name)}."
        wrapped = self.content_provenance.register(name, with_identity_note(fn))
        wrapped = self.bot_access.register(name, wrapped, access)
        super().add_tool(wrapped, name, description=description, **kwargs)
        if published_fields is not None:
            self.published_fields[name] = frozenset(published_fields)
        if listing is not None:
            self.listings[name] = listing

    def tool(self, name: str | None = None, *, access: Access, **kwargs):
        """Decorator form of ``add_tool``."""
        def register(fn):
            self.add_tool(fn, name, access=access, **kwargs)
            return fn
        return register

    async def call_tool(self, name, arguments, context=None):
        # TASK-4564: a renamed bot's old name reaches it, before any access check.
        # The call itself goes on as sent: its signature covers those arguments,
        # and the names are replaced once that is checked.
        arguments = arguments or {}
        public = dict(renamed_bots.rewrite(arguments))
        public.pop(MCP_CALL_CONTEXT_KEY, None)
        # Avoid doomed ASK cards. The registered callable checks again at
        # execution, including approved execution's bypass of call_tool.
        await self.bot_access.preflight(name, public)
        if name in HELD_MCP_TOOLS and await asyncio.to_thread(computer_access.tools_held):
            return policy_result({"status": "held", "error": HELD_MESSAGE})
        await self.content_provenance.check(name, public, preflight=True)
        result = finished_call_result(await super().call_tool(name, arguments, context))
        return label_external_result(result, external_source(name))

    async def call_approved_tool(self, name, arguments, **kwargs):
        result = finished_call_result(await super().call_approved_tool(name, arguments, **kwargs))
        return label_external_result(result, external_source(name))

    async def _listed_now(self, tool: Tool) -> Tool | None:
        """The tool as its ``listing`` has it now, or as last known when that can't be read."""
        if (listing := self.listings.get(tool.name)) is None:
            return tool
        try:
            now = await asyncio.wait_for(asyncio.to_thread(listing), SETUP_CHECK_TIMEOUT)
            self._last_listed[tool.name] = now
        except Exception as exc:
            logger.warning("Listing for %s failed (%s); using the last one", tool.name, type(exc).__name__)
            if tool.name not in self._last_listed:
                return tool
            now = self._last_listed[tool.name]
        if now is None:
            return None
        description, fields = now
        return tool.model_copy(update={
            "description": f"{description} Details: {tool_reference(tool.name)}.",
            "input_schema": tool.input_schema if fields is None else {**tool.input_schema, "properties": fields}})

    async def list_tools(self) -> list[Tool]:
        listed = await asyncio.gather(*(self._listed_now(tool) for tool in await super().list_tools()))
        tools = [tool for tool in listed if tool is not None]
        unset = await unavailable_setup_tools()
        if unset:
            tools = [tool for tool in tools if tool.name not in unset]
        preload = await resolve_always_loaded(_caller_bot())
        return [
            mark_ready(tool.model_copy(update={
                "input_schema": published_schema(
                    compact_schema(tool.input_schema), self.published_fields.get(tool.name)),
            }), tool.name in preload or tool.name in READY_WHILE_LISTED)
            for tool in tools
        ]
