"""Compact discovery metadata without changing dispatch or validation.

FastMCP still owns callable signatures and validation. The public list_tools seam
only replaces model-facing descriptions and removes generated schema titles.
Titles are annotations, not field names; never recursively strip arbitrary keys.

TASK-1555: call_tool also re-emits JSON result text without whitespace.
FastMCP renders a tool's dict/list result with ``indent=2``, and every
newline and indent is a model token: the same payload costs ~45% more.
"""

import asyncio
import json
import logging
from copy import deepcopy
from typing import Any

from mcp.types import CallToolResult, TextContent, Tool

from mcp.server.mcpserver.exceptions import ToolError

from .approval_interceptor import ApprovalAwareFastMCP, PolicyResult
from .catalog_contracts import TOOL_SUMMARIES, tool_description
from .bot_access import ToolBotAccess, invocation_context
from .bot_access_identity import service_request, trusted_caller
from .bot_access_manifest import APP_INTERNAL_TOOLS
from .content_provenance import ToolContentProvenance
from agent_bridge.content_provenance import external_source, provenance_envelope
from agent_bridge.mcp_call_context import MCP_CALL_CONTEXT_KEY

APP_INTERNAL_ERROR = "Unknown tool: {name}"
logger = logging.getLogger(__name__)

# TASK-2970/2972: Claude Code defers every MCP tool behind ToolSearch unless
# the server marks it with this _meta key. Which tools load up front comes from
# the global ``mcp_always_loaded_tools`` setting: {"default": [...], "<tag>": [...]}.
# A caller gets the union of its tags' lists, else "default". Bot identity is
# fixed for an SDK session, so each bot's list stays byte-stable for caching.
ALWAYS_LOAD_META = "anthropic/alwaysLoad"
ALWAYS_LOADED_SETTING = "mcp_always_loaded_tools"


# TASK-2973: the heavy tools publish only the fields bots actually use (30-day
# tool_call_records). Hidden fields stay registered and accepted, so a pinned
# session that still sends one keeps working. The full tasks_update schema is
# named in the tool description instead.
PUBLISHED_FIELDS = {
    "bots_send_message": frozenset({
        "message", "target_bot_id", "targets", "task_id", "idempotency_key",
        "message_kind", "delivery", "wait_for_reply", "timeout_seconds",
        "separate_message_reason", "session",
    }),
    "tasks_update": frozenset({
        "task_id", "status", "response", "outcome", "waiting_on", "waiting_reason",
        "blocked_reason", "associate_current_turn", "bot_id", "agent_bot_id",
        "add_image_urls", "image_role", "image_captions", "replace_current_results",
        "check_links", "add_spec_artifacts", "release", "release_components",
    }),
    "tasks_create": frozenset({
        "title", "description", "priority", "status", "bot_id", "agent_bot_id",
        "associate_current_turn", "image_urls", "image_role", "image_captions",
        "outcome", "steps", "project_id", "blocked_reason", "waiting_on",
        "waiting_reason", "spec_artifacts",
    }),
}


def published_schema(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    keep = PUBLISHED_FIELDS.get(name)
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


MAX_ALWAYS_LOADED = 20  # one tag must not preload the whole catalog
# Last good list per bot: a transient DB error keeps a bot's tools array (and
# so its cached prompt prefix) unchanged instead of flipping to the default.
_last_resolved: dict[str, frozenset[str]] = {}


def _code_default() -> dict:
    from llm_bawt.setting_definitions import SETTING_DEFINITIONS
    return SETTING_DEFINITIONS[ALWAYS_LOADED_SETTING].default


def always_loaded_tools(config: dict, caller_tags=None) -> frozenset[str]:
    """Tool names to preload: the union of the caller's tag lists, else "default"."""
    def names(key):
        value = config.get(key)
        return {n for n in value if isinstance(n, str)} if isinstance(value, list) else set()

    selected: set[str] = set()
    for tag in sorted(caller_tags or ()):
        selected |= names(tag)
    if not selected:
        selected = names("default") or set(_code_default()["default"])
    return frozenset(sorted(selected)[:MAX_ALWAYS_LOADED])


PRELOAD_RESOLVE_TIMEOUT = 2.0  # seconds; a slow DB keeps the last good list


def _caller_bot() -> str | None:
    try:
        caller = trusted_caller("tools/list", {})
        if caller is not None and caller.kind != "service":
            return caller.bot_id or None
    except Exception:
        pass  # bad/expired header: unknown caller
    return None


def _resolve_from_db(bot_id: str | None) -> frozenset[str]:
    from llm_bawt.bot_tags.facade import BotTags
    from llm_bawt.runtime_setting_resolution import resolve_global_runtime_setting
    from llm_bawt.utils.config import Config

    config = resolve_global_runtime_setting(Config(), ALWAYS_LOADED_SETTING)
    if not isinstance(config, dict):
        config = _code_default()
    tags = frozenset()
    if bot_id:
        snapshot = BotTags().snapshot()
        if not snapshot.available:
            raise RuntimeError("tag snapshot unavailable")
        tags = snapshot.tags.get(bot_id, frozenset())
    return always_loaded_tools(config, tags)


async def resolve_always_loaded() -> frozenset[str]:
    """This request's preload set. Never raises and never blocks the event loop:
    the DB reads run off-loop with a short bound; any failure or timeout keeps
    the caller's last good list so its cached prompt prefix doesn't flip."""
    bot_id = _caller_bot()
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(_resolve_from_db, bot_id), PRELOAD_RESOLVE_TIMEOUT)
    except Exception as exc:
        logger.warning("Always-loaded tools unresolved (%s); keeping last list",
                       type(exc).__name__)
        return _last_resolved.get(bot_id or "", always_loaded_tools(_code_default()))
    _last_resolved[bot_id or ""] = result
    return result


def _app_service_call(name: str, arguments: dict) -> bool:
    """Whether this call carries the app's own signed service principal."""
    try:
        caller = trusted_caller(name, arguments)
    except Exception:
        return False
    return caller is not None and caller.kind == "service"

# TASK-2873: app-internal tools. Bots never see or call them: messages_add
# writes a history row, which a bot used as fake memory. The app's own writes
# arrive over the signed service transport and still go through.
SERVICE_ONLY_TOOLS = frozenset({"messages_add"})
SERVICE_ONLY_ERROR = "Unknown tool"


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


def compact_call_result(result: Any) -> Any:
    """A tool's ``CallToolResult`` with every JSON text content block compacted.

    Structured content and any other shape (an input-required result) pass
    through unchanged.
    """
    if not isinstance(result, CallToolResult) or isinstance(result, PolicyResult):
        return result
    content = [compact_json_text(block) for block in result.content]
    if all(new is old for new, old in zip(content, result.content)):
        return result
    return result.model_copy(update={"content": content})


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


class CatalogFastMCP(ApprovalAwareFastMCP):
    """Approval-aware server with a compact, skill-linked discovery catalog."""

    def __init__(self, *args, bot_policy_resolver=None, content_store_provider=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.bot_access = ToolBotAccess(bot_policy_resolver)
        self.content_provenance = ToolContentProvenance(content_store_provider)

    def add_tool(self, fn, name=None, *args, **kwargs):
        wrapped = self.content_provenance.register(name or fn.__name__, fn)
        wrapped = self.bot_access.register(name or fn.__name__, wrapped)
        return super().add_tool(wrapped, name, *args, **kwargs)

    async def call_tool(self, name, arguments, context=None):
        public = dict(arguments or {})
        public.pop(MCP_CALL_CONTEXT_KEY, None)
        if name in SERVICE_ONLY_TOOLS and not service_request():
            raise ToolError(f"{SERVICE_ONLY_ERROR}: {name}")
        if name in APP_INTERNAL_TOOLS and not _app_service_call(name, public):
            raise ToolError(APP_INTERNAL_ERROR.format(name=name))
        with invocation_context(name, public):
            # Avoid doomed ASK cards. The registered callable checks again at
            # execution, including approved execution's bypass of call_tool.
            await self.bot_access.preflight(name, public)
            await self.content_provenance.check(name, public, preflight=True)
            result = compact_call_result(await super().call_tool(name, arguments, context))
            return label_external_result(result, external_source(name))

    async def call_approved_tool(self, name, arguments, **kwargs):
        if name in APP_INTERNAL_TOOLS:  # never a bot's to request (TASK-2874)
            raise ToolError(APP_INTERNAL_ERROR.format(name=name))
        with invocation_context(name, arguments):
            result = compact_call_result(await super().call_approved_tool(name, arguments, **kwargs))
            return label_external_result(result, external_source(name))

    async def list_tools(self) -> list[Tool]:
        tools = [tool for tool in await super().list_tools()
                 if tool.name not in APP_INTERNAL_TOOLS]
        if not service_request():
            tools = [tool for tool in tools if tool.name not in SERVICE_ONLY_TOOLS]
        unset = await unavailable_setup_tools()
        if unset:
            tools = [tool for tool in tools if tool.name not in unset]
        preload = await resolve_always_loaded()
        return [
            tool.model_copy(update={
                # Unmigrated/new tools remain callable and discoverable. Tests
                # require explicit coverage before they can land in this repo.
                "description": tool_description(tool.name)
                if tool.name in TOOL_SUMMARIES else tool.description,
                "input_schema": published_schema(tool.name, compact_schema(tool.input_schema)),
                **({"meta": {**(tool.meta or {}), ALWAYS_LOAD_META: True}}
                   if tool.name in preload else {}),
            })
            for tool in tools
        ]
