"""Tool executor for LLM tool calls.

Executes tool calls by routing them to the appropriate backend
and returning formatted results. The built-in tools are declared in
``tools/definitions.py``; everything else comes from an MCP server.
"""

import logging
import threading
from itertools import zip_longest
from datetime import UTC, datetime
from typing import Callable, TYPE_CHECKING

from agent_bridge.computer_lock import HELD_MESSAGE
from agent_bridge.content_provenance import (
    external_source, provenance_envelope, remote_mcp_source,
)

from .parser import ToolCall, format_tool_result, tool_result_is_error
from .taint import (
    confirmation_required_message,
    label_untrusted,
    needs_confirmation_reason,
)
from .definitions import TOOL_SEARCH_NAME, normalize_legacy_tool_call
from llm_bawt.settings_locations import INTEGRATIONS_SETTINGS

if TYPE_CHECKING:
    from ..integrations.ha_mcp.client import HomeAssistantNativeClient
    from ..integrations.newsapi.client import NewsAPIClient
    from ..integrations.web_fetch.client import WebFetchClient
    from ..search.base import SearchClient
    from ..core.model_lifecycle import ModelLifecycleManager
    from ..utils.config import Config

logger = logging.getLogger(__name__)

#: History notes that carry a past turn's tool results as text
#: (memory/context_selection.py TOOL_RESULT_PREFIXES).
_TOOL_RESULT_NOTE_PREFIXES = ("[Tool Results]", "[Tool Results @ ", "[Tools used:")

# Local tools that only look things up (TASK-3483): calls to these may run
# side by side with other reads from the same model response.
READ_ONLY_LOCAL_TOOLS = frozenset({
    "search", "web_search", "news", "news_search", "web_fetch",
    "time", "get_current_time", "list_models", "get_current_model",
})

# Try to get service logger for verbose tool result logging
try:
    from ..service.logging import get_service_logger
    slog = get_service_logger(__name__)
except ImportError:
    slog = None


class ToolExecutor:
    """Executes local tool calls and discovered (BawtHub and remote) MCP tools.

    Routes tool calls to the appropriate backend and formats results
    for injection back into the conversation.
    """

    # Default maximum number of tool calls per conversation turn (prevent infinite loops)
    DEFAULT_MAX_TOOL_CALLS = 20

    def __init__(
        self,
        search_client: "SearchClient | None" = None,
        ha_native_client: "HomeAssistantNativeClient | None" = None,
        news_client: "NewsAPIClient | None" = None,
        web_fetch_client: "WebFetchClient | None" = None,
        model_lifecycle: "ModelLifecycleManager | None" = None,
        config: "Config | None" = None,
        user_id: str = "",  # Required - must be passed explicitly
        bot_id: str = "",
        trigger_message_id: str | None = None,
        turn_id: str | None = None,
        content_store=None,
        bawthub_mcp=None,
        turn_capability: str | None = None,
        remote_mcp=None,
        inline_loaded_schemas: bool = False,
        cancel_event: "threading.Event | None" = None,
    ):
        """Initialize the executor.

        Args:
            search_client: Search client for web search operations.
            ha_native_client: Home Assistant native MCP client.
            news_client: NewsAPI client for news search/headlines.
            web_fetch_client: Web fetch client for reading web page content.
            model_lifecycle: Model lifecycle manager for model switching.
            user_id: Current user ID for profile operations (required).
            bot_id: Current bot ID for bot personality operations.
            inline_loaded_schemas: Text-format (ReAct) loops have no schema
                channel, so tool_search also returns the loaded tools' usage.
            cancel_event: The turn's Stop. A running read-only BawtHub MCP call
                is abandoned when it is set; writes run to completion.
        """
        if not user_id:
            raise ValueError("user_id is required for ToolExecutor")
        self.search_client = search_client
        self.ha_native_client = ha_native_client
        self.news_client = news_client
        self.web_fetch_client = web_fetch_client
        self.model_lifecycle = model_lifecycle
        self.config = config
        self.user_id = user_id
        self.bot_id = bot_id.lower().strip()  # Normalize to match ProfileManager
        self._call_count = 0
        self._count_lock = threading.Lock()
        # Per-turn external-content taint (see tools/taint.py).
        self.trigger_message_id = trigger_message_id
        self.turn_id = turn_id
        self._content_store = content_store
        # BawtHub MCP (TASK-2599): allowlisted, called under this turn's own
        # identity; schemas a tool_search loaded join later rounds.
        self.bawthub_mcp = bawthub_mcp
        self.turn_capability = turn_capability
        # Granted remote MCP servers (TASK-2610): a per-turn RemoteMcpTurn whose
        # <slug>__<tool> schemas load through the same tool_search.
        self.remote_mcp = remote_mcp
        self.mcp_loaded: dict = {}
        self.inline_loaded_schemas = inline_loaded_schemas
        self.cancel_event = cancel_event
        self.external_content_seen = False
        # Get max tool calls from config (0 = unlimited)
        self._max_tool_calls = getattr(config, 'MAX_TOOL_CALLS_PER_TURN', self.DEFAULT_MAX_TOOL_CALLS) if config else self.DEFAULT_MAX_TOOL_CALLS

        # Tool dispatch table - maps tool names to handler methods
        # New consolidated tools
        self._handlers: dict[str, Callable[[ToolCall], str]] = {
            # Consolidated tools (new)
            "search": self._execute_search,
            "news": self._execute_news,
            "web_fetch": self._execute_web_fetch,
            "model": self._execute_model,
            "time": self._execute_time,

            # Legacy tools (backward compatibility) - route through consolidated
            "web_search": self._execute_search,
            "news_search": self._execute_search,
            "list_models": self._execute_model,
            "get_current_model": self._execute_model,
            "switch_model": self._execute_model,
            "get_current_time": self._execute_time,
        }

    def reset_call_count(self):
        """Reset local state; durable exposure for the same turn stays sticky."""
        self._call_count = 0
        self.external_content_seen = False

    def _provenance_store(self):
        if self._content_store is None:
            password = getattr(self.config, "POSTGRES_PASSWORD", "")
            if isinstance(password, str) and password.strip():
                from ..service.dependencies import get_content_provenance_store

                self._content_store = get_content_provenance_store(self.config)
        return self._content_store

    def _content_turn(self):
        from ..content_provenance import ContentTurn

        # Non-service callers use their persisted triggering message as the
        # stable turn key. Missing identity is rejected by the store.
        return ContentTurn(
            self.bot_id, self.user_id, self.turn_id or self.trigger_message_id or "",
            self.trigger_message_id or "",
        )

    def _admit_content(self, call: ToolCall, source: str | None) -> str | None:
        """Register external exposure before dispatch.

        Local tools make no prompt-persistent writes: memory and trait writes
        are BawtHub MCP calls, which its server admits against this same turn.
        """
        try:
            store = self._provenance_store()
            if store is not None:
                turn = self._content_turn()
                if source:
                    store.expose(turn)
                else:
                    self.external_content_seen |= store.seen(turn)
            if source:
                self.external_content_seen = True
        except Exception:
            logger.warning("Content provenance source/audit unavailable; native call held")
            return "Held: content provenance is unavailable. Nothing was executed."
        return None

    def can_execute_more(self) -> bool:
        """Check if more tool calls are allowed this turn."""
        # 0 means unlimited
        if self._max_tool_calls == 0:
            return True
        return self._call_count < self._max_tool_calls

    def is_read_only(self, name: str) -> bool:
        """Whether a call only reads, so it may run beside other reads (TASK-3483).

        Local lookups are known reads; a BawtHub MCP tool is one when its
        server marks it readOnlyHint. tool_search changes what is loaded,
        and HA, remote MCP and unknown tools never count as reads.
        """
        if name in READ_ONLY_LOCAL_TOOLS:
            return True
        if self.bawthub_mcp is None or name in self._handlers or name == TOOL_SEARCH_NAME:
            return False
        if self.remote_mcp is not None and self.remote_mcp.allows(name):
            return False
        if self.ha_native_client and self.ha_native_client.is_ha_tool(name):
            return False
        cached = getattr(self.bawthub_mcp, "cached_catalog", None)
        tool = self.mcp_loaded.get(name) or next(
            (t for t in (cached() if cached else []) if t.name == name), None)
        return bool(getattr(tool, "read_only", False))

    def execute(self, tool_call: ToolCall) -> str:
        """Execute a tool call and return formatted result.

        Args:
            tool_call: The parsed tool call to execute.

        Returns:
            Formatted result string for injection into conversation.
        """
        with self._count_lock:  # parallel reads share the count (TASK-3483)
            if not self.can_execute_more():
                return format_tool_result(
                    tool_call.name,
                    None,
                    error=f"Too many tool calls this turn (max {self._max_tool_calls})"
                )
            self._call_count += 1

        # An exact advertised BawtHub MCP name dispatches as itself, before
        # legacy aliases (e.g. get_model -> get_current_model) can rewrite it.
        mcp = self.bawthub_mcp
        remote = self.remote_mcp
        remote_exact = remote is not None and remote.allows(tool_call.name)
        mcp_exact = remote_exact or (
            (mcp is not None or remote is not None) and tool_call.name == TOOL_SEARCH_NAME
        ) or self._mcp_offers(tool_call.name)

        # Normalize legacy tool names to consolidated tools
        original_name = tool_call.name
        new_name, merged_args = (
            (tool_call.name, tool_call.arguments) if mcp_exact
            else normalize_legacy_tool_call(tool_call.name, tool_call.arguments)
        )

        # Create normalized tool call
        normalized_call = ToolCall(
            name=new_name,
            arguments=merged_args,
            raw_text=tool_call.raw_text,
            tool_use_id=tool_call.tool_use_id,
            images=tool_call.images,  # the caller's own list: results fill it
        )

        if original_name != new_name:
            logger.debug(f"Normalized legacy tool '{original_name}' -> '{new_name}'")

        logger.debug("Executing native tool: %s", normalized_call.name)

        result: str
        source = (remote_mcp_source(normalized_call.name) if remote_exact
                  else external_source(normalized_call.name, native=True))
        try:
            content_hold = self._admit_content(normalized_call, source)
            if content_hold:
                return format_tool_result(normalized_call.name, None, error=content_hold)
            is_ha_native = bool(
                self.ha_native_client and self.ha_native_client.is_ha_tool(normalized_call.name)
            )
            held = self._held_after_external_content(
                normalized_call.name, normalized_call.arguments, ha_native=is_ha_native,
            )
            if held:
                return held

            if is_ha_native:
                return self._execute_ha_native_tool(normalized_call)
            if remote_exact:
                # Falls through to the provenance label below.
                result = self._execute_remote_mcp(normalized_call)
            elif mcp_exact:
                if normalized_call.name == TOOL_SEARCH_NAME:
                    return self._execute_tool_search(normalized_call)
                return self._execute_bawthub_mcp(normalized_call)
            elif handler := self._handlers.get(normalized_call.name):
                result = handler(normalized_call)
            else:
                result = format_tool_result(
                    normalized_call.name,
                    None,
                    error=f"Unknown tool: {normalized_call.name}"
                )
        except Exception as e:
            logger.exception(f"Tool execution failed: {normalized_call.name}")
            result = format_tool_result(normalized_call.name, None, error=str(e))

        if source:
            # Keep the native status wrapper intact and label errors too: a
            # failed read can return an attacker-controlled response body.
            from .parser import strip_tool_result_tags

            data = provenance_envelope(strip_tool_result_tags(result), source)
            labelled = label_untrusted(data)
            result = format_tool_result(
                normalized_call.name, None if tool_result_is_error(result) else labelled,
                error=labelled if tool_result_is_error(result) else None,
            )

        # Log the result in verbose mode
        if slog:
            slog.tool_result(normalized_call.name, result)

        return result

    def mcp_tool_definitions(self, offered=()) -> list:
        """Tools a tool_search loaded this turn, for the next round's schema.

        Skips tools already in ``offered``: a search can find a tool the bot
        always has, and providers reject a request that defines one twice.
        """
        from .definitions import mcp_tools_to_tool_definitions

        names = {tool.name for tool in offered}
        return mcp_tools_to_tool_definitions(
            [tool for name, tool in self.mcp_loaded.items() if name not in names])

    def restore_loaded_tools(self, messages) -> list[str]:
        """Reload schemas an earlier turn's tool_search loaded (TASK-3482).

        Like Claude Code deriving loaded tools from ``tool_reference`` blocks
        in history: replayed tool results that list tool_references keep those
        tools callable, so the model doesn't re-run tool_search every turn.
        Names the catalog no longer offers are skipped.
        """
        import json

        if self.bawthub_mcp is None:
            return []
        names: list[str] = []
        for msg in messages or []:
            content = getattr(msg, "content", None)
            # Native turns replay past results as tool messages; text and
            # non-stream turns carry them in a "[Tool Results]" history note.
            role = getattr(msg, "role", None)
            if role == "assistant" or not isinstance(content, str):
                continue
            if role != "tool" and not content.startswith(_TOOL_RESULT_NOTE_PREFIXES):
                continue
            if '"tool_reference"' not in content:
                continue
            # Replayed results arrive bare or wrapped in <tool_result ...> tags;
            # the reference list is the line that is a JSON array.
            for line in content.splitlines():
                line = line.strip()
                if not (line.startswith("[") and '"tool_reference"' in line):
                    continue
                try:
                    refs = json.loads(line)
                except ValueError:
                    continue
                if isinstance(refs, list):
                    names += [r["tool_name"] for r in refs if isinstance(r, dict)
                              and r.get("type") == "tool_reference" and isinstance(r.get("tool_name"), str)]
        if not names:
            return []
        try:
            catalog = {t.name: t for t in self._mcp_catalog()}
        except Exception as error:  # noqa: BLE001 - tool_search reports it on use
            logger.warning("Loaded tools not restored: %s", error)
            return []
        restored = [n for n in dict.fromkeys(names) if n in catalog]
        for name in restored:
            self.mcp_loaded[name] = catalog[name]
        return restored

    def _execute_tool_search(self, tool_call: ToolCall) -> str:
        """Deferred discovery: load matching tool schemas for the next step.

        ``select:a,b`` loads exact names; any other query searches names and
        descriptions. The result is the tool_reference list the chat renders.
        """
        import json

        from ..integrations.bawthub_mcp.client import BawtHubMcpToolError, rank_tools

        query = str(tool_call.arguments.get("query") or "").strip()
        try:
            limit = max(1, min(10, int(tool_call.arguments.get("max_results") or 5)))
        except (TypeError, ValueError):
            limit = 5
        selecting = query.lower().startswith("select:")
        wanted = [n.strip() for n in query[7:].split(",") if n.strip()] if selecting else []
        found: list = []
        errors: list[str] = []
        if self.bawthub_mcp is not None:
            try:
                if selecting:
                    catalog = {t.name: t for t in self._mcp_catalog()}
                    found = [catalog[n] for n in wanted if n in catalog]
                else:
                    found = rank_tools(self._mcp_catalog(), query, limit)
            except BawtHubMcpToolError as error:
                errors.append(str(error))
        remote = self.remote_mcp
        if remote is not None:
            # Remote names, descriptions and schemas are server-supplied and
            # reach the model, so the turn is marked exposed before they do.
            extra = remote.select(wanted) if selecting else remote.search_tools(query, limit=limit)
            if extra and not self._expose_remote_discovery():
                extra = []
                errors.append("Remote MCP tools withheld: content provenance is unavailable")
            if selecting:
                found = found + extra
            else:
                # Interleave the two ranked lists so neither starves the other.
                merged = [t for pair in zip_longest(found, extra) for t in pair if t is not None]
                found = merged[:limit]
            if remote.unavailable:
                errors.append("Unavailable MCP servers: " + ", ".join(remote.unavailable))
        if not found:
            if errors:
                return format_tool_result(tool_call.name, None, error="; ".join(errors))
            return format_tool_result(tool_call.name, "No matching tools found.")
        for tool in found:
            self.mcp_loaded[tool.name] = tool
        text = json.dumps([{"type": "tool_reference", "tool_name": tool.name} for tool in found])
        if self.inline_loaded_schemas:
            from .definitions import ha_tools_to_tool_definitions

            usage = "\n".join(t.to_prompt_string() for t in ha_tools_to_tool_definitions(found))
            text += f"\n\nLoaded tools, now callable:\n{usage}"
        return format_tool_result(tool_call.name, text)

    def _mcp_catalog(self) -> list:
        """BawtHub MCP tools this bot may discover, minus names a local tool owns.

        A local tool keeps its own name: the MCP twin (e.g. web_search) would
        otherwise take over its dispatch once the catalog is loaded.
        """
        return [t for t in self.bawthub_mcp.catalog(self.turn_capability)
                if t.name not in self._handlers]

    def _mcp_offers(self, name: str) -> bool:
        mcp = self.bawthub_mcp
        return (mcp is not None and name not in self._handlers
                and mcp.allows(name, self.turn_capability))

    def _is_own_name(self, given: object) -> bool:
        """This bot's display name, unless it is another bot's slug."""
        from ..bots import get_bot

        name = str(given).strip().lower()
        own = get_bot(self.bot_id) if name != self.bot_id else None
        return own is not None and name == own.name.strip().lower() and get_bot(name) is None

    def _execute_bawthub_mcp(self, tool_call: ToolCall) -> str:
        from ..integrations.bawthub_mcp.client import BawtHubMcpToolError

        arguments = {k: v for k, v in (tool_call.arguments or {}).items() if v is not None}
        # Agents are told their slug in the prompt; a regular bot isn't, so
        # default an omitted bot_id to the caller, and read its own display name
        # ("Walter" for walter-2) as itself. The server still authorizes.
        # A core tool (TASK-3194) is callable without a tool_search load.
        cached = getattr(self.bawthub_mcp, "cached_catalog", None)
        loaded = self.mcp_loaded.get(tool_call.name) or next(
            (t for t in (cached() if cached else []) if t.name == tool_call.name), None)
        if (self.bot_id and loaded is not None
                and "bot_id" in (loaded.input_schema.get("properties") or {})
                and ("bot_id" not in arguments or self._is_own_name(arguments["bot_id"]))):
            arguments["bot_id"] = self.bot_id
        if tool_call.name == "profile" and not arguments.get("entity_id"):
            # "My profile" is this bot's; the user's is this turn's user.
            bot_entity = arguments.get("entity_type") == "bot"
            arguments["entity_id"] = self.bot_id if bot_entity else self.user_id
        try:
            # Stop abandons a read; a write runs to completion so it never
            # half-applies (Claude Code's interruptBehavior "block").
            stop = self.cancel_event if self.is_read_only(tool_call.name) else None
            text = self.bawthub_mcp.call_tool(
                self.turn_capability, tool_call.name, arguments,
                tool_use_id=tool_call.tool_use_id, stop=stop, images=tool_call.images)
        except BawtHubMcpToolError as error:
            return format_tool_result(tool_call.name, None, error=str(error))
        return format_tool_result(tool_call.name, text)

    def _expose_remote_discovery(self) -> bool:
        """Record untrusted exposure before remote tool metadata reaches the model."""
        try:
            store = self._provenance_store()
            if store is not None:
                store.expose(self._content_turn())
        except Exception:
            logger.warning("Content provenance unavailable; remote MCP discovery withheld")
            return False
        self.external_content_seen = True
        return True

    def _execute_remote_mcp(self, tool_call: ToolCall) -> str:
        """Call a granted remote MCP server's tool; the caller labels the result untrusted."""
        from ..integrations.mcp_servers.tools import RemoteMcpToolError

        # The remote schema may distinguish null from missing: send what was submitted.
        arguments = dict(tool_call.arguments or {})
        try:
            text = self.remote_mcp.call_tool(tool_call.name, arguments, images=tool_call.images)
        except RemoteMcpToolError as error:
            return format_tool_result(tool_call.name, None, error=str(error))
        return format_tool_result(tool_call.name, text)

    def _held_after_external_content(
        self, tool_name: str, arguments: dict, *, ha_native: bool = False,
    ) -> str | None:
        """Error result if this is a physical-security action in a tainted turn."""
        if not self.external_content_seen:
            return None
        reason = needs_confirmation_reason(tool_name, arguments, ha_native=ha_native)
        if not reason:
            return None
        logger.warning("Held %s after external content this turn: %s", tool_name, reason)
        return format_tool_result(tool_name, None, error=confirmation_required_message(reason))

    def _execute_search(self, tool_call: ToolCall) -> str:
        """Execute search tool - web, news, or reddit search."""
        from ..search.recency import time_range

        args = tool_call.arguments
        search_type = args.get("type", "web").lower()
        query = args.get("query", "")
        max_results = args.get("max_results", args.get("n_results", 5))

        if not query:
            return format_tool_result(tool_call.name, None, error="Missing required parameter: query")
        if search_type not in ("web", "news", "reddit"):
            return format_tool_result(
                tool_call.name, None,
                error=f"Invalid search type: '{search_type}'. Use 'web', 'news', or 'reddit'.")
        try:
            window = time_range(args.get("time_range") or args.get("recency")) or ("w" if search_type != "web" else None)
            if search_type == "reddit":
                formatted = self._search_reddit(query, max_results, window)
            else:
                formatted = self._search_web(query, int(max_results), window)
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return format_tool_result(tool_call.name, None, error=str(e))
        return format_tool_result(tool_call.name, formatted)

    def _search_web(self, query: str, max_results: int, window: str | None) -> str:
        """The same fan-out the ``web_search`` MCP tool answers from, or ``SEARCH_PROVIDER`` alone."""
        from ..search.base import format_results_for_llm
        from ..search.factory import configured_provider
        from ..search.multi import search_all

        outcome = search_all(self.config, query, max_results=max_results,
                             preferred=configured_provider(self.config), time_range=window)
        problem = outcome.problem(self.config)
        if problem:
            raise RuntimeError(problem)
        logger.info(f"Web search ({len(query)} chars) returned {len(outcome.results)} results from {outcome.providers}")
        formatted = format_results_for_llm(outcome.results[:max_results], dated=bool(window))
        if note := " ".join([*outcome.errors.values(), *([outcome.note] if outcome.note else [])]):
            formatted = f"Note: {note}\n\n{formatted}"
        return formatted

    def _search_reddit(self, query: str, max_results: int, window: str) -> str:
        """Reddit search on the one selected provider."""
        from ..search import get_search_unavailable_reason
        from ..search.base import format_results_for_llm
        from ..search.recency import newest_first, topic_words, within

        self._ensure_search_client()
        if not self.search_client:
            raise RuntimeError(get_search_unavailable_reason(self.config)
                               if self.config else "Web search not available")
        results = newest_first(within(self.search_client.search_reddit(
            topic_words(query, window), max_results=max_results, time_range=window), window))
        logger.info(f"Reddit search ({len(query)} chars) returned {len(results)} results")
        note = self._search_fallback_note()
        formatted = format_results_for_llm(results, dated=True)
        return f"{note}\n\n{formatted}" if note else formatted

    def _search_fallback_note(self) -> str | None:
        """Say so when a stand-in served the configured provider's search.

        With SEARCH_PROVIDER set to a provider that can't be used (e.g. Brave
        disconnected), ``get_search_client`` falls back to DuckDuckGo; the
        results must not read as that provider's (TASK-1562).
        """
        preferred = str(getattr(self.config, "SEARCH_PROVIDER", None) or "").lower()
        served = getattr(getattr(self.search_client, "PROVIDER", None), "value", None)
        if not preferred or not served or served == preferred:
            return None
        try:
            from ..search import get_search_unavailable_reason
            reason = get_search_unavailable_reason(self.config, preferred)
        except Exception:  # noqa: BLE001 — the note is advisory
            reason = f"{preferred} is unavailable."
        return f"Note: {reason} These results are from {served} instead."

    def _ensure_search_client(self) -> None:
        """Lazy-init the search client, and keep it on what the factory would serve now.

        Every call re-checks the selection and stored credentials, so a
        disconnect, reconnect, rotation or provider change applies to an
        existing executor; on a change the client is rebuilt.
        """
        if not self.config:
            return
        if self.search_client:
            from ..search.factory import client_is_current

            try:
                if client_is_current(self.config, self.search_client):
                    return
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Failed to re-check the search credentials: {type(e).__name__}")
            self.search_client = None
        try:
            from ..search import get_search_client
            self.search_client = get_search_client(self.config)
        except Exception as e:
            logger.warning(f"Failed to initialize search client: {e}")

    def _execute_news(self, tool_call: ToolCall) -> str:
        """Execute NewsAPI tool - article search or headlines."""
        self._ensure_news_client()
        if not self.news_client:
            return format_tool_result(
                tool_call.name,
                None,
                error=f"NewsAPI not available. Connect a NewsAPI key in {INTEGRATIONS_SETTINGS}.",
            )

        action = tool_call.arguments.get("action", "search").lower()
        query = tool_call.arguments.get("query", "")
        max_results = tool_call.arguments.get("max_results", tool_call.arguments.get("n_results", 5))

        try:
            if action == "headlines":
                country = tool_call.arguments.get("country", "us")
                category = tool_call.arguments.get("category")
                result = self.news_client.headlines(
                    query=query or None,
                    max_results=max_results,
                    country=country,
                    category=category,
                )
                logger.info(f"News headlines (country={country}, category={category}) returned")
            else:
                if not query:
                    return format_tool_result(
                        tool_call.name,
                        None,
                        error="Missing required parameter: query (required for action='search')",
                    )
                sort_by = tool_call.arguments.get("sort_by", "publishedAt")
                result = self.news_client.search(
                    query=query,
                    max_results=max_results,
                    sort_by=sort_by,
                )
                logger.info(f"News search ({len(query)} chars) returned")

            return format_tool_result(tool_call.name, result)

        except Exception as e:
            logger.error(f"News tool failed: {e}")
            return format_tool_result(tool_call.name, None, error=str(e))

    def _ensure_news_client(self) -> None:
        """Match the NewsAPI client to the key resolved for this call.

        Resolved on every call, so a key connected, rotated or disconnected
        in Settings takes effect without a restart. Without a config the
        client handed in (if any) is used as is.
        """
        if not self.config:
            return
        try:
            from ..search.credentials import resolve_key
            api_key = resolve_key(self.config, "newsapi").value
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Failed to resolve the NewsAPI key: {e}")
            self.news_client = None
            return
        if not api_key:
            self.news_client = None
            return
        if self.news_client is None or getattr(self.news_client, "_api_key", None) != api_key:
            from ..integrations.newsapi.client import NewsAPIClient
            self.news_client = NewsAPIClient(api_key=api_key)
            logger.debug("NewsAPI client initialized")

    def _computer_held(self) -> bool:
        """Whether tools that reach the computer or the home network are refused (TASK-4073)."""
        from ..computer_access import tools_held

        return self._provenance_store() is not None and tools_held()

    def _execute_web_fetch(self, tool_call: ToolCall) -> str:
        """Execute web fetch tool - retrieve web page content."""
        from ..integrations.web_fetch.public_page import read_public_page

        # Crawl4AI's browser reaches the home network, so a locked turn gets the
        # reader that can't. It also covers for Crawl4AI being down.
        held = self._computer_held()
        if not held and not self.web_fetch_client:
            self._ensure_web_fetch_client()
        fetch = read_public_page if held or not self.web_fetch_client else self.web_fetch_client.fetch

        url = tool_call.arguments.get("url", "")
        if not url:
            return format_tool_result(
                tool_call.name,
                None,
                error="Missing required parameter: url",
            )

        try:
            result = fetch(url)
            logger.info(f"Web fetch '{url}' returned {len(result)} chars")
            return format_tool_result(tool_call.name, result)
        except Exception as e:
            logger.error(f"Web fetch tool failed: {e}")
            return format_tool_result(tool_call.name, None, error=str(e))

    def _ensure_web_fetch_client(self) -> None:
        """Lazy-init web fetch client if service is available."""
        if self.web_fetch_client:
            return
        try:
            from ..integrations.web_fetch.client import shared_client
            client = shared_client()
            if client.is_available():
                self.web_fetch_client = client
                logger.debug("Web fetch client initialized")
            else:
                logger.warning("Crawl4AI service not reachable")
        except Exception as e:
            logger.warning(f"Failed to initialize web fetch client: {e}")

    def _execute_ha_native_tool(self, tool_call: ToolCall) -> str:
        """Execute an HA native MCP tool call (passthrough to HA)."""
        if self._computer_held():
            # Home Assistant is on the home network.
            return format_tool_result(tool_call.name, None, error=HELD_MESSAGE)
        if not self.ha_native_client:
            return format_tool_result(tool_call.name, None, error="HA native MCP client not available")

        tool_name = tool_call.name
        arguments = tool_call.arguments or {}

        # Strip None values — HA doesn't want them
        clean_args = {k: v for k, v in arguments.items() if v is not None}

        logger.info(f"HA native tool call: {tool_name}({', '.join(clean_args)})")
        try:
            result = self.ha_native_client.call_tool(tool_name, clean_args)
            result_len = len(result) if isinstance(result, str) else 0
            logger.debug(f"HA native tool result length: {result_len} chars")
            return format_tool_result(tool_name, result or "Done")
        except Exception as e:  # HAToolError, or anything unexpected
            logger.error(f"HA native tool call failed: {tool_name}: {e}")
            return format_tool_result(tool_name, None, error=str(e))

    def _execute_model(self, tool_call: ToolCall) -> str:
        """Execute model tool - list, current, or switch models."""
        if not self.model_lifecycle:
            return format_tool_result(
                tool_call.name,
                None,
                error="Model management not available"
            )

        action = tool_call.arguments.get("action", "").lower()
        
        # Default to 'current' if action is empty (common when LLM doesn't provide required arg)
        if not action:
            logger.debug("Model tool called with empty action, defaulting to 'current'")
            action = "current"

        if action == "list":
            return self._model_list(tool_call)
        elif action == "current":
            return self._model_current(tool_call)
        elif action == "switch":
            return self._model_switch(tool_call)
        else:
            return format_tool_result(
                tool_call.name,
                None,
                error=f"Invalid action: '{action}'. Use 'list', 'current', or 'switch'."
            )

    def _model_list(self, tool_call: ToolCall) -> str:
        """List available models."""
        try:
            models = self.model_lifecycle.get_available_models()
            current = self.model_lifecycle.current_model

            if not models:
                return format_tool_result(
                    tool_call.name,
                    "No models configured."
                )

            lines = ["Available models:"]
            for model in sorted(models):
                if model == current:
                    lines.append(f"  * {model} (current)")
                else:
                    lines.append(f"  * {model}")

            return format_tool_result(tool_call.name, "\n".join(lines))

        except Exception as e:
            logger.error(f"List models failed: {e}")
            return format_tool_result(tool_call.name, None, error=str(e))

    def _model_current(self, tool_call: ToolCall) -> str:
        """Get current model info."""
        try:
            current = self.model_lifecycle.current_model

            if not current:
                return format_tool_result(
                    tool_call.name,
                    "No model currently loaded."
                )

            model_info = self.model_lifecycle.get_model_info(current)
            if model_info:
                model_type = model_info.get("type", "unknown")
                model_id = model_info.get("model_id", model_info.get("repo_id", ""))
                description = model_info.get("description", "")

                result = f"Current model: {current}\n"
                result += f"  Type: {model_type}\n"
                if model_id:
                    result += f"  Model ID: {model_id}\n"
                if description:
                    result += f"  Description: {description}"
            else:
                result = f"Current model: {current}"

            return format_tool_result(tool_call.name, result)

        except Exception as e:
            logger.error(f"Get current model failed: {e}")
            return format_tool_result(tool_call.name, None, error=str(e))

    def _model_switch(self, tool_call: ToolCall) -> str:
        """Switch to a different model."""
        model_name = tool_call.arguments.get("model_name", "")

        if not model_name:
            return format_tool_result(
                tool_call.name,
                None,
                error="action='switch' requires 'model_name' parameter"
            )

        try:
            success, message = self.model_lifecycle.switch_model(
                model_name, owner=(self.bot_id, self.user_id)
            )

            if success:
                logger.info(f"Model switch requested: {model_name}")
                return format_tool_result(tool_call.name, message)
            else:
                return format_tool_result(tool_call.name, None, error=message)

        except Exception as e:
            logger.error(f"Switch model failed: {e}")
            return format_tool_result(tool_call.name, None, error=str(e))

    def _execute_time(self, tool_call: ToolCall) -> str:
        """The current date and time where the user is."""
        from ..user_time_zone import spoken_time, user_time_zone

        zone = user_time_zone(self.config, self.user_id) or "UTC"
        return format_tool_result(tool_call.name, f"{spoken_time(datetime.now(UTC), zone)} ({zone})")
