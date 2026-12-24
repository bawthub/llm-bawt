"""Base class for LLM orchestration.

BaseLLMBawt provides the shared logic for both CLI (LLMBawt) and service
(ServiceLLMBawt) modes, including:
- Bot initialization
- Memory client initialization
- Profile management
- Pipeline execution

Subclasses override _initialize_client() for their specific client types.
"""

import copy
import json
import logging
import re
from abc import ABC, abstractmethod
from datetime import datetime
from typing import TYPE_CHECKING, Any

from ..shared.rich_safe import SafeConsole as Console  # never raises (TASK-2434)
from ..shared.rich_safe import escape

from ..clients import LLMClient
from ..tools import get_tools_list, query_with_tools
from ..utils.paths import resolve_log_dir
from ..prompt_registry import prompts_read_once
from ..persona_markers import PERSONA_MARKER_PREFIX, is_persona_marker
from ..utils.context_selection import TOOL_RESULT_PREFIXES, is_tool_result_system
from ..utils.history import HistoryManager, Message, scope_flags
from .prompt_builder import PromptBuilder, SectionPosition
from .prompt_manifest import PROMPT_MANIFEST, STABLE, PER_TURN
from .initialization import OrchestratorInitializationMixin
from .prompt_sections import PromptSectionsMixin

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)
console = Console()


# Slash commands (e.g. /new) are app-level signals consumed by the bridges
# before any agent sees them. Match leading slash + alpha word so we can skip
# the agent user-prefix wrap, which otherwise breaks the bridge's literal
# startswith("/new") check. Conservative: only matches /<letter><word-chars>,
# so a stray URL path-shaped user message is also passed through unwrapped
# (acceptable — those are rare and the LLM handles them fine without prefix).
_SLASH_COMMAND_RE = re.compile(r"^\s*/[a-zA-Z][\w-]*\b")




def _mark_history_gaps(bot: Any, messages: list, *, stop: int | None) -> list:
    """Insert a marker before each earlier quiet stretch (TASK-3609)."""
    from .conversation_gap import gap_marker, history_gaps

    resolve = getattr(bot, "_resolve_setting", None)
    if getattr(bot, "_ha_mode", False) or stop is None or not callable(resolve):
        return messages
    try:
        hours = float(resolve("conversation_gap_hours", 0.5) or 0)
    except Exception:
        return messages
    for index, seconds in reversed(history_gaps(messages[:stop], hours * 3600)):
        messages.insert(index, Message(role="user", content=gap_marker(seconds)))
    return messages


def _following_assistant_id(history, index: int) -> str | None:
    """Db id of the assistant reply right after a tool-evidence row, if any."""
    following = history[index + 1] if index + 1 < len(history) else None
    if following is not None and following.role == "assistant":
        return getattr(following, "db_id", None)
    return None


def is_operator_turn(message) -> bool:
    """A real user turn on the outbound list, not a persona-switch marker's
    user-role copy (TASK-2733): per-turn stamps belong on the operator's message."""
    content = str(message.content or "")
    # TASK-3001: summaries and tool evidence also ride as user-role copies.
    # TASK-4061: so do dreams.
    return message.role == "user" and not getattr(message, "dream", False) and not content.startswith(
        (PERSONA_MARKER_PREFIX, "[Previous conversation", *TOOL_RESULT_PREFIXES)
    )


def has_mcp_discovery(bot) -> bool:
    """BawtHub MCP is configured, or a remote MCP server is granted (TASK-2610)."""
    if getattr(bot, "bawthub_mcp", None) is not None:
        return True
    remote = getattr(bot, "remote_mcp", None)
    return remote is not None and remote.has_servers()


def uses_tool_loop(bot, *, is_agent_backend: bool) -> bool:
    """Whether a turn runs llm-bawt's own tool loop; streamed and not alike.

    Agent backends run tools in their own bridge. Otherwise the bot must use
    tools, its model must not be tool_format=none, and at least one tool
    backend must exist, BawtHub MCP discovery included (TASK-2807).
    """
    if is_agent_backend or not bot.bot.uses_tools:
        return False
    tool_format = str(getattr(bot.tool_format, "value", bot.tool_format)).strip().lower()
    if tool_format == "none":
        return False
    return bool(has_mcp_discovery(bot) or any(
        getattr(bot, name, None) for name in (
            "memory", "search_client", "news_client", "web_fetch_client",
            "ha_native_client", "model_lifecycle",
        )
    ))


def bot_ready_tools(bot) -> tuple[str, ...]:
    """The MCP tools this chat bot has as real definitions from turn one."""
    from ..ready_tools import OWN_KEY, SHARED_KEY, combine

    resolve = getattr(bot, "_resolve_setting", None) or (lambda _key, fallback: fallback)
    return combine(resolve(SHARED_KEY, None), resolve(OWN_KEY, None),
                   getattr(getattr(bot, "bot", None), "tags", None), chat=True).tools


def warm_mcp_catalog(bot, turn_capability: str | None) -> None:
    """Discover the bot's BawtHub tools before the turn builds its tool list.

    tool_search's description lists their names (TASK-2839). The client caches
    the catalog for a few minutes, so this is usually a no-op; on failure the
    description just omits the names and tool_search reports the error.
    Connected servers' ready tools are fetched here too (TASK-4143).
    """
    if not turn_capability:
        return
    remote = getattr(bot, "remote_mcp", None)
    if remote is not None:
        remote.warm_ready(bot_ready_tools(bot), turn_capability)
    mcp = getattr(bot, "bawthub_mcp", None)
    if mcp is None:
        return
    try:
        mcp.catalog(turn_capability)
    except Exception as error:  # noqa: BLE001 - discovery reports it on use
        # TASK-3482: visible, since core memory tools vanish from the turn's
        # tool list when the catalog is cold (TASK-3194).
        logger.warning("BawtHub tool catalog not warmed: %s", error)


def mcp_tool_kwargs(bot, turn_capability: str | None) -> dict:
    """The MCP arguments every tool loop passes to its ToolExecutor."""
    remote = getattr(bot, "remote_mcp", None)
    return {
        "bawthub_mcp": getattr(bot, "bawthub_mcp", None),
        "turn_capability": turn_capability,
        "remote_mcp": remote.for_turn() if remote is not None and remote.has_servers() else None,
    }


def bot_base_prompt(config: Any, bot: Any, *, verbose: bool = False) -> str:
    """Return the effective base prompt for this bot (TASK-477).

    If the bot has an active persona override (``prompt_override_id``) that
    resolves to a persona template, its body REPLACES the bot's stored
    ``system_prompt``. If the override id is missing/unresolvable, fall back
    to ``system_prompt`` and log — a stale override must never break a turn.
    """
    override_id = getattr(bot, "prompt_override_id", None)
    if not override_id:
        return bot.system_prompt

    try:
        from ..prompt_registry import PERSONA_CATEGORY, PromptTemplateStore

        store = PromptTemplateStore(config)
        row = store.get_by_id(int(override_id))
        if row is not None and row.category == PERSONA_CATEGORY and (row.body or "").strip():
            if verbose:
                console.print(
                    f"[dim]─── Persona override: {escape(str(row.title or row.key))} "
                    f"(id={escape(str(override_id))}) ───[/dim]"
                )
            return row.body
        logger.warning(
            "Bot %s persona override id=%s unresolved (missing/non-persona/empty); "
            "falling back to base system_prompt",
            bot.slug, override_id,
        )
    except Exception as e:
        logger.warning(
            "Failed to resolve persona override id=%s for bot %s: %s; using base prompt",
            override_id, bot.slug, e,
        )
    return bot.system_prompt


class BaseLLMBawt(OrchestratorInitializationMixin, PromptSectionsMixin, ABC):
    """Base class for LLM orchestration with memory and tools.
    
    Provides common initialization and query logic. Subclasses implement
    _initialize_client() for their specific model backends.
    """
    
    @abstractmethod
    def _initialize_client(self) -> LLMClient:
        """Initialize the LLM client. Implemented by subclasses."""
        pass
    
    def _resolve_base_prompt(self) -> str:
        return bot_base_prompt(self.config, self.bot, verbose=self.verbose)

    @property
    def _prompt_bot_type(self) -> str:
        """'agent' for agent-backend bots, else 'chat' — drives manifest gating (TASK-489)."""
        return (
            "agent"
            if self.model_definition.get("type") in ("agent_backend", "claude-code")
            else "chat"
        )

    @prompts_read_once()
    def _walk_manifest(self, builder: "PromptBuilder", prompt: str, stage: str) -> None:
        """Render the declared PROMPT_MANIFEST sections for `stage` that apply to
        this bot's type. The single assembly driver (TASK-489) — both the stable
        base and the per-turn copy are built by walking the same ordered list."""
        bot_type = self._prompt_bot_type
        if stage == PER_TURN:
            # Per-turn context block parts are rebuilt every turn; none carries over.
            self._turn_gap_note = self._turn_companion_moments = self._turn_companion_modules = None
        for spec in PROMPT_MANIFEST:
            if spec.stage != stage or bot_type not in spec.applies_to:
                continue
            getattr(self, spec.method)(builder, prompt)

    def _init_system_prompt(self):
        """Build the stable (cacheable) system prompt by walking the manifest."""
        builder = PromptBuilder()

        # Walk the STABLE manifest entries — the cached base prefix (TASK-489).
        self._walk_manifest(builder, "", STABLE)

        # We store the builder, not the final string, so we can add context later
        self._prompt_builder = builder
        
        # For backward compatibility, also set config.SYSTEM_MESSAGE
        # This will be the base prompt without per-query memory context
        self.config.SYSTEM_MESSAGE = builder.build()
        
        if self.verbose:
            console.print(builder.get_verbose_summary())

    def _init_history(self):
        """Initialize history manager."""
        self.history_manager = HistoryManager(
            client=self.client,
            config=self.config,
            db_backend=self.memory.get_short_term_manager() if self.memory else None,
            bot_id=self.bot_id,
            settings_getter=self._resolve_setting,
            user_id=self.user_id,
        )
        self.load_history()
    
    def load_history(self, since_minutes: int | None = None) -> list[dict]:
        """Load conversation history.

        With budget-driven summarization, all messages are loaded by default.
        The token budget in build_context_payload() handles windowing.
        """
        self.history_manager.load_history(since_minutes=since_minutes)
        return [msg.to_dict() for msg in self.history_manager.messages]

    def _resolve_setting(self, key: str, fallback: Any = None) -> Any:
        """Resolve a runtime setting for this bot (via the unified resolver)."""
        if self.settings is None:
            return fallback
        return self.config_resolver.resolve_scalar_value(key=key, fallback=fallback)

    def _compaction_window(self, budget: int):
        """This chat turn's compaction window, or None for the fixed window (TASK-3189).

        Agent bots compact their own sessions and never get here. Without a
        maintenance model there is nothing to summarize with, so the bot keeps
        the history_tokens sliding window and the log says so once.
        """
        from ..memory.session_compaction import compaction_model_configured, compaction_window

        try:
            window = compaction_window(int(budget or 0), self._resolve_setting)
        except Exception as e:  # noqa: BLE001 - a lookup failure keeps today's window
            logger.debug("Compaction window lookup failed for %s: %s", self.bot_id, e)
            return None
        if window is None:
            return None
        if not compaction_model_configured(self.config):
            if not getattr(self, "_compaction_unavailable_logged", False):
                self._compaction_unavailable_logged = True
                logger.info(
                    "Session compaction is off for bot %s: no maintenance model is "
                    "set, so raw history keeps the fixed history_tokens window.",
                    self.bot_id,
                )
            return None
        return window

    def _get_generation_kwargs(self) -> dict[str, Any]:
        """Resolve per-bot generation parameters for LLM client calls."""
        return {
            "temperature": float(self._resolve_setting("temperature", self.config.TEMPERATURE)),
            "top_p": float(self._resolve_setting("top_p", self.config.TOP_P)),
            "max_tokens": int(self.config.get_model_max_tokens(getattr(self.client, "model_alias", None))),
            **self._chat_request_options(),
        }

    def _chat_request_options(self) -> dict[str, Any]:
        """This chat's provider options: the same prompt-cache route every turn."""
        hook = getattr(self.client, "chat_request_options", None)
        options = hook(f"{self.bot_id}\n{self.user_id}") if callable(hook) else None
        return options if isinstance(options, dict) else {}

    def query(self, prompt: str, plaintext_output: bool = False, stream: bool = True) -> str:
        """Send a query to the LLM and return the response.
        
        This is the main entry point for queries. It builds the context
        messages directly via ``_build_context_messages`` (the sole live
        assembly path) and executes them, optionally through the tool loop.

        Args:
            prompt: User's question/message
            plaintext_output: If True, skip rich formatting
            stream: If True, stream the response

        Returns:
            Assistant's response string
        """
        try:
            # Add user message to history first
            persistence = self._persistence()
            persistence.add_history_message(self.history_manager, "user", prompt)

            # Build the outbound context messages (system prompt + history)
            context_messages = self._build_context_messages(prompt)
            
            # Use tool loop if bot has tools enabled (full tools or read-only memory)
            # Disable tools if tool_format is "none" (explicitly configured no tool support)
            if self.tool_format == "none":
                use_tools = False
                if self.bot.uses_tools and self.config.VERBOSE:
                    logger.info(f"Tool calling disabled for model {self.resolved_model_alias} (tool_format=none)")
            else:
                has_tool_backend = has_mcp_discovery(self) or any(
                    c is not None
                    for c in (
                        self.ha_native_client,
                        getattr(self, "search_client", None),
                        getattr(self, "news_client", None),
                        getattr(self, "web_fetch_client", None),
                    )
                )
                use_tools = self.bot.uses_tools and has_tool_backend
            # Resolve per-bot generation parameters once for this query
            gen_kwargs = self._get_generation_kwargs()

            if use_tools:
                tool_definitions = self._get_tool_definitions()
                if not tool_definitions:
                    use_tools = False
                if use_tools:
                    # The CLI has no service turn, so no MCP turn identity:
                    # BawtHub MCP tools fail closed with a clear error here.
                    assistant_response, tool_context, tool_call_details = query_with_tools(
                        messages=context_messages,
                        client=self.client,
                        search_client=self.search_client,
                        ha_native_client=self.ha_native_client,
                        news_client=self.news_client,
                        web_fetch_client=self.web_fetch_client,
                        model_lifecycle=self.model_lifecycle,
                        config=self.config,
                        user_id=self.user_id,
                        bot_id=self.bot_id,
                        stream=stream,
                        tool_format=self.tool_format,
                        tools=tool_definitions,
                        adapter=self.adapter,
                        generation_kwargs=gen_kwargs,
                        **mcp_tool_kwargs(self, None),
                    )
                else:
                    # Pass adapter stop sequences even without tools
                    adapter_stops = self.adapter.get_stop_sequences()
                    assistant_response = self.client.query(
                        context_messages,
                        plaintext_output=plaintext_output,
                        stream=stream,
                        stop=adapter_stops or None,
                        **gen_kwargs,
                    )
                    # Apply adapter output cleaning as safety net
                    if assistant_response:
                        cleaned = self.adapter.clean_output(assistant_response)
                        if cleaned != assistant_response:
                            logger.debug(
                                f"Adapter '{self.adapter.name}' cleaned response: "
                                f"{len(assistant_response)} -> {len(cleaned)} chars"
                            )
                            assistant_response = cleaned
                    tool_call_details = []
                    tool_context = ""

                # Render the final response (tool loop returns raw text, never renders)
                if assistant_response:
                    if not plaintext_output:
                        self.client._print_assistant_message(assistant_response)
                    else:
                        print(assistant_response)

                # Save tool context to history
                if tool_context:
                    from datetime import datetime
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
                    persistence.add_history_message(
                        self.history_manager, "system", f"[Tool Results @ {ts}]\n{tool_context}",
                    )
            else:
                # Pass adapter stop sequences even without tools
                adapter_stops = self.adapter.get_stop_sequences()
                assistant_response = self.client.query(
                    context_messages,
                    plaintext_output=plaintext_output,
                    stream=stream,
                    stop=adapter_stops or None,
                    **gen_kwargs,
                )
                # Apply adapter output cleaning as safety net
                if assistant_response:
                    cleaned = self.adapter.clean_output(assistant_response)
                    if cleaned != assistant_response:
                        logger.debug(
                            f"Adapter '{self.adapter.name}' cleaned response: "
                            f"{len(assistant_response)} -> {len(cleaned)} chars"
                        )
                        assistant_response = cleaned
                tool_call_details = []

            if assistant_response:
                persistence.add_history_message(self.history_manager, "assistant", assistant_response)

            # Write debug turn log if enabled
            if self.debug:
                persistence.write_debug_turn(
                    self._write_debug_turn_log, context_messages, prompt, assistant_response, tool_call_details,
                )

            return assistant_response
        
        except KeyboardInterrupt:
            console.print("[bold red]Query interrupted.[/bold red]")
            self.history_manager.remove_last_message_if_partial("assistant")
            return ""
        except Exception as e:
            console.print(f"[bold red]Error during query:[/bold red] {escape(str(e))}")
            logger.exception(f"Error during query: {e}")
            self.history_manager.remove_last_message_if_partial("assistant")
            return ""
    
    def _assemble_system_builder(self, prompt: str = "") -> PromptBuilder:
        """Assemble the per-turn system-prompt builder (TASK-487).

        Extracted verbatim from ``_build_context_messages`` so there is exactly
        ONE assembly path: the live turn and the effective-config inspector both
        call this, guaranteeing the inspector can never report a prompt that
        differs from what is actually sent. Pure w.r.t. state that matters to the
        cached prefix — it starts from a ``.copy()`` of the stable builder and
        adds only per-turn sections, so the cached base prefix is untouched.

        Each per-turn section is tagged with ``metadata`` {source, gate} purely
        for inspection; metadata does not affect ``build()`` output.
        """
        # Start with a copy of the stable prompt builder (TASK-288: per-turn
        # sections ride the copy, never the cached base).
        builder = self._prompt_builder.copy()

        # NOTE: temporal grounding (build_temporal_context @ SectionPosition.DATETIME)
        # was removed here (TASK-288). It changed every minute and sat near the TOP
        # of the system prompt — the cacheable prefix — so it busted the prompt cache
        # for agent bots on every turn and added per-turn variance for chatbots too.
        # Relative-time grounding needs a proper redesign off the cacheable prefix
        # (a separate future task); do NOT re-add it to the system prompt.

        # Walk the PER_TURN manifest entries onto the copy (TASK-489).
        self._walk_manifest(builder, prompt, PER_TURN)
        return builder

    def describe_effective_config(self, prompt: str = "") -> dict[str, Any]:
        """Inspect the same effective prompt/config path a live turn uses."""
        from .effective_config import describe_effective_config

        return describe_effective_config(self, prompt)

    @prompts_read_once()
    def _build_context_messages(
        self, prompt: str, context_suffix: str | None = None,
        context_prefix: str | None = None,
        *, first_week: str | None = None,
    ) -> list[Message]:
        """Build messages list with system prompt, memory context, and history.

        ``context_suffix`` (TASK-391) is per-turn text appended to the OUTBOUND
        user message only — it is model-visible but never persisted (the caller
        already stored the clean ``prompt``). Used for the agent attachment
        manifest; see ``prepare_messages_for_query``.

        ``context_prefix`` (TASK-2502) is the per-turn fleet-delivery lineage
        marker. Like the suffix it rides the outbound user message only, placed
        directly before the user text, so display and history stay clean.
        """
        outbound_prompt = f"{context_prefix}\n\n{prompt}" if context_prefix else prompt
        messages = []

        # Assemble the per-turn system-prompt builder. Extracted into one method
        # (TASK-487) so the effective-config inspector drives the SAME code path
        # and can never drift from what a live turn actually sends.
        builder = self._assemble_system_builder(prompt)
        if first_week:
            # Follow the existing instructions while leaving managed Working Memory
            # at the tail so prompt staleness can exclude its exact rendered bytes.
            builder.add_section("first_week", first_week, position=SectionPosition.GLOBAL_INSTRUCTIONS)

        # Response-style instruction derived from keywords in the user's message.
        # Lets the user shape any bot's answer inline without extra config.
        #
        # TASK-288: this is per-turn, user-message-driven variance. It must NOT be
        # baked into the system prompt — doing so (a) is backwards coupling (the
        # user's text mutating the system block) and (b) busts the cacheable
        # system-prompt prefix on agent bots whenever a keyword fires. Compute it
        # here, then stamp it onto the OUTBOUND COPY of the user message below
        # (mirroring the agent_user_prefix pattern) so it shapes the answer
        # without ever landing in stored history/memory or the cached prefix.
        # Matched on word boundaries so it doesn't trip on substrings inside
        # unrelated words.
        # TASK-490: bodies come from the registry (chat.response_style.*),
        # bot-overridable. Keyword detection stays here; only the text moved.
        response_style: str | None = None
        if prompt:
            _p = prompt.lower()
            _style_key: str | None = None
            if re.search(r"\btldr\b", _p):
                _style_key = "chat.response_style.tldr"
            elif re.search(r"\beli5\b", _p):
                _style_key = "chat.response_style.eli5"
            elif re.search(r"\bdeep[ -]?dive\b", _p):
                _style_key = "chat.response_style.deep_dive"
            if _style_key:
                resolved = self.config_resolver.resolve_body(_style_key)
                response_style = resolved.body if resolved else None
        # TASK-2984: phone assistant turns carry their own per-turn directive
        # (voice rules plus when to end with a question), on the same outbound
        # stamp as response_style, so chatbots and agents both get it.
        if getattr(self, "_assistant_mode", False):
            resolved_assist = self.config_resolver.resolve_body("chat.assistant_mode_prefix")
            body_assist = (resolved_assist.body if resolved_assist else "").strip()
            if body_assist:
                response_style = f"{body_assist}\n\n{response_style}" if response_style else body_assist

        # Build final system message
        system_content = builder.build()
        if system_content:
            messages.append(Message(role="system", content=system_content))
        
        if self.debug:
            logger.debug(f"System message: {len(system_content)} chars")
            logger.debug(f"Sections: {[s.name for s in builder.enabled_sections]}")
        
        # Agent harnesses manage their own conversation history —
        # only include the current user message, skip old history. Local models
        # have no harness, so they get the conversation too.
        #
        # Per-turn user-message prefixes: some content is per-turn or mode-
        # dependent (e.g. the voice tts_output_instructions when a session began
        # in text mode) and we deliberately keep it OFF the system prompt so the
        # cacheable system-prompt prefix stays byte-stable across turns
        # (TASK-288). Such content is stamped on the user message instead — the
        # single implementation point for every agent backend.
        #
        # NOTE: the Claude Code CLI DOES freeze the system prompt per session
        # (recorded at session start and after a manual /compact; a changed
        # prompt on resume is ignored). llm-bawt pins the prompt per session and
        # sends the pinned bytes (TASK-1318, service/system_prompt_pin.py), so a
        # system-prompt edit lands at the next session boundary. Per-turn content
        # must therefore ride the user message: it would never reach a resumed
        # session through the system prompt.
        #
        # Slash commands (e.g. /new) are passed through untouched because the
        # bridges consume them via a literal startswith("/new") check before
        # the agent ever sees them.
        if self.model_definition.get("type") in ("agent_backend", "claude-code"):
            user_content = outbound_prompt
            # Per-turn prefixes that ride on the user message (kept off the cached
            # system prefix). Anything mode-dependent or session-configurable is
            # stamped per-turn here.
            #
            #   - chat.agent_user_prefix  fires whenever _inject_user_prefix is
            #     True (controlled by the chat composer's "Agent prefix" toggle
            #     via the inject_user_prefix request flag). Mode-agnostic.
            #   - chat.agent_voice_prefix fires whenever _tts_mode is True,
            #     regardless of the user-prefix toggle. Voice-only.
            #
            # If both fire, they stack with the user_prefix first (broader
            # "session-wide" guidance), then voice_prefix (the narrow voice
            # constraint), then a `---` separator, then the actual user text.
            # Slash commands (e.g. /new) are passed through untouched because
            # the bridges parse them with a literal startswith() before the
            # agent ever sees them.
            if not _SLASH_COMMAND_RE.match(prompt or ""):
                from ..prompt_registry import get_prompt_resolver
                resolver = get_prompt_resolver(self.config)
                prefix_parts: list[str] = []
                applied_keys: list[tuple[str, int, str]] = []

                if self._inject_user_prefix:
                    resolved_user = resolver.resolve("chat.agent_user_prefix")
                    body_user = (resolved_user.body if resolved_user else "").strip()
                    if body_user:
                        prefix_parts.append(body_user)
                        applied_keys.append(("chat.agent_user_prefix", len(body_user), resolved_user.source))

                if self._tts_mode and not getattr(self, "_assistant_mode", False):
                    resolved_voice = resolver.resolve("chat.agent_voice_prefix")
                    body_voice = (resolved_voice.body if resolved_voice else "").strip()
                    if body_voice:
                        prefix_parts.append(body_voice)
                        applied_keys.append(("chat.agent_voice_prefix", len(body_voice), resolved_voice.source))

                # TASK-288: inline response-style (tldr/eli5/deep dive) rides on
                # the user message, not the system prompt, so it never busts the
                # cached system-prompt prefix. Last so it's the narrowest framing.
                if response_style:
                    prefix_parts.append(response_style)
                    applied_keys.append(("response_style", len(response_style), "inline-keyword"))

                if prefix_parts:
                    combined = "\n\n".join(prefix_parts)
                    user_content = f"{combined}\n\n---\n\n{outbound_prompt}"
                    if self.debug:
                        applied_repr = ", ".join(
                            f"{key}(len={n}, src={src})" for key, n, src in applied_keys
                        )
                        logger.debug(f"Agent user-message prefixes applied: {applied_repr}")
            # TASK-391: per-turn attachment manifest — appended to the outbound
            # user message only (model-visible, never persisted). Kept AFTER the
            # user text so the manifest reads as trailing context.
            if context_suffix:
                user_content = f"{user_content}\n\n{context_suffix}"
            if not getattr(self.client, "harness_keeps_history", True):
                # A local model remembers nothing between turns: send the
                # conversation, minus this turn's own row, appended below.
                history = self._history_messages()
                current = next(
                    (i for i in range(len(history) - 1, -1, -1) if is_operator_turn(history[i])),
                    len(history),
                )
                messages.extend(history[:current])
            messages.append(Message(role="user", content=user_content))
            return messages

        messages.extend(self._history_messages())

        # TASK-2502: lineage marker on the OUTBOUND copy only (same copy rule
        # as the response-style directive below).
        if context_prefix:
            for i in range(len(messages) - 1, -1, -1):
                if is_operator_turn(messages[i]):
                    messages[i] = Message(
                        role="user",
                        content=f"{context_prefix}\n\n{messages[i].content or ''}",
                    )
                    break

        # TASK-288: stamp the inline response-style directive onto the OUTBOUND
        # COPY of the latest user message. We replace the list entry with a new
        # Message rather than mutating it in place — the entries are references to
        # the persisted history objects, so mutating would leak the directive into
        # stored history/memory.
        if response_style:
            for i in range(len(messages) - 1, -1, -1):
                if is_operator_turn(messages[i]):
                    original = messages[i].content or ""
                    messages[i] = Message(
                        role="user",
                        content=f"{response_style}\n\n---\n\n{original}",
                    )
                    break

        # TASK-3837: per-turn trailing context (the attached-files note), on the
        # outbound copy only, as the agent branch above does.
        if context_suffix:
            for i in range(len(messages) - 1, -1, -1):
                if is_operator_turn(messages[i]):
                    messages[i] = copy.copy(messages[i])
                    messages[i].content = f"{messages[i].content or ''}\n\n{context_suffix}".lstrip()
                    break

        # TASK-2722: the fresh-conversation note sits next to the turn it is
        # about, on the same outbound copy; in the system prompt a long history
        # buried it and the model carried on the old thread. TASK-2725's
        # turn-triggered companion context shares the same block.
        # TASK-3609: the note is its own message right before the user message
        # it is about, never folded into that message's text.
        trigger = next(
            (i for i in range(len(messages) - 1, -1, -1) if is_operator_turn(messages[i])),
            None,
        )
        gap_note = self._turn_context_block()
        if gap_note and trigger is not None:
            messages.insert(trigger, Message(
                role="user",
                content=f"[Context for this turn, not from the user]\n{gap_note}",
            ))
            self._mark_companion_offers()
        # TASK-3609: earlier quiet stretches keep a marker at their place, so
        # on later turns an old exchange and the new one don't read as
        # back to back. The current turn's gap is the note above.
        return _mark_history_gaps(self, messages, stop=trigger)

    def _history_messages(self) -> list[Message]:
        """The conversation so far as outbound messages, ending with this turn's."""
        # Always include history — two-layer architecture handles context overflow.
        # TASK-615: the legacy max_context_tokens total-budget override is GONE
        # (that key was renamed to history_tokens with a different meaning: the
        # Tier-3 raw-bucket cap, applied inside the assembler ladder). The total
        # prompt budget has exactly one source: Tier-2 resolve_context_budget.
        max_context_tokens = 0
        if self.client:
            _, _, max_context_tokens = self.config.resolve_context_budget(
                getattr(self.client, "model_alias", None)
            )

        if self._ha_mode:
            # HA-mode: drop summaries, keep only last 6 user/assistant/tool-result msgs.
            # Device commands are stateless — long history causes hallucinated tool calls.
            history = self.history_manager.build_context_payload(
                max_tokens=max_context_tokens
            ).inline_history
            ha_msgs = []
            for i, msg in enumerate(history):
                if msg.dream:
                    continue
                if msg.role in ("user", "assistant"):
                    ha_msgs.append(msg)
                elif is_tool_result_system(msg):
                    # TASK-3480: a user-role note at its place, never hoisted
                    # into the system prompt.
                    ha_msgs.append(Message(
                        role="user", content=msg.content, timestamp=msg.timestamp,
                        replay_assistant_id=_following_assistant_id(history, i),
                    ))
                # Skip 'summary' role entirely
            return ha_msgs[-6:]

        # TASK-493/518: chat history assembly goes through the ONE shared
        # handler (build_context_payload) — the same function the agent seed
        # path uses. history_scope decodes into two INDEPENDENT flags
        # (include_history, include_summaries); continuity is the coarse master
        # (a mirror of scope != "none"), ANDed in so a legacy row that turned
        # continuity off still carries nothing. The legacy per-request
        # include_summaries flag is a compat shim: it can only force summaries
        # OFF for this turn, never on.
        continuity = bool(
            self.config_resolver.resolve_config_setting(
                "session_memory_continuity"
            ).value
        )
        scope = str(
            self.config_resolver.resolve_config_setting("history_scope").value
            or "inline+summaries"
        )
        include_history, include_summaries = scope_flags(scope)
        include_history = include_history and continuity
        include_summaries = include_summaries and continuity and self._include_summaries
        payload = self.history_manager.build_context_payload(
            include_history=include_history,
            include_summaries=include_summaries,
            delivery="inline",
            max_tokens=max_context_tokens,
            compaction=self._compaction_window(max_context_tokens),
        )
        # TASK-2733: every client hoists role=system rows into the system
        # prompt, which would bury a persona switch again. Send the marker
        # as a user turn at its place in the history (outbound copy only).
        # TASK-3001: summaries and tool evidence go the same way. Clients
        # merge every system row into the one system prompt, so these
        # changing rows made it differ every turn and the prompt cache
        # missed everything after the bot's own prompt.
        # TASK-4061: a dream too. As the bot's own message, right after its
        # goodnight, it taught the bot to end a goodnight with a "[Dream]".
        history = payload.inline_history
        return [
            Message(
                role="user", content=msg.content, timestamp=msg.timestamp,
                log_as_summary=msg.role == "summary",
                summary_start=getattr(msg, "summary_start", None),
                # TASK-3480: a native tool loop swaps this note for the
                # recorded calls of the reply that follows it.
                replay_assistant_id=_following_assistant_id(history, i)
                if is_tool_result_system(msg) else None,
                dream=msg.dream,
            )
            if msg.dream or is_persona_marker(msg) or msg.role == "summary" or is_tool_result_system(msg)
            else msg
            for i, msg in enumerate(history)
        ]

    def _offers_tool(self, name: str) -> bool:
        """Whether this turn's own tool loop gives the bot tool ``name``.

        Prompt text about a tool goes in only when it does (TASK-3762).
        """
        return uses_tool_loop(self, is_agent_backend=self._prompt_bot_type == "agent") and any(
            tool.name == name for tool in self._get_tool_definitions())

    def _has_portrait(self) -> bool:
        """Whether this bot has a portrait to make selfies from (TASK-4121)."""
        if not self._db_available:
            return False
        try:
            from ..media.bot_portraits import portrait_store

            return portrait_store(self.config).exists(self.bot_id)
        except Exception as e:  # noqa: BLE001 - never fail a turn over this
            logger.warning("Portrait check failed for bot %s: %s", self.bot_id, e)
            return False

    def _get_tool_definitions(self) -> list:
        """Local tool definitions plus ``tool_search`` for MCP discovery.

        Memory, history and profiles come only from BawtHub MCP, loaded on
        demand through tool_search, on every tool loop.
        """
        include_search = self.search_client is not None
        include_news = self.news_client is not None
        include_web_fetch = self.web_fetch_client is not None
        include_models = self.model_lifecycle is not None

        # Convert HA native tools if available
        ha_native_tools = None
        if self.ha_native_client and self.ha_native_client.initialized:
            from ..tools.definitions import ha_tools_to_tool_definitions
            ha_native_tools = ha_tools_to_tool_definitions(self.ha_native_client.tools)

        tools = get_tools_list(
            include_search_tools=include_search,
            include_news_tools=include_news,
            include_web_fetch_tools=include_web_fetch,
            include_model_tools=include_models,
            ha_native_tools=ha_native_tools,
        )
        if has_mcp_discovery(self):
            from ..tools.definitions import (
                mcp_tools_to_tool_definitions, tool_search_tool,
            )

            # Name the BawtHub tools a search can load (TASK-2839); a local
            # tool keeps its own name, as in ToolExecutor._mcp_catalog.
            # The bot's ready tools are full definitions from turn one
            # (TASK-3194), sorted so the array stays cache-stable.
            ready = bot_ready_tools(self)
            local = {tool.name for tool in tools}
            mcp = getattr(self, "bawthub_mcp", None)
            catalog = [t for t in mcp.cached_catalog() if t.name not in local] if mcp is not None else []
            if any(t.name == "generate_image" for t in catalog) and self._has_portrait():
                ready = (*ready, "generate_image")  # its selfies (TASK-4121)
            core = sorted((t for t in catalog if t.name in ready), key=lambda t: t.name)
            remote = getattr(self, "remote_mcp", None)
            if remote is not None:
                core += remote.ready(ready)
            tools.extend(mcp_tools_to_tool_definitions(core))
            searchable = sorted(t.name for t in catalog if t.name not in ready)
            tools.append(tool_search_tool(searchable))
        else:
            searchable = []
        # TASK-3194: the turn log records names only, never schemas.
        self.advertised_tools = {"tools": [t.name for t in tools], "tool_search_lists": searchable}
        return tools

    def _persistence(self):
        """The current turn's session persistence sink (TASK-3002)."""
        from ..sessions.persistence import persistence_for_session

        return persistence_for_session((getattr(self, "_session_id_override", None) or "").strip() or None)

    def _write_debug_turn_log(
        self,
        context_messages: list[Message],
        user_prompt: str,
        assistant_response: str,
        tool_calls: list[dict] | None = None,
    ):
        """Write the current turn's request/response data to a debug log file.

        Only called when --debug is enabled. Overwrites the file on each turn
        to show the most recent request/response for review.

        Args:
            context_messages: Full list of messages sent to the LLM
            user_prompt: The user's input for this turn
            assistant_response: The assistant's response
            tool_calls: Per-call tool details from the tool loop
        """
        try:
            logs_dir = resolve_log_dir()
            logs_dir.mkdir(parents=True, exist_ok=True)

            log_file = logs_dir / "debug_turn.txt"

            # Build the log content
            lines = []
            lines.append("=" * 80)
            lines.append(f"DEBUG TURN LOG - {datetime.now().isoformat()}")
            lines.append(f"Model: {self.resolved_model_alias}")
            lines.append(f"Bot: {self.bot_id} ({self.bot.name})")
            lines.append(f"User: {self.user_id}")
            lines.append("=" * 80)
            lines.append("")

            # Request data - all context messages
            lines.append("─" * 40)
            lines.append("REQUEST MESSAGES")
            lines.append("─" * 40)
            for i, msg in enumerate(context_messages):
                lines.append(f"\n[{i}] Role: {msg.role}")
                lines.append(f"    Timestamp: {msg.timestamp}")
                lines.append(f"    Content ({len(msg.content)} chars):")
                lines.append("    " + "─" * 36)
                # Indent content for readability
                for content_line in msg.content.split("\n"):
                    lines.append(f"    {content_line}")
                lines.append("")

            # Tool calls section (between request and response)
            if tool_calls:
                total_calls = len(tool_calls)
                iterations = max((tc.get("iteration", 1) for tc in tool_calls), default=1)
                lines.append("─" * 40)
                lines.append(f"TOOL CALLS ({total_calls} call{'s' if total_calls != 1 else ''} across {iterations} iteration{'s' if iterations != 1 else ''})")
                lines.append("─" * 40)
                for idx, tc in enumerate(tool_calls, 1):
                    lines.append("")
                    lines.append(f"[{idx}] Tool: {tc.get('tool', 'unknown')}")
                    params = tc.get('parameters', {})
                    if isinstance(params, dict):
                        for pk, pv in params.items():
                            lines.append(f"    {pk}: {pv}")
                    else:
                        lines.append(f"    Parameters: {params}")
                    result = tc.get('result', '')
                    lines.append(f"    Result ({len(result)} chars):")
                    lines.append("    " + "─" * 36)
                    for result_line in str(result)[:2000].split("\n"):
                        lines.append(f"    {result_line}")
                lines.append("")

            # Response data
            lines.append("─" * 40)
            lines.append("RESPONSE")
            lines.append("─" * 40)
            lines.append(f"Length: {len(assistant_response)} chars")
            lines.append("")
            lines.append(assistant_response)
            lines.append("")

            # Also dump as JSON for machine parsing
            lines.append("─" * 40)
            lines.append("JSON FORMAT (for parsing)")
            lines.append("─" * 40)
            json_data = {
                "timestamp": datetime.now().isoformat(),
                "model": self.resolved_model_alias,
                "bot_id": self.bot_id,
                "user_id": self.user_id,
                "request": [msg.to_dict() for msg in context_messages],
                "tool_calls": tool_calls or [],
                "response": assistant_response,
            }
            lines.append(json.dumps(json_data, indent=2, ensure_ascii=False))

            # Write to file (overwrite)
            log_file.write_text("\n".join(lines), encoding="utf-8")
            logger.debug(f"Debug turn log written to: {log_file}")

        except Exception as e:
            logger.warning(f"Failed to write debug turn log: {e}")
