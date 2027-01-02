"""How a turn's request is applied to its bot, and how a chat bot's reply is asked for.

Shared by the turn itself (``turn_stream_worker``) and by a head start on it
(``calls.head_start``), so both send the model the very same thing.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...core.base import mcp_tool_kwargs, uses_tool_loop
from ..logging import get_service_logger

if TYPE_CHECKING:
    from ..schemas import ChatCompletionRequest
    from ..turn_stream_context import TurnStreamContext

log = get_service_logger(__name__)


def apply_request(llm_bawt: Any, request: ChatCompletionRequest) -> None:
    """Set this turn's own settings on its copy of the bot."""
    # Client-supplied system context (e.g. HA device list)
    llm_bawt._client_system_context = request.client_system_context
    llm_bawt._ha_mode = request.ha_mode
    # Bot's include_summaries=false overrides request default
    if hasattr(llm_bawt.bot, 'include_summaries') and not llm_bawt.bot.include_summaries:
        llm_bawt._include_summaries = False
    else:
        llm_bawt._include_summaries = request.include_summaries
    # Agent backends use a per-turn user-message prefix for voice mode
    # (chat.agent_voice_prefix), so tts_mode must reflect the UI toggle only:
    # bot.tts_mode is a profile default for chatbots whose system prompt carries
    # the TTS instructions. Mixing both double-doses the constraint and cripples
    # agent tool chaining.
    if llm_bawt.client.model_definition.get("type") in ("agent_backend", "claude-code"):
        llm_bawt._tts_mode = request.tts_mode
    else:
        llm_bawt._tts_mode = request.tts_mode or llm_bawt.bot.tts_mode
    llm_bawt._narrated = request.narrated or request.own_narrator
    llm_bawt._in_call = request.voice_input
    llm_bawt._inject_user_prefix = bool(request.inject_user_prefix)
    llm_bawt._assistant_mode = bool(getattr(request, "assistant_mode", False))
    # TASK-251: explicit thread selection.
    session_id = getattr(request, "session_id", None)
    llm_bawt._session_id_override = (
        session_id.strip() if isinstance(session_id, str) and session_id.strip() else None
    )
    llm_bawt._avatar_visible = bool(request.avatar_visible) if request.avatar_visible is not None else False


def ask_model(call, *args, **kwargs):
    """One request to the model. A head start puts its own in place of this."""
    return call(*args, **kwargs)


def chat_reply_stream(ctx: TurnStreamContext, messages: list, *, ask=ask_model):
    """A chat bot's reply to ``messages``, its tool rounds included.

    Every request to the model goes through ``ask(client_method, messages, ...)``.
    """
    llm_bawt, progress, cancel_event = ctx.llm_bawt, ctx.progress, ctx.cancel_event
    gen_kwargs = llm_bawt._get_generation_kwargs()
    adapter = getattr(llm_bawt, 'adapter', None)
    # Same eligibility as non-streaming, so a bot whose only tool
    # backend is BawtHub MCP still gets its tools (TASK-2807).
    if not uses_tool_loop(llm_bawt, is_agent_backend=False):
        # A tool-less chat reply that is reasoning only (no text) gets the tool
        # path's one silent retry and is recorded as an empty reply with its
        # reason, not a bare "timeout" (TASK-3471).
        from ..native_tool_stream import retry_empty_reply

        # Adapter stop sequences apply even without tools
        stops = adapter.get_stop_sequences() if adapter else []
        return retry_empty_reply(
            lambda: ask(llm_bawt.client.stream_raw, messages, stop=stops or None, **gen_kwargs),
            may_retry=lambda: not cancel_event.is_set(),
            on_empty=progress.note_empty_reply,
            turn_id=ctx.turn_log_id,
        )
    if (
        llm_bawt.client.supports_native_tools()
        and llm_bawt.tool_format in ("native", "NATIVE_OPENAI")
        and hasattr(llm_bawt.client, "stream_with_tools")
    ):
        # Native streaming with tools - streams content AND handles tool calls
        from ..native_tool_stream import NativeToolStream

        return NativeToolStream(ctx, ask=ask).stream(messages, gen_kwargs)

    # Fall back to text-based streaming for non-native models (GGUF, etc.)
    from ...tools import stream_with_tools
    from ...tools.tool_round import tool_round_limit

    log.debug(f"Using stream_with_tools for tool format: {llm_bawt.tool_format}")
    if not adapter:
        log.warning("No adapter found on llm_bawt instance")

    def stream_fn(msgs, stop_sequences=None):
        return ask(llm_bawt.client.stream_raw, msgs, stop=stop_sequences, **gen_kwargs)

    return stream_with_tools(
        messages=messages,
        stream_fn=stream_fn,
        ha_native_client=llm_bawt.ha_native_client,
        model_lifecycle=llm_bawt.model_lifecycle,
        config=llm_bawt.config,
        user_id=llm_bawt.user_id,
        bot_id=llm_bawt.bot_id,
        max_iterations=tool_round_limit(llm_bawt.config, llm_bawt._ha_mode),
        tool_format=llm_bawt.tool_format,
        adapter=adapter,
        tool_call_details=progress.tool_calls,
        emit_tool_events=True,
        model_definition=getattr(llm_bawt.client, "model_definition", None),
        trigger_message_id=ctx.trigger_message_id,
        turn_id=ctx.turn_log_id,
        cancel_event=cancel_event,
        on_empty=progress.note_empty_reply,
        **mcp_tool_kwargs(llm_bawt, ctx.mcp_turn_capability),
    )
