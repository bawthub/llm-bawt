"""Native chat-tool streaming, separate from agent transport and SSE coordination.

Owns tool schema/executor setup and the text/tool/result continuation loop. The
worker retains queue consumption, bridge dispatch, cancellation and finalization.
"""
from __future__ import annotations

import time
import uuid

from .logging import get_service_logger
from .turn_stream_context import TurnStreamContext
from ..prompts.text import prompt_text

log = get_service_logger(__name__)

# Home Assistant voice turns keep an elapsed-time budget so a spoken device
# command stays snappy; other turns are bounded by the round limit alone. The
# budget stops new tool work; it cannot safely undo an already-running tool.
HA_TOOL_LOOP_BUDGET_SECONDS = 20.0

#: Label on loop guidance sent as a user-role note (TASK-3480); matches the
#: Anthropic client's label for a mid-conversation system note.
_LOOP_NOTE_PREFIX = "[System note]\n"


def _replay_past_tool_calls(messages, llm_bawt):
    """Past turns' tool evidence as structured calls where recorded (TASK-3480)."""
    from ..tools.result_images import past_picture
    from ..utils.db import get_shared_engine
    from .tool_history_replay import load_recorded_calls, replay_tool_history

    def loader(ids):
        engine = get_shared_engine(llm_bawt.config)
        if engine is None:
            return {}
        return load_recorded_calls(engine, llm_bawt.bot_id, ids)

    return replay_tool_history(messages, loader, lambda call: past_picture(
        call, getattr(llm_bawt.client, "model_definition", None), llm_bawt.bot_id, llm_bawt.user_id))


def retry_empty_reply(open_stream, *, may_retry, on_empty, turn_id=None):
    """Yield one model call's items, re-asking once if it produced nothing.

    A call that ends with no visible text and no tool call (some reasoning
    models occasionally stop after their reasoning) is repeated once while
    ``may_retry()`` allows it. Whitespace-only text is held back until real
    output arrives so the retry stays invisible. A call cut off at the reply
    limit is not repeated: the same limit would cut it off again. ``on_empty``
    runs when the final attempt is still empty.
    """
    from ..clients.usage_hook import last_finish_reason, ran_out_of_room

    for attempt in (1, 2):
        last_finish_reason.set(None)
        held: list = []
        produced = False
        for item in open_stream():
            if not produced:
                if isinstance(item, str):
                    produced = bool(item.strip())
                else:
                    produced = bool(isinstance(item, dict) and item.get("tool_calls"))
                if not produced:
                    held.append(item)  # whitespace or an empty tool_calls marker
                    continue
                yield from held
                held = []
            yield item
        if produced:
            return
        retrying = attempt == 1 and not ran_out_of_room() and may_retry()
        log.warning("Empty model reply for turn %s (finish_reason=%s); %s",
                    turn_id, last_finish_reason.get(), "retrying once" if retrying else "giving up")
        if retrying:
            continue
        on_empty()  # held whitespace is dropped: it would read as a blank reply
        return


# Normalized usage keys -> the llm_response record's counter names.
_RESPONSE_USAGE_KEYS = {
    "input_tokens": "input_tokens",
    "cache_read_tokens": "cache_read_input_tokens",
    "cache_write_tokens": "cache_creation_input_tokens",
    "output_tokens": "output_tokens",
}


def round_response_item(client, *, response_id, round_index, requests_before,
                        wait_ms, trigger_message_id):
    """The ``llm_response`` item for one tool-loop model call (TASK-3477).

    Agent bridges get a provider response id per LLM call; the native loop
    names each round itself so its tool calls split into per-call groups
    and the divider shows that call's model and usage. Usage is attached
    only when this round's request was measured.
    """
    from ..clients.direct_usage import current_direct_turn_usage

    item = {
        "event": "llm_response",
        "response_id": response_id,
        "first_seen_seq": round_index,
        "model": getattr(client, "model", None) or None,
        "trigger_message_id": trigger_message_id,
    }
    if isinstance(wait_ms, int) and wait_ms >= 0:
        item["wait_ms"] = wait_ms
    turn_usage = current_direct_turn_usage(client)
    if turn_usage is not None and turn_usage.requests > requests_before and turn_usage.last:
        item["usage"] = {
            target: turn_usage.last[source]
            for source, target in _RESPONSE_USAGE_KEYS.items()
            if isinstance(turn_usage.last.get(source), int)
        }
        item["usage_state"] = "final"
    return item


def _usage_requests(client) -> int:
    from ..clients.direct_usage import current_direct_turn_usage

    turn_usage = current_direct_turn_usage(client)
    return turn_usage.requests if turn_usage is not None else 0


class NativeToolStream:
    """Per-turn native-tool iteration using the worker's shared context."""

    def __init__(self, ctx: TurnStreamContext, ask=lambda call, *args, **kwargs: call(*args, **kwargs)):
        self.ctx = ctx
        # Makes each request to the model (see reply_stream.chat_reply_stream).
        self.ask = ask

    def stream(self, messages, gen_kwargs):
        # Preserve eager tool setup and lazy provider execution from the worker.
        ctx = self.ctx
        llm_bawt = ctx.llm_bawt
        cancel_event = ctx.cancel_event
        turn_log_id, trigger_message_id = ctx.turn_log_id, ctx.trigger_message_id
        from ..core.base import mcp_tool_kwargs
        from ..tools.executor import ToolExecutor
        from ..tools.formats import get_format_handler
        from ..models.message import Message as Msg

        log.debug("Using native streaming with tools")

        tool_definitions = (
            llm_bawt._get_tool_definitions() if llm_bawt.bot.uses_tools else []
        )
        handler = get_format_handler(llm_bawt.tool_format)
        tools_schema = handler.get_tools_schema(tool_definitions)

        # TASK-215: the virtual trigger_animation tool has been
        # removed. The classifier picks the animation post-hoc.

        # Log tool names for debugging
        tool_names = [t.get("function", {}).get("name", "?") for t in tools_schema]
        ha_tools = [n for n in tool_names if n.startswith("Hass") or n in ("GetLiveContext",)]
        log.info(f"📋 {len(tools_schema)} tools in schema ({len(ha_tools)} HA: {', '.join(ha_tools[:5])}{'...' if len(ha_tools) > 5 else ''})")

        executor = ToolExecutor(
            ha_native_client=llm_bawt.ha_native_client,
            model_lifecycle=llm_bawt.model_lifecycle,
            config=llm_bawt.config,
            user_id=llm_bawt.user_id,
            bot_id=llm_bawt.bot_id,
            trigger_message_id=trigger_message_id,
            turn_id=turn_log_id,
            cancel_event=cancel_event,
            **mcp_tool_kwargs(llm_bawt, ctx.mcp_turn_capability),
        )

        def native_stream_with_tool_loop():
            """Stream with native tool support, handling tool calls inline."""
            from ..clients.usage_hook import ran_out_of_room
            from ..tools.parser import strip_tool_result_tags, tool_result_is_error
            from ..tools.tool_round import (
                TOOL_LIMIT_REPLY, native_call, restore_loaded_tools, run_round, tool_round_limit,
            )

            from ..tools.result_images import images_message, past_result, stream_showing_images

            current_msgs = _replay_past_tool_calls(list(messages), llm_bawt)
            restore_loaded_tools(executor, current_msgs)
            max_iterations = tool_round_limit(llm_bawt.config, llm_bawt._ha_mode)
            deadline = (
                time.monotonic() + HA_TOOL_LOOP_BUDGET_SECONDS
                if llm_bawt._ha_mode else float("inf")
            )
            limit_reason = None

            for iteration in range(max_iterations + 1):
                if cancel_event.is_set():
                    return
                if iteration >= max_iterations:
                    limit_reason = "tool-round limit"
                elif time.monotonic() >= deadline:
                    limit_reason = "tool time budget"
                final_pass = limit_reason is not None
                if final_pass:
                    log.warning(f"Tool loop: {limit_reason} reached; final text synthesis")
                    # TASK-3480: a user-role note after the results, never a
                    # system row that clients hoist into the system prompt.
                    current_msgs.append(Msg(
                        role="user",
                        content=_LOOP_NOTE_PREFIX + prompt_text(
                            "tools.limit_reached", variables={"limit": limit_reason}),
                    ))
                # Keep the schema even for final synthesis: xAI can ignore
                # function_call_output when its schema disappears. Keeping it
                # does not require forcing text after every successful round.
                current_tools = tools_schema
                if executor.mcp_loaded:
                    # Schemas a tool_search loaded join every later round.
                    current_tools = tools_schema + handler.get_tools_schema(
                        executor.mcp_tool_definitions(tool_definitions))
                current_tool_choice = "none" if final_pass else "auto"

                # TASK-216: stream text tokens immediately instead
                # of buffering until we know whether a tool will
                # fire. The original buffer was a workaround for
                # models that emit preamble before tool calls
                # ("I don't have live access, let me check…").
                # Modern Claude / GPT-5 / Grok rarely do that, but
                # the buffering imposed 700-2700ms TTFT on every
                # tool-capable bot — which is what made voice mode
                # feel laggy (see scripts/probe_voice_latency.py).
                #
                # Trade-off: in the rare case a model does emit
                # preamble before a tool call, those tokens will
                # leak to the client. For voice that's harmless
                # (TTS speaks naturally); for chat the preamble
                # text shows up alongside the tool result, which
                # is acceptable.

                emitted_text = False
                # TASK-3477: one id per model call, stamped on its tool events.
                response_id = f"resp_{uuid.uuid4().hex[:16]}"
                requests_before = _usage_requests(llm_bawt.client)
                round_started = time.monotonic()
                first_item_at = None
                for item in retry_empty_reply(
                    lambda: stream_showing_images(
                        lambda: self.ask(
                            llm_bawt.client.stream_with_tools,
                            current_msgs,
                            tools_schema=current_tools,
                            tool_choice=current_tool_choice,
                            **gen_kwargs,
                        ),
                        current_msgs,
                    ),
                    # Asks this one call again: it already carries the results
                    # of earlier rounds, so no tool runs twice (TASK-4311).
                    may_retry=lambda: not cancel_event.is_set(),
                    # An ordinary blank final pass answers with TOOL_LIMIT_REPLY;
                    # one cut off at its reply limit fails like any other call.
                    on_empty=lambda: (
                        None if final_pass and not ran_out_of_room()
                        else ctx.progress.note_empty_reply()),
                    turn_id=turn_log_id,
                ):
                    if cancel_event.is_set():
                        return
                    if first_item_at is None:
                        first_item_at = time.monotonic()
                    if isinstance(item, str):
                        # Stream immediately — no buffering.
                        emitted_text = emitted_text or bool(item.strip())
                        yield item
                    elif isinstance(item, dict) and item.get("event") == "reasoning":
                        # Model thinking (TASK-3175): the interceptor publishes
                        # it as reasoning, never as answer text.
                        yield item
                    elif isinstance(item, dict) and "tool_calls" in item:
                        tool_calls = item["tool_calls"]

                        if not tool_calls:
                            # Empty tool_calls list — treat as pure text response.
                            # Text was already streamed above; nothing more to flush.
                            if final_pass and not emitted_text:
                                yield TOOL_LIMIT_REPLY
                            return
                        if final_pass:
                            # A provider ignoring tool_choice must never run an
                            # extra tool after either limit.
                            if not emitted_text:
                                yield TOOL_LIMIT_REPLY
                            return

                        # TASK-215: trigger_animation interception removed.
                        # All tool calls in this stream are real.
                        real_tool_calls = tool_calls
                        yield round_response_item(
                            llm_bawt.client, response_id=response_id,
                            round_index=iteration, requests_before=requests_before,
                            wait_ms=int((first_item_at - round_started) * 1000),
                            trigger_message_id=trigger_message_id,
                        )

                        # Every call gets one id, used for its display events,
                        # the continuation's tool_call and its tool message
                        # (TASK-3483). The MCP signer sees only a provider id.
                        prepared = [
                            native_call(tc, tools_schema=current_tools,
                                        truncated=bool(item.get("truncated")))
                            for tc in real_tool_calls
                        ]

                        def deadline_gate(_call):
                            nonlocal limit_reason
                            if time.monotonic() < deadline:
                                return None
                            limit_reason = "tool time budget"
                            return ("Not executed: the tool time budget expired "
                                    "before this call could start.")

                        raw_results = yield from run_round(
                            executor, prepared, response_id=response_id,
                            trigger_message_id=trigger_message_id,
                            cancelled=cancel_event.is_set, gate=deadline_gate,
                        )
                        if raw_results is None:
                            return
                        # Structured function_call_output items carry the
                        # result without its wrapper tag.
                        tool_results = [
                            {"tool_call_id": rc.call_id,
                             "content": strip_tool_result_tags(raw) or "",
                             "is_error": tool_result_is_error(raw)}
                            for rc, raw in zip(prepared, raw_results)
                        ]

                        # Retain every round for the persisted tool-results history.
                        round_context = "\n\n".join(
                            f"[{rc.name}]\n{past_result(tr['content'], len(rc.call.images))}"
                            for rc, tr in zip(prepared, tool_results)
                        )
                        ctx.progress.tool_context = "\n\n".join(
                            part for part in (ctx.progress.tool_context, round_context) if part
                        )

                        # The model's own words and reasoning before the calls
                        # go back with them (TASK-3483): DeepSeek thinking mode
                        # rejects a continuation without its reasoning.
                        assistant_msg = Msg(
                            role="assistant",
                            content=item.get("content") or "",
                            tool_calls=[
                                {"id": rc.call_id, "name": rc.name, "arguments": tc["function"]["arguments"]}
                                for tc, rc in zip(real_tool_calls, prepared)
                            ],
                            reasoning_fields=item.get("reasoning_fields") or None,
                        )
                        current_msgs.append(assistant_msg)

                        for tr in tool_results:
                            current_msgs.append(Msg(
                                role="tool",
                                content=tr["content"],
                                tool_call_id=tr["tool_call_id"],
                                tool_error=tr["is_error"],
                            ))
                        pictures = images_message(
                            prepared, getattr(llm_bawt.client, "model_definition", None))
                        if pictures is not None:
                            current_msgs.append(pictures)

                        # Ground the next decision on results without forcing
                        # an answer before dependent tool work is complete.
                        current_msgs.append(Msg(
                            role="user",
                            content=_LOOP_NOTE_PREFIX + prompt_text("tools.after_results"),
                        ))

                        # Continue to the next iteration. The interceptor adds
                        # the counted tool→text paragraph break.
                        break
                else:
                    # Stream finished without a tool_calls dict
                    # (pure content response). TASK-216: tokens
                    # were already yielded inline above, so
                    # nothing left to flush.
                    if final_pass and not (emitted_text or ctx.progress.empty_response):
                        yield TOOL_LIMIT_REPLY
                    return

                if final_pass:
                    return

        return native_stream_with_tool_loop()
