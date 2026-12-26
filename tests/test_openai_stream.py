"""One renderer turns a started turn into the OpenAI event stream."""

import asyncio
import json
from types import SimpleNamespace

from llm_bawt.service.openai_stream import openai_stream
from llm_bawt.service.turn_handle import TurnHandle
from tests.support.turn_context import replaced_by_newer_message, turn_context


def _turn(*items, agent=True, voice=False, replaced=False, **handle):
    queue = asyncio.Queue()
    for item in items:
        queue.put_nowait(item)
    context = turn_context(
        chunk_queue=queue, is_agent_backend=agent, bot_id="nova", turn_log_id="turn-1",
        llm_bawt=SimpleNamespace(bot=SimpleNamespace(voice_optimized=voice)),
        upstream_model="upstream", text="Half", **(replaced_by_newer_message() if replaced else {}),
    )
    return TurnHandle("alias", context=context, **handle)


def _render(turn):
    async def collect():
        return [event async for event in openai_stream(turn)]

    events = asyncio.run(collect())
    assert events[-1] == "data: [DONE]\n\n"
    return [json.loads(event[len("data: "):]) for event in events[:-1]]


def _deltas(payloads):
    return [p["choices"][0]["delta"] for p in payloads if p.get("object") == "chat.completion.chunk"]


def test_held_text_is_sent_before_the_tool_call_that_follows_it():
    payloads = _render(_turn(
        "First. Then loo", "king", {"event": "tool_call", "name": "read", "arguments": {"p": "é"},
                                    "_call_id": "c1", "_text_offset": 19},
        {"event": "tool_result"}, "Done.", None))
    assert [d.get("content") for d in _deltas(payloads)] == ["First.", " Then looking", None, None, "Done.", None]
    [call] = _deltas(payloads)[2]["tool_calls"]
    assert call == {"index": 0, "id": "c1", "type": "function", "text_offset": 19,
                    "function": {"name": "read", "arguments": '{"p": "é"}'}}
    assert [p["choices"][0]["finish_reason"] for p in payloads][-3:] == ["tool_calls", None, "stop"]
    assert payloads[-1]["model"] == "upstream" and payloads[0]["model"] == "alias"
    assert len({p["id"] for p in payloads}) == 1


def test_a_failed_turn_sends_its_text_the_warning_and_the_saved_marker():
    payloads = _render(_turn("Half", ValueError("upstream closed")))
    assert _deltas(payloads)[0] == {"content": "Half"}
    assert payloads[1]["warnings"] == ["stream_interrupted: upstream closed"]
    assert "upstream closed" in _deltas(payloads)[1]["content"]
    assert payloads[-1]["choices"][0]["finish_reason"] == "stop"


def test_a_turn_that_failed_without_a_reply_sends_the_saved_note():
    turn = _turn(None, agent=False)
    turn.context.progress.text = "⚠️ **Turn failed** — no room"  # as finalize leaves it
    turn.context.progress.terminal_error_text = "no room"
    assert _deltas(_render(turn))[0] == {"content": "⚠️ **Turn failed** — no room"}


def test_a_reply_a_newer_message_stopped_says_it_was_cut_short():
    payloads = _render(_turn("Once upon", None, agent=False, replaced=True))
    assert _deltas(payloads)[0] == {"content": "Once upon"}
    assert payloads[-1]["choices"][0]["finish_reason"] == "cancelled"


def test_events_already_on_the_live_stream_are_not_repeated():
    payloads = _render(_turn(
        {"_type": "tool_event"}, {"event": "approval_required", "tool_use_id": "a"}, None))
    assert _deltas(payloads) == [{}]


def test_warnings_and_a_reopened_session_come_first():
    payloads = _render(_turn("Hi.", None, warnings=["fallback"], resumed={"session_id": "s"}))
    assert payloads[0] == {"session_id": "s", "object": "chat.completion.session_resumed"}
    assert payloads[1]["warnings"] == ["fallback"]


def test_a_turn_that_never_started_says_why():
    [warning, stop] = _render(TurnHandle("alias", refusal=ValueError("side_ended")))
    assert warning["warnings"] == ["request_failed: side_ended"]
    assert stop["choices"][0]["finish_reason"] == "stop"
    assert _render(TurnHandle("alias", receipt={"object": "chat.completion.queued"})) == [
        {"object": "chat.completion.queued"}]


def test_emotes_are_filtered_for_a_voice_chat_bot_only():
    text = "Hello *waves* there."
    voiced = _deltas(_render(_turn(text, None, agent=False, voice=True)))
    agent = _deltas(_render(_turn(text, None, agent=True, voice=True)))
    assert "waves" not in "".join(d.get("content", "") for d in voiced)
    assert "".join(d.get("content", "") for d in agent) == text
