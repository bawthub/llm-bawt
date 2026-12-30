"""TASK-737: characterization of the extracted streaming tool-event interceptor."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt.service.pending_tool_calls import PendingToolCallCorrelator
from llm_bawt.service import tool_event_interceptor as tei
from llm_bawt.service.tool_event_interceptor import ToolEventInterceptor, js_len
from llm_bawt.service.turn_stream_context import _TEXT_DELTA_FLUSH_CHARS
from llm_bawt.agent_backends.upstream_status import TurnCompactions
from tests.support.turn_context import turn_context


class _Tts:
    def __init__(self):
        self.offset = 0
        self.fed = []

    def feed(self, s):
        self.fed.append(s)
        start = self.offset
        self.offset += len(s)
        return s if start == 0 else ""

    def end_block(self):
        return ""


def _make(*, agent=True, changed=None, usage=None, tts=None):
    published: list[dict] = []
    ctx = turn_context(
        turn_log_id="turn-1", trigger_message_id="trig-1", bot_id="bot-a", user_id="u1",
        is_agent_backend=agent, tts_scrubber=tts, model_alias="m@path", loop=Mock(),
        terminal_follower=Mock(),
    )
    svc = SimpleNamespace(_turn_log_store=SimpleNamespace(), config=None)
    changed_files = SimpleNamespace(persist=Mock(side_effect=changed or (lambda e: None)))
    turn_usage = SimpleNamespace(
        capture=Mock(side_effect=usage or (lambda **kw: None)),
        http_chunk=Mock(side_effect=lambda e: {"token_usage": e["token_usage"]}),
    )
    tool_calls = PendingToolCallCorrelator()
    pin = SimpleNamespace(observe=Mock())
    notices = SimpleNamespace(observe=Mock())
    stamps = SimpleNamespace(on_executing=Mock(), on_tool_started=Mock())
    approval, await_ = Mock(), Mock()
    interceptor = ToolEventInterceptor(
        ctx, svc=svc, publish_event_direct=lambda e: published.append(e),
        persist_publish_approval=approval, persist_publish_await=await_,
        changed_files=changed_files, turn_usage=turn_usage, pin_confirmer=pin,
        scheduled_notices=notices, tool_calls=tool_calls, exec_stamps=stamps,
    )
    return SimpleNamespace(
        it=interceptor, ctx=ctx, svc=svc, published=published, pin=pin,
        notices=notices, stamps=stamps, approval=approval, await_=await_,
        changed=changed_files, usage=turn_usage,
    )


def _types(published):
    return [(e["_type"], e.get("event")) for e in published]


def test_tool_start_records_the_reasoning_written_before_it():
    # TASK-3118: a reloaded reply splits its reasoning between the calls.
    h = _make()
    list(h.it.run([
        {"event": "reasoning", "text": "first🙂"},
        {"event": "tool_call", "name": "Bash", "arguments": {}, "tool_use_id": "tu1", "provider": "claude"},
        {"event": "reasoning", "text": "second"},
        {"event": "tool_call", "name": "Bash", "arguments": {}, "tool_use_id": "tu2", "provider": "claude"},
    ]))
    starts = [e for e in h.published if e.get("event") == "tool_start"]
    assert [e["reasoning_offset"] for e in starts] == [js_len("first🙂"), js_len("first🙂second")]


def test_text_tool_text_ordering_offsets_and_paragraph_break():
    h = _make()
    out = list(h.it.run([
        "Hi 🙂.",
        {"event": "tool_call", "name": "Bash", "arguments": {"c": 1}, "tool_use_id": "tu1",
         "provider": "claude"},
        {"event": "tool_result", "name": "Bash", "tool_use_id": "tu1", "result": "ok"},
        "Done",
    ]))
    pre = js_len("Hi 🙂.")
    assert pre == len("Hi 🙂.") + 1
    # Paragraph break injected before text that follows a tool.
    assert out[0] == "Hi 🙂." and out[-2:] == ["\n\n", "Done"]
    call = out[1]
    assert call["_text_offset"] == pre and call["_call_id"].startswith("call_")
    assert out[2]["_call_id"] == call["_call_id"]  # tool_use_id correlation
    # Text flushed before the tool event; tail flushed at end.
    assert _types(h.published) == [
        ("text_delta", None), ("tool_event", "tool_start"),
        ("tool_event", "tool_end"), ("text_delta", None),
    ]
    first, start, end, last = h.published
    assert first["text_offset"] == 0 and first["delta"] == "Hi 🙂."
    assert start["text_offset"] == pre and start["tool_use_id"] == "tu1"
    assert end["call_id"] == start["call_id"] and end["result"] == "ok"
    assert last["delta"] == "\n\nDone" and last["text_offset"] == pre
    assert h.ctx.progress.stream_text_offset == pre + 2 + 4
    details = h.ctx.progress.tool_calls
    assert details[0]["text_offset"] == pre and details[0]["result"] == "ok"
    h.stamps.on_tool_started.assert_called_once_with("tu1", call["_call_id"])


def test_subagent_tool_mid_text_does_not_split_the_parent_text():
    """TASK-3083: a sub-agent's tool fires while the parent's text streams."""
    h = _make()
    out = list(h.it.run([
        "plain browser conf",
        {"event": "tool_call", "name": "Bash", "arguments": {}, "tool_use_id": "sub1",
         "parent_tool_use_id": "agent1", "provider": "claude"},
        {"event": "tool_result", "name": "Bash", "tool_use_id": "sub1",
         "parent_tool_use_id": "agent1", "result": "ok"},
        "irm boxes.",
    ]))
    texts = [o for o in out if isinstance(o, str)]
    assert "".join(texts) == "plain browser confirm boxes."


def test_protocol_checkpoints_complete_text_and_reasoning_before_events():
    h = _make()
    h.ctx.terminal_follower = Mock()
    checkpoints = []

    def checkpoint(**fields):
        checkpoints.append((fields, len(h.published)))

    h.ctx.terminal_follower.write_partial.side_effect = checkpoint
    out = list(h.it.run([
        {"event": "reasoning", "text": "thinking"}, "Hi 🙂.",
        {"event": "tool_call", "name": "Read", "arguments": {}, "tool_use_id": "call"},
        {"event": "tool_result", "name": "Read", "result": "done", "tool_use_id": "call"},
        "Answer",
    ]))
    assert out[-2:] == ["\n\n", "Answer"]
    assert [fields for fields, _ in checkpoints] == [
        {"text_value": "", "reasoning": "thinking"},
        {"text_value": "Hi 🙂.", "reasoning": "thinking"},
        {"text_value": "Hi 🙂.\n\nAnswer", "reasoning": "thinking"},
    ]
    assert [seen for _, seen in checkpoints] == [0, 1, 4]
    assert h.published[-1]["delta"] == "\n\nAnswer"


class _FakeClock:
    """The interceptor's monotonic clock, advanced only by the test (TASK-2335)."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    fake = _FakeClock()
    # Only the interceptor's clock: the global time module stays real for pytest.
    monkeypatch.setattr(tei, "time", SimpleNamespace(monotonic=fake.monotonic, time=time.time))
    return fake


def test_protocol_reasoning_batches_are_checkpointed_before_publish(clock):
    """Size-only batching: the frozen clock keeps a slow run from adding a timed flush."""
    h = _make()
    h.ctx.terminal_follower = Mock()
    checkpoints = []
    h.ctx.terminal_follower.write_partial.side_effect = lambda **fields: checkpoints.append(
        (fields, len(h.published))
    )
    chunks = [{"event": "reasoning", "text": "r"} for _ in range(1024)]
    out = list(h.it.run(chunks + ["Answer"]))
    reasoning_events = [event for event in h.published if event["_type"] == "reasoning_delta"]
    assert "".join(event["delta"] for event in reasoning_events) == "r" * 1024
    assert [event["reasoning_offset"] for event in reasoning_events] == [0, 512]
    assert len(checkpoints) == 3  # two reasoning batches, one answer
    assert checkpoints[0][0]["reasoning"] == "r" * 512
    assert checkpoints[1][0]["reasoning"] == "r" * 1024
    assert checkpoints[2][0]["text_value"] == "Answer"
    assert out[-1] == "Answer"


def test_protocol_reasoning_flushes_a_small_batch_after_a_quarter_second(clock):
    h = _make()
    h.ctx.terminal_follower = Mock()

    def chunks():
        for i in range(3):
            if i == 2:
                clock.now += 0.249  # still inside the window: no flush yet
            yield {"event": "reasoning", "text": "r"}
        clock.now += 0.001  # 0.25 s since the batch started
        yield {"event": "reasoning", "text": "s"}
        yield {"event": "reasoning", "text": "t"}

    list(h.it.run(chunks()))
    offsets = [event["reasoning_offset"] for event in h.published if event["_type"] == "reasoning_delta"]
    assert offsets[0] == 0
    assert h.ctx.terminal_follower.write_partial.call_args_list[0].kwargs["reasoning"] == "rrrs"
    assert offsets[1:2] == [4]  # the next batch starts after the timed flush


def test_protocol_fence_loss_stops_before_any_partial_event():
    from llm_bawt.service.turn_execution import TurnExecutionDetached
    from llm_bawt.service.turn_terminal_protocol import FollowerFenceLost
    from tests.test_terminal_follower import follower

    h = _make()
    guard = follower()
    guard.protocol.write_partial.side_effect = FollowerFenceLost("lost to another owner")
    h.ctx.terminal_follower = guard
    with pytest.raises(TurnExecutionDetached):
        list(h.it.run(["Never publish"] ))
    assert guard.execution.detach_requested()
    assert h.published == []
    guard.protocol.claim.assert_not_called()


def test_a_bridge_cancel_is_kept_for_the_turns_ending():
    h = _make()
    assert list(h.it.run([{"event": "turn_cancelled", "abort_cause": "bridge_stop"}])) == []
    assert h.ctx.progress.cancelled and h.ctx.progress.abort_cause == "bridge_stop"


def test_text_buffer_flushes_at_threshold_and_feeds_tts():
    tts = _Tts()
    h = _make(tts=tts)
    chunk = "x" * _TEXT_DELTA_FLUSH_CHARS
    list(h.it.run([chunk, "ab", chunk]))
    assert [e["_type"] for e in h.published] == ["text_delta", "tts_delta", "text_delta"]
    assert h.published[2]["delta"] == "ab" + chunk
    assert h.published[2]["text_offset"] == _TEXT_DELTA_FLUSH_CHARS
    assert h.published[1]["tts_offset"] == 0 and tts.fed == [chunk, "ab" + chunk]


def test_a_text_blocks_first_words_go_out_at_once_then_batches_grow():
    """TASK-4342: a call speaks the first words without waiting for a full batch."""
    h = _make()
    words = ["word "] * 200
    tool = {"event": "tool_call", "name": "Bash", "arguments": {}, "tool_use_id": "tu1", "provider": "claude"}
    list(h.it.run([*words, tool, "After. ", "x" * 7]))
    deltas = [e for e in h.published if e["_type"] == "text_delta"]
    assert [len(e["delta"]) for e in deltas[:7]] == [5, 5, 10, 20, 40, 80, 80]
    # The block after a tool starts fast again, and nothing is lost or repeated.
    tail = [e["delta"] for e in deltas[-2:]]
    assert tail[0].strip() == "After." and tail[1] == "x" * 7
    offset = 0
    for event in deltas:
        assert event["text_offset"] == offset
        offset += js_len(event["delta"])


def test_reasoning_is_published_and_kept_out_of_text_offsets():
    h = _make()
    out = list(h.it.run([
        {"event": "reasoning", "text": "think🙂"}, {"event": "reasoning", "text": "more"},
        {"event": "reasoning", "text": ""}, "answer",
    ]))
    assert out == [
        {"_type": "reasoning_delta", "delta": "think🙂more"}, "answer",
    ]
    r = [e for e in h.published if e["_type"] == "reasoning_delta"]
    assert [e["reasoning_offset"] for e in r] == [0]
    assert h.ctx.progress.reasoning == "think🙂more"
    assert h.published[-1]["text_offset"] == 0


def test_steer_frames_do_not_confirm_a_prompt_pin():
    h = _make()
    list(h.it.run([{"event": "steer_lifecycle", "phase": "x"}, "a", "b"]))
    assert h.published[0]["_type"] == "steer_lifecycle" and "event" not in h.published[0]
    assert h.pin.observe.call_count == 2 and h.notices.observe.call_count == 2


def _steer(state, message_id, **extra):
    return {"event": "steer_lifecycle", "state": state, "message_id": message_id, **extra}


def test_only_the_users_own_message_bounds_their_heard_cut():
    # TASK-3806: the answer to it is spoken, so the earlier cut can't reach it.
    from llm_bawt.memory.heard_cut import PENDING_CUTS

    for user_authored, expected in ((True, (0, 6)), (False, (0, None))):
        h = _make()
        h.ctx.assistant_message_id = "reply-1"
        PENDING_CUTS.put("reply-1", 0)
        list(h.it.run([
            "Hi 🐘 ", _steer("queued", "m1", user_authored=user_authored),
            _steer("started", "m1"), "Pineapple."]))
        assert PENDING_CUTS.take("reply-1") == expected


def test_native_cancel_stops_before_publishing():
    h = _make(agent=False)
    h.ctx.cancel_event.set()
    assert list(h.it.run(["a"])) == []
    assert h.published == []


def test_control_events_are_consumed_not_yielded():
    usage_evt = {"_type": "turn_usage", "token_usage": {"in": 1}}
    h = _make(usage=lambda **kw: usage_evt)
    out = list(h.it.run([
        {"event": "turn_cancelled", "abort_cause": "user"},
        {"event": "metadata", "upstream_model": "up"},
        {"event": "live_usage", "token_usage": {"in": 1}},
        {"event": "token_usage", "token_usage": {"in": 2}},
        {"event": "attachments", "attachments": [{"a": 1}, "bad"]},
        {"event": "tool_executing", "tool_use_id": "t"},
        {"event": "subagent_progress", "task_id": "k", "tool_use_id": None},
        {"event": "llm_response", "response_id": "r1"},
        {"event": "upstream_status", "status": "retrying"},
    ]))
    assert out == [{"_type": "turn_usage", "token_usage": {"in": 1}}]
    assert h.ctx.progress.cancelled and h.ctx.progress.abort_cause == "user"
    assert h.ctx.progress.upstream_model == "up"
    assert h.ctx.progress.token_usage == {"in": 2}
    assert h.ctx.progress.attachments == [{"a": 1}]
    assert h.usage.capture.call_args.kwargs["model"] == "m@path"
    types = [e["_type"] for e in h.published]
    assert types[:3] == ["turn_usage", "subagent_progress", "llm_response_observed"]
    assert h.published[1]["task_id"] == "k" and h.published[1]["tool_use_id"] is None


def _phase(phase, since, outcome=None):
    return {"event": "upstream_status", "phase": phase, "since": since, "compaction_outcome": outcome}


def test_each_compaction_keeps_its_place_live_and_on_the_turn_usage():
    # TASK-3781: chat marks a compaction in the reply where it happened.
    h = _make(usage=lambda **kw: {"_type": "turn_usage", "token_usage": kw["token_usage"]})
    list(h.it.run([
        "Hi 🙂.",
        _phase("compacting", 10.0),
        _phase("retrying", 11.0),  # a retry inside it is still the same compaction
        _phase("compacting", 12.0),
        _phase("waiting_model", 13.0, "success"),
        {"event": "live_usage", "token_usage": {"in": 1}},
        " More.",
        _phase("compacting", 20.0),
        _phase("waiting_model", 21.0, "failed"),
    ]))
    first = {"started_at": 10.0, "ended_at": 13.0, "outcome": "success", "text_offset": js_len("Hi 🙂.")}
    second = {"started_at": 20.0, "ended_at": 21.0, "outcome": "failed", "text_offset": js_len("Hi 🙂. More.")}
    live = [e["compactions"] for e in h.published if e["_type"] == "upstream_status"]
    assert live[0] == live[2] == [{**first, "ended_at": None, "outcome": None}]
    assert live[3] == [first]
    assert live[-1] == [first, second]
    # The checkpoint is saved with it, and a turn cut off now keeps both.
    assert h.usage.capture.call_args.kwargs["token_usage"] == {"in": 1, "compactions": [first]}
    assert h.ctx.progress.token_usage == {"in": 1, "compactions": [first, second]}


def test_a_resumed_run_does_not_mark_a_recorded_compaction_twice():
    recorded = {"started_at": 10.0, "ended_at": 13.0, "outcome": "success", "text_offset": 4}
    log = TurnCompactions([recorded])
    assert not log.observe(_phase("compacting", 10.0), 4)
    assert not log.observe(_phase("waiting_model", 13.0, "success"), 4)
    assert log.observe(_phase("compacting", 20.0), 9)
    assert [e["started_at"] for e in log.entries] == [10.0, 20.0]


def test_approvals_and_questions_persist_and_still_yield():
    h = _make()
    a = {"event": "approval_required", "id": 1}
    q = {"event": "await_tool_result", "id": 2}
    assert list(h.it.run([a, q])) == [a, q]
    h.approval.assert_called_once_with(a)
    h.await_.assert_called_once_with(q)


def test_file_changed_persisted_before_publish_and_tool_end_metadata_order():
    def persist(e):
        return {"file": e.get("file") or "f.py", "summary": "s"}

    h = _make(changed=persist)
    list(h.it.run([
        {"event": "file_changed", "file": "a.py", "tool_use_id": "t0", "tool_name": "Edit"},
        {"event": "tool_call", "name": "Edit", "tool_use_id": "t1"},
        {"event": "tool_result", "name": "Edit", "tool_use_id": "t1", "result": "x"},
        {"event": "tool_call", "name": "Edit", "tool_use_id": "t2"},
        {"event": "tool_result", "name": "Edit", "tool_use_id": "t2", "is_error": True},
    ]))
    assert _types(h.published) == [
        ("file_changed", None), ("tool_event", "tool_start"), ("tool_event", "tool_end"),
        ("file_changed", None), ("tool_event", "tool_start"), ("tool_event", "tool_end"),
    ]
    assert h.published[0]["file"] == "a.py"
    # Errored tool_end is not persisted as a change.
    assert h.changed.persist.call_count == 2


@pytest.mark.parametrize("name", ["Read", ""])
def test_tool_result_without_id_falls_back_to_name_or_lifo(name):
    h = _make()
    out = list(h.it.run([
        {"event": "tool_call", "name": "Read"},
        {"event": "tool_result", "name": name, "result": "r"},
    ]))
    assert out[1]["_call_id"] == out[0]["_call_id"]


def test_stream_idle_flushes_text_tail_without_yielding_or_confirming():
    """TASK-2613: a quiet stream publishes the sub-threshold tail before the tool_call."""
    h = _make()
    lead, tail = "x" * _TEXT_DELTA_FLUSH_CHARS, "Short tail."
    run = h.it.run([
        lead,
        tail,
        {"event": "stream_idle"},
        {"event": "tool_call", "name": "Bash", "arguments": {}, "tool_use_id": "tu1",
         "provider": "claude"},
    ])
    assert next(run) == lead
    h.published.clear()
    assert next(run) == tail
    assert h.published == []  # still buffered below the threshold
    nxt = next(run)  # consuming past the idle tick publishes the tail
    assert nxt["event"] == "tool_call"  # stream_idle itself is never yielded
    deltas = [e for e in h.published if e["_type"] == "text_delta"]
    assert [(d["delta"], d["text_offset"]) for d in deltas] == [(tail, js_len(lead))]
    # The tail was published before the tool event, and nothing is re-sent.
    assert h.published[0]["_type"] == "text_delta"
    observed = [c.args[0] for c in h.pin.observe.call_args_list]
    assert {"event": "stream_idle"} not in observed  # idle never confirms output
    list(run)
    assert len([e for e in h.published if e["_type"] == "text_delta"]) == 1


def test_stream_idle_with_empty_buffer_is_a_noop():
    h = _make()
    assert list(h.it.run([{"event": "stream_idle"}])) == []
    assert h.published == []
    h.pin.observe.assert_not_called()


def test_tool_call_ends_the_tts_block_without_waiting_for_the_next_one():
    """TASK-2613: pre-tool text is spoken at the tool start, once, in order."""
    from llm_bawt.utils.speech_text import StreamingTTSScrubber

    h = _make(tts=StreamingTTSScrubber())
    list(h.it.run([
        "Checking that now.",
        {"event": "tool_call", "name": "Bash", "arguments": {}, "tool_use_id": "tu1",
         "provider": "claude"},
        {"event": "tool_result", "name": "Bash", "tool_use_id": "tu1", "result": "ok"},
        "Done.",
    ]))
    tts = [e for e in h.published if e["_type"] == "tts_delta"]
    assert [(e["delta"], e["tts_offset"]) for e in tts] == [("Checking that now.\n", 0)]
    # Spoken at the tool start, before any later text is published.
    assert h.published.index(tts[0]) < next(
        i for i, e in enumerate(h.published) if e["_type"] == "text_delta" and "Done." in e["delta"]
    )
    assert h.ctx.tts_scrubber.flush() == "Done."


def test_tts_end_block_holds_inside_an_open_code_fence():
    from llm_bawt.utils.speech_text import StreamingTTSScrubber

    sc = StreamingTTSScrubber()
    assert sc.feed("Here:\n```py\nx = 1") == ""
    assert sc.end_block() == ""
    assert sc.buf.endswith("x = 1")


def test_idle_flush_survives_non_flushing_frames_before_the_tool_call():
    """TASK-2613 review: subagent progress after text must not disarm the flush."""
    import queue

    from llm_bawt.agent_backends.agent_bridge import drain_with_idle_flush

    now = [0.0]
    tool = {"event": "tool_call", "name": "Bash", "arguments": {}, "tool_use_id": "tu1",
            "provider": "claude"}
    script = iter([
        "Short tail.",
        {"event": "subagent_progress", "task_id": "bg1"},  # arrives inside the window
        queue.Empty,  # quiet while the model writes the tool input
        tool,
        None,
    ])

    class _Q:
        def get(self, timeout):
            step = next(script)
            if step is queue.Empty:
                now[0] += timeout
                raise queue.Empty
            now[0] += 0.05
            if step is tool:
                # Sampled BEFORE the queue hands over the tool call, so the
                # interceptor's own pre-tool flush cannot mask a missed idle.
                seen_tool_with[:] = [e["delta"] for e in h.published if e["_type"] == "text_delta"]
            return step

    h = _make()
    seen_tool_with: list[str] = []
    list(h.it.run(drain_with_idle_flush(_Q(), lambda: True, clock=lambda: now[0])))
    assert seen_tool_with == ["Short tail."]
    # Published exactly once over the whole turn.
    assert [e["delta"] for e in h.published if e["_type"] == "text_delta"] == ["Short tail."]


def test_pending_tool_row_shares_call_id_and_is_not_persisted_or_yielded():
    # TASK-3378: early row at tool-use start; the real start fills it in.
    h = _make()
    out = list(h.it.run([
        "Writing.",
        {"event": "tool_pending", "name": "Write", "tool_use_id": "tu1", "provider": "claude",
         "response_id": "msg_1"},
        {"event": "tool_call", "name": "Write", "arguments": {"p": 1}, "tool_use_id": "tu1",
         "provider": "claude",
         "response_id": "msg_1"},
    ]))
    assert [o for o in out if isinstance(o, dict) and o.get("event") == "tool_pending"] == []
    assert _types(h.published) == [
        ("text_delta", None), ("tool_event", "tool_start"), ("tool_event", "tool_start"),
    ]
    _, pending, real = h.published
    assert pending["pending"] is True and pending["arguments"] == {}
    assert pending["exec_tracked"] is True
    assert not real.get("pending") and real["arguments"] == {"p": 1}
    assert pending["response_id"] == real["response_id"] == "msg_1"
    assert pending["call_id"] == real["call_id"]
    assert pending["text_offset"] == real["text_offset"] == js_len("Writing.")
    assert len(h.ctx.progress.tool_calls) == 1


def test_pending_tool_row_streams_partial_args_until_the_real_start():
    # TASK-3670: args the model is still writing refill the same pending row;
    # a stray partial after the real start never resurrects it.
    h = _make()
    list(h.it.run([
        "Running.",
        {"event": "tool_pending", "name": "Bash", "tool_use_id": "tu1", "provider": "claude"},
        {"event": "tool_pending", "name": "Bash", "tool_use_id": "tu1", "provider": "claude",
         "arguments": {"command": "cat <<'EOF'"}},
        {"event": "tool_pending", "name": "Bash", "tool_use_id": "tu1", "provider": "claude",
         "arguments": {"command": "cat <<'EOF'\nhello"}},
        {"event": "tool_call", "name": "Bash", "arguments": {"command": "cat <<'EOF'\nhello\nEOF"},
         "tool_use_id": "tu1", "provider": "claude"},
        {"event": "tool_pending", "name": "Bash", "tool_use_id": "tu1", "provider": "claude",
         "arguments": {"command": "late"}},
    ]))
    starts = [e for e in h.published if e.get("event") == "tool_start"]
    assert [(e.get("pending"), e.get("args_seq"), e["arguments"]) for e in starts] == [
        (True, 0, {}),
        (True, 1, {"command": "cat <<'EOF'"}),
        (True, 2, {"command": "cat <<'EOF'\nhello"}),
        (None, None, {"command": "cat <<'EOF'\nhello\nEOF"}),
    ]
    assert len({e["call_id"] for e in starts}) == 1
    assert {e["text_offset"] for e in starts} == {js_len("Running.")}
    assert [e["_type"] for e in h.published if e["_type"] == "text_delta"] == ["text_delta"], h.published


def test_a_call_keeps_the_time_its_row_first_appeared():
    # TASK-4859: a message sent while the model writes the call sorts after
    # the card already on screen, live and from the saved start.
    h = _make()
    list(h.it.run([
        {"event": "tool_pending", "name": "Write", "tool_use_id": "tu1", "ts": 100.0},
        {"event": "tool_pending", "name": "Write", "tool_use_id": "tu1", "ts": 108.0,
         "arguments": {"file_path": "a.txt"}},
        {"event": "tool_call", "name": "Write", "arguments": {"file_path": "a.txt"},
         "tool_use_id": "tu1", "ts": 115.0},
        {"event": "tool_call", "name": "Read", "arguments": {}, "tool_use_id": "tu2", "ts": 116.0},
    ]))
    starts = [e for e in h.published if e.get("event") == "tool_start"]
    assert [e["ts"] for e in starts] == [100.0, 100.0, 100.0, 116.0]


@pytest.mark.parametrize("between", [
    [],
    # TASK-4903: a message landing mid-turn is not the end of the paragraph.
    [{"event": "steer_lifecycle", "state": "completed"}],
])
def test_speech_idle_speaks_held_text_while_the_model_thinks(between):
    """TASK-3455: text without a paragraph break stays unspoken through a
    thinking pause unless the quiet stream ends the speech block."""
    import queue

    from llm_bawt.agent_backends.agent_bridge import drain_with_idle_flush
    from llm_bawt.utils.speech_text import StreamingTTSScrubber

    now = [0.0]
    script = iter([
        "I'll trace what's pulling her gaze down", *between, queue.Empty, queue.Empty, None])

    class _Q:
        def get(self, timeout):
            step = next(script)
            if step is queue.Empty:
                now[0] += timeout
                raise queue.Empty
            now[0] += 0.05
            return step

    h = _make(tts=StreamingTTSScrubber())
    list(h.it.run(drain_with_idle_flush(_Q(), lambda: True, clock=lambda: now[0])))
    spoken = [e["delta"] for e in h.published if e["_type"] == "tts_delta"]
    assert spoken == ["I'll trace what's pulling her gaze down\n"]


@pytest.mark.parametrize("vendor,expected", [("local", True), ("sample", False), (None, False)])
def test_live_status_says_whether_the_model_is_self_hosted(monkeypatch, vendor, expected):
    # TASK-3843: only a model on the user's own hardware is called slow.
    route = Mock(return_value={"access_vendor": vendor}, side_effect=None if vendor else RuntimeError("no route"))
    monkeypatch.setattr("llm_bawt.service.tool_event_interceptor.turn_route", route)
    h = _make()
    h.ctx.llm_bawt = object()
    status = {"event": "upstream_status", "state": "active", "phase": "stalled", "since": 1.0}
    list(h.it.run([status, status]))
    assert [e["self_hosted"] for e in h.published if e["_type"] == "upstream_status"] == [expected] * 2
    assert route.call_count == 1


def test_a_preapproved_tool_is_marked_even_when_nobody_reads_the_turn():
    h = _make()
    h.svc._turn_log_store.set_preapproved = Mock()
    assert list(h.it.run([{"event": "tool_preapproved", "tool_use_id": "tu1", "tool_name": "Bash"}])) == []
    [event] = [e for e in h.published if e["_type"] == "tool_preapproved"]
    assert (event["turn_id"], event["tool_use_id"], event["severity"]) == ("turn-1", "tu1", "medium")
    h.svc._turn_log_store.set_preapproved.assert_called_once_with("tu1")


def test_a_preapproval_that_beats_its_tool_start_is_saved_once_the_row_exists():
    # The bridge's PreToolUse hook can outrun the call's own start.
    h = _make()

    def mark(tool_use_id):
        return any(e.get("event") == "tool_start" and e["tool_use_id"] == tool_use_id
                   for e in h.published)

    h.svc._turn_log_store.set_preapproved = Mock(side_effect=mark)
    saved = h.svc._turn_log_store.set_preapproved
    list(h.it.run([
        {"event": "tool_preapproved", "tool_use_id": "tu1", "tool_name": "Bash"},
        {"event": "tool_call", "name": "Bash", "arguments": {}, "tool_use_id": "tu0"},
        {"event": "tool_call", "name": "Bash", "arguments": {}, "tool_use_id": "tu1"},
        {"event": "tool_call", "name": "Bash", "arguments": {}, "tool_use_id": "tu2"},
    ]))
    assert [c.args for c in saved.call_args_list] == [("tu1",), ("tu1",)]
    assert saved("tu1")
