"""Normal finalizers freeze before history and never publish a losing reply."""
from __future__ import annotations

from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import asyncio
import pytest
from sqlmodel import Session

from llm_bawt.memory.cut_off_text import as_model_reads
from llm_bawt.sessions.tool_call_store import ToolCallRecord
from llm_bawt.service.turn_stream_context import EMPTY_RESPONSE_ERROR
from llm_bawt.service.turn_stream_finalize import turn_failure_suffix
from llm_bawt.utils.speech_text import StreamingTTSScrubber
from llm_bawt.service.session_lifecycle.auto_new import AutoNewDecision
from llm_bawt.service.turn_stream_finalize import TurnStreamFinalizer
from llm_bawt.service.turn_terminal_finalize import (
    prepare_terminal_content, project_execution_terminal,
)
from tests.support.terminal_turns import insert_turn, protocol, read
from tests.support.turn_context import finalizer_context, stream_request

__all__ = ["protocol"]


@pytest.fixture
def stream_case(protocol, monkeypatch):
    turn = insert_turn(protocol.engine)
    row = read(protocol.engine, turn)
    store = SimpleNamespace(
        get_turn=lambda turn_id: read(protocol.engine, turn_id),
        changed_files_summary=Mock(return_value={"files": [{"path": "frozen.txt"}]}),
    )
    ctx = finalizer_context(store, monkeypatch, partial=" final **reply** ")
    ctx.turn_log_id = turn
    ctx.terminal_history_session_id = row.history_session_id
    ctx.progress.terminal_error_text = None
    ctx.terminal_follower = Mock(protocol=protocol, lease=protocol.claim(turn))
    ctx.redis_sub, ctx.loop, ctx.publish_lock = object(), object(), object()
    ctx.progress.stream_text_offset = 23
    ctx.llm_bawt = SimpleNamespace(
        adapter=SimpleNamespace(clean_output=lambda text: text.strip()),
    )
    ctx.svc._extract_agent_backend_tool_calls = Mock(return_value=[])
    ctx.svc._resolve_turn_token_usage = Mock(return_value={"input_tokens": 7, "output_tokens": 3})
    project = Mock()
    monkeypatch.setattr(
        "llm_bawt.service.turn_terminal_finalize.project_execution_terminal_from_worker", project,
    )
    bump = Mock()
    monkeypatch.setattr("llm_bawt.service.turn_stream_finalize.bump_after_finalize", bump)
    finalizer = TurnStreamFinalizer(
        ctx,
        enrich_attachment_refs=lambda refs: [{**ref, "url": "/frozen"} for ref in refs],
    )
    return ctx, finalizer, project, bump


def snapshot(protocol, ctx):
    return json.loads(read(protocol.engine, ctx.turn_log_id).terminal_snapshot_json)


def test_stream_freezes_every_terminal_field_before_projection(protocol, stream_case):
    ctx, finalizer, project, bump = stream_case
    ctx.progress.tool_context = "[Read]\nfrozen result"
    ctx.progress.reasoning = "frozen reasoning"
    ctx.progress.attachments[:] = [{"asset_id": "image"}]
    ctx.progress.approval_id = "approval"
    ctx.progress.animation = "happy"
    ctx.tts_scrubber = StreamingTTSScrubber()
    prefix = ctx.tts_scrubber.feed(ctx.progress.text)
    before_offset = ctx.tts_scrubber.offset

    def observe_committed(*args, **kwargs):
        frozen = snapshot(protocol, ctx)
        assert read(protocol.engine, ctx.turn_log_id).terminal_protocol_state == "pending"
        assert frozen["response_text"] == "final **reply**"
        assert frozen["tool_context"] == "[Read]\nfrozen result"
        assert frozen["history_session_id"] == ctx.terminal_history_session_id
        assert frozen["reasoning"] == "frozen reasoning"
        completion = frozen["completion"]
        assert completion["status"] == "completed" and completion["end_reason"] == "approval"
        assert completion["approval_id"] == "approval" and completion["animation"] == "happy"
        assert completion["changed_files"] == {"files": [{"path": "frozen.txt"}]}
        assert completion["text_offset"] == 23
        assert completion["token_usage"] == {"input_tokens": 7, "output_tokens": 3}
        assert completion["attachments"] == [{"asset_id": "image", "url": "/frozen"}]
        assert frozen["tts_tail"]["tts_offset"] == before_offset
        assert completion["tts_text"] == prefix + frozen["tts_tail"]["delta"]
        ctx.terminal_follower.close.assert_called_once()

    project.side_effect = observe_committed
    finalizer.finalize(prepared_messages=[])
    project.assert_called_once_with(
        protocol, ctx.turn_log_id, ctx.redis_sub, ctx.loop, publish_lock=ctx.publish_lock,
    )
    assert ctx.progress.text == "final **reply**"
    assert ctx.chunk_queue == [None] and ctx.done_event.is_set()
    bump.assert_called_once()


_CLAIM = "I renamed the file, updated the album and pushed the change."


@pytest.mark.parametrize("change, marked", [
    (lambda ctx: None, True),
    (lambda ctx: ctx.progress.tool_calls.append({"tool": "Bash", "result": "ok"}), False),
    (lambda ctx: setattr(ctx, "is_agent_backend", False), False),
    (lambda ctx: setattr(ctx.progress, "text", "Done."), False),
    (lambda ctx: setattr(ctx.progress, "cancelled", True), False),
    (lambda ctx: setattr(ctx.progress, "terminal_error_text", "bridge went away"), False),
], ids=["no tools", "a tool", "chat bot", "short", "stopped", "failed"])
def test_an_agents_reply_without_tools_is_marked_where_it_is_saved(protocol, stream_case, change, marked):
    """TASK-5067: the row and the turn_complete both say it, before anything is published."""
    ctx, finalizer, *_ = stream_case
    ToolCallRecord.__table__.create(protocol.engine)
    ctx.progress.text = _CLAIM
    ctx.svc._end_generation = Mock()
    change(ctx)
    finalizer.finalize(prepared_messages=[])
    assert (read(protocol.engine, ctx.turn_log_id).no_tools_recorded is True) is marked
    assert snapshot(protocol, ctx)["completion"].get("no_tools_recorded", False) is marked


def test_a_call_recorded_before_a_restart_keeps_the_reply_unmarked(protocol, stream_case):
    ctx, finalizer, *_ = stream_case
    ToolCallRecord.__table__.create(protocol.engine)
    ctx.progress.text = _CLAIM
    with Session(protocol.engine) as session:
        session.add(ToolCallRecord(turn_id=ctx.turn_log_id, tool_name="Bash"))
        session.commit()
    finalizer.finalize(prepared_messages=[])
    assert read(protocol.engine, ctx.turn_log_id).no_tools_recorded is None
    assert "no_tools_recorded" not in snapshot(protocol, ctx)["completion"]


def test_a_reset_the_bridge_confirmed_is_not_marked(protocol, stream_case, monkeypatch):
    ctx, finalizer, *_ = stream_case
    ToolCallRecord.__table__.create(protocol.engine)
    ctx.progress.text = _CLAIM
    monkeypatch.setattr("llm_bawt.service.turn_stream_finalize._turn_has_reset_ack", lambda *_: True)
    finalizer.finalize(prepared_messages=[])
    assert read(protocol.engine, ctx.turn_log_id).no_tools_recorded is None


@pytest.mark.parametrize("action, error, expected", [
    ("reset_only", None, "app confirmation"),
    ("reset_follow_up", None, "final **reply**"),
    ("reset_only", "seed failed", None),
])
def test_a_bare_reset_freezes_the_app_confirmation(protocol, stream_case, monkeypatch, action, error, expected):
    ctx, finalizer, *_ = stream_case
    ctx.bridge_reset_action, ctx.progress.terminal_error_text = action, error
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda config: protocol.engine)
    monkeypatch.setattr("llm_bawt.service.session_lifecycle.receipt.NewSessionReceipt.frozen_text",
                        lambda engine, *, turn_id: "app confirmation")
    finalizer.finalize(prepared_messages=[])
    frozen = snapshot(protocol, ctx)["response_text"]
    if expected is None:
        assert "app confirmation" not in frozen and read(protocol.engine, ctx.turn_log_id).status == "error"
    else:
        assert frozen == expected == ctx.progress.text


def test_a_failed_confirmation_lookup_commits_nothing(protocol, stream_case, monkeypatch):
    ctx, finalizer, project, *_ = stream_case
    ctx.bridge_reset_action = "reset_only"
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda config: protocol.engine)
    monkeypatch.setattr("llm_bawt.service.session_lifecycle.receipt.NewSessionReceipt.frozen_text",
                        Mock(side_effect=ConnectionError("database away")))
    finalizer.finalize(prepared_messages=[])
    assert read(protocol.engine, ctx.turn_log_id).terminal_protocol_state == "open"
    project.assert_not_called()
    assert ctx.chunk_queue == [None]


def test_a_fresh_session_start_is_saved_with_the_usage(protocol, stream_case):
    """TASK-3394: a chat client's usage passes no usage event, so only the ending can stamp it."""
    ctx, finalizer, *_ = stream_case
    ctx.svc._resolve_turn_token_usage.side_effect = lambda _llm, explicit: explicit or {"input_tokens": 7}
    ctx.auto_new = AutoNewDecision(0, 0, 0, 0, None, reason="idle_gap")
    finalizer.finalize(prepared_messages=[])
    usage = snapshot(protocol, ctx)["completion"]["token_usage"]
    assert (usage["input_tokens"], usage["context_action"], usage["context_action_reason"]) == (
        7, "auto_new", "idle_gap")


def test_stream_stop_winner_is_the_only_history_and_publication_source(protocol, stream_case):
    ctx, finalizer, project, bump = stream_case
    winner = protocol.interrupt(
        ctx.turn_log_id, status="aborted", end_reason="aborted", response_text="Stop-owned partial",
    ).snapshot
    finalizer.finalize(prepared_messages=[])
    assert snapshot(protocol, ctx) == winner
    assert ctx.progress.text == "Stop-owned partial"
    assert ctx.progress.cancelled
    bump.assert_not_called()
    project.assert_called_once()


def test_stream_error_is_marked_in_the_saved_reply(protocol, stream_case):
    ctx, finalizer, *_ = stream_case
    ctx.progress.terminal_error_text = "backend failed"
    finalizer.finalize(prepared_messages=[])
    frozen = snapshot(protocol, ctx)
    assert frozen["completion"]["status"] == "error"
    assert frozen["completion"]["end_reason"] == "upstream_error"
    assert frozen["completion"]["error_text"] == "backend failed"
    assert frozen["response_text"].count("Turn failed") == 1
    assert "backend failed" in frozen["response_text"]


@pytest.mark.parametrize("partial", [
    "",
    "Partial **answer**.",
    "First **paragraph**.\n\nLast sentence.",
    "First **paragraph**.\n\n",
])
def test_upstream_error_speech_retains_failure_marker_and_offsets(protocol, stream_case, partial):
    ctx, finalizer, *_ = stream_case
    ctx.progress.text = partial
    ctx.progress.terminal_error_text = "Backend unavailable."
    ctx.tts_scrubber = StreamingTTSScrubber()
    prefix = ctx.tts_scrubber.feed(partial)
    finalizer.finalize(prepared_messages=[])
    frozen = snapshot(protocol, ctx)
    assert frozen["tts_tail"]["tts_offset"] == len(prefix)
    spoken = frozen["completion"]["tts_text"]
    assert spoken == prefix + frozen["tts_tail"]["delta"]
    assert spoken.count("Turn failed") == 1 and "Backend unavailable." in spoken
    assert "**" not in spoken
    if partial:
        assert ("Partial answer." if partial.startswith("Partial") else "First paragraph.") in spoken
    if "Last sentence." in partial:
        assert "Last sentence." in spoken


def test_an_approval_that_could_not_be_saved_is_the_turns_reason(protocol, stream_case):
    ctx, finalizer, *_ = stream_case
    ctx.progress.approval_persist_failure = {"error": "approval DB unavailable"}
    finalizer.finalize(prepared_messages=[])
    completion = snapshot(protocol, ctx)["completion"]
    assert completion["end_reason"] == "approval_persist_failed"
    assert "approval DB unavailable" in completion["error_text"]


@pytest.mark.parametrize("cancelled", [False, True])
def test_empty_stream_still_commits_explicit_terminal(protocol, stream_case, cancelled):
    ctx, finalizer, *_ = stream_case
    ctx.progress.text = ""
    ctx.progress.cancelled = cancelled
    finalizer.finalize(prepared_messages=[])
    frozen = snapshot(protocol, ctx)
    assert frozen["response_text"] == ""
    assert frozen["completion"]["status"] == ("cancelled" if cancelled else "timeout")


@pytest.mark.parametrize("stopped, error", [
    ("stop", "the model returned an empty reply"),
    ("length", "the model ran out of room while thinking, before it could answer"),
])
def test_empty_model_reply_commits_empty_response_error(protocol, stream_case, stopped, error):
    from llm_bawt.clients.usage_hook import last_finish_reason

    ctx, finalizer, *_ = stream_case
    ctx.progress.text = ""
    last_finish_reason.set(stopped)
    ctx.progress.note_empty_reply()
    finalizer.finalize(prepared_messages=[])
    frozen = snapshot(protocol, ctx)
    assert frozen["completion"]["status"] == "error"
    assert frozen["completion"]["end_reason"] == "empty_response"
    assert frozen["completion"]["error_text"] == error
    assert frozen["response_text"] == turn_failure_suffix("", error)
    assert as_model_reads("assistant", frozen["response_text"]) == ""


@pytest.mark.parametrize("values, end_reason", [
    ({}, "empty_response"),
    ({"voice": True}, "error"),
    ({"cancelled": True}, "aborted"),
], ids=["chat", "call", "stopped"])
def test_a_bridge_turn_that_only_thought_says_why_except_in_a_call(protocol, stream_case, values, end_reason):
    """TASK-5090: the person saw only "Turn failed"."""
    ctx, finalizer, *_ = stream_case
    ctx.progress.text, ctx.progress.reasoning = "", "Let me send the page."
    ctx.progress.cancelled = values.get("cancelled", False)
    ctx.request = stream_request(voice_input=values.get("voice", False))
    finalizer.finalize(prepared_messages=[])
    frozen = snapshot(protocol, ctx)
    assert frozen["completion"]["end_reason"] == end_reason
    shown = turn_failure_suffix("", EMPTY_RESPONSE_ERROR) if end_reason == "empty_response" else ""
    assert frozen["response_text"] == shown


@pytest.mark.parametrize("reason", ["question", "approval"])
def test_textless_deferral_is_completed_not_timeout(protocol, stream_case, reason):
    ctx, finalizer, project, _ = stream_case
    ctx.progress.text = ""
    setattr(ctx.progress, f"{reason}_id", "deferred-id")
    ctx.svc._pending_question_store = SimpleNamespace(get=lambda _id: None)
    finalizer.finalize(prepared_messages=[])
    frozen = snapshot(protocol, ctx)
    assert frozen["response_text"] == ""
    assert frozen["completion"]["status"] == "completed"
    assert frozen["completion"]["end_reason"] == reason
    assert frozen["completion"][f"{reason}_id"] == "deferred-id"
    project.assert_called_once()


def test_a_question_that_was_not_saved_ends_the_turn_with_that_error(protocol, stream_case):
    ctx, finalizer, *_ = stream_case
    ctx.progress.question_save_failed = True
    finalizer.finalize(prepared_messages=[])
    frozen = snapshot(protocol, ctx)
    assert frozen["completion"]["status"] == "error"
    assert "could not be saved" in frozen["response_text"]


@pytest.mark.parametrize("result, is_error, status", [
    ({"house": "h1", "changed": True, "end_turn": True}, False, "completed"),
    ({"house": "h1", "changed": False}, False, "timeout"),
    ({"house": "h1", "end_turn": True}, True, "timeout"),
], ids=["moved", "already-there", "failed"])
def test_textless_turn_ended_by_a_house_move_is_completed(protocol, stream_case, result, is_error, status):
    ctx, finalizer, *_ = stream_case
    ctx.progress.text = ""
    ctx.progress.tool_calls[:] = [{
        "tool": "mcp__bawthub__self_house", "parameters": {"action": "move_in"}, "call_id": "call-1",
        "result": json.dumps({"result": json.dumps(result)}), "is_error": is_error,
    }]
    finalizer.finalize(prepared_messages=[])
    completion = snapshot(protocol, ctx)["completion"]
    assert completion["status"] == status
    assert completion["end_reason"] == ("stop" if status == "completed" else "error")


def test_projection_failure_never_changes_or_republishes_the_committed_candidate(protocol, stream_case):
    ctx, finalizer, project, _ = stream_case
    project.side_effect = ConnectionError("Redis unavailable")
    finalizer.finalize(prepared_messages=[])
    row = read(protocol.engine, ctx.turn_log_id)
    assert row.terminal_protocol_state == "pending" and row.ended_at
    assert snapshot(protocol, ctx)["response_text"] == "final **reply**"
    assert ctx.chunk_queue == [None] and ctx.done_event.is_set()


def test_commit_failure_publishes_no_speculative_success(protocol, stream_case, monkeypatch):
    ctx, finalizer, project, _ = stream_case
    monkeypatch.setattr(protocol, "commit", Mock(side_effect=ConnectionError("DB unavailable")))
    finalizer.finalize(prepared_messages=[])
    assert read(protocol.engine, ctx.turn_log_id).terminal_snapshot_json is None
    project.assert_not_called()
    assert ctx.chunk_queue == [None] and ctx.done_event.is_set()


def test_terminal_preparation_preserves_tool_inputs():
    calls = [{"tool": "Read", "result": "result"}]
    original = deepcopy(calls)
    svc = SimpleNamespace(
        _extract_agent_backend_tool_calls=Mock(return_value=[]),
        _resolve_turn_token_usage=lambda llm, usage: usage,
    )
    llm = SimpleNamespace(adapter=None)
    result = prepare_terminal_content(
        svc, llm, response_text="answer", tool_context="", tool_call_details=calls,
        token_usage={"input_tokens": 4},
    )
    assert result == {"tool_calls": calls, "terminal": {
        "response_text": "answer", "tool_context": "[Read]\nresult", "token_usage": {"input_tokens": 4},
        "advertised_tools": None,
    }}
    assert calls == original


def test_unbound_stream_failure_never_prepares_cached_usage_or_invents_history(protocol, stream_case):
    ctx, finalizer, project, _ = stream_case
    turn = insert_turn(protocol.engine, unbound=True)
    ctx.turn_log_id, ctx.terminal_history_session_id = turn, None
    ctx.terminal_follower = Mock(protocol=protocol, lease=protocol.claim(turn))
    ctx.progress.text = ""
    ctx.progress.terminal_error_text = "session bind failed"
    ctx.svc._resolve_turn_token_usage.side_effect = AssertionError("no cached usage")
    finalizer.finalize(prepared_messages=[])
    frozen = snapshot(protocol, ctx)
    assert frozen["history_disposition"] == "unbound"
    assert frozen["response_text"] == "" and frozen["history_session_id"] is None
    assert frozen["completion"]["error_text"] == "session bind failed"
    project.assert_called_once()
    ctx.svc._resolve_turn_token_usage.assert_not_called()


def test_acknowledged_projection_waits_behind_prior_live_events(monkeypatch):
    async def scenario():
        lock = asyncio.Lock()
        project = AsyncMock(return_value="ACK")
        monkeypatch.setattr(
            "llm_bawt.service.turn_terminal_finalize.project_committed_terminal", project,
        )
        subscriber = SimpleNamespace(_pub_redis=object())
        await lock.acquire()
        # Queue a real contender behind an existing live-event writer.
        started = asyncio.Event()

        async def wait_for_projection():
            started.set()
            return await project_execution_terminal("protocol", "turn", subscriber, publish_lock=lock)

        task = asyncio.create_task(wait_for_projection())
        await started.wait()
        project.assert_not_awaited()
        lock.release()
        assert await task == "ACK"
        project.assert_awaited_once_with("protocol", "turn", subscriber._pub_redis)

    asyncio.run(scenario())


@pytest.mark.parametrize("stopped", [False, True])
def test_a_leased_turn_still_compacts_and_writes_the_debug_log(protocol, stream_case, stopped):
    """TASK-3974: the leased ending skipped everything that follows a saved reply."""
    from llm_bawt.memory.session_compaction import CompactionWindow
    from llm_bawt.service.turn_lifecycle import TurnLifecycleMixin

    ctx, finalizer, project, _ = stream_case
    svc = type("Service", (TurnLifecycleMixin,), {})()
    vars(svc).update(vars(ctx.svc))
    del svc._after_turn_ended  # the real one
    order, tasks, debug = Mock(), [], Mock()
    svc.config = SimpleNamespace(DEBUG_TURN_LOG=True)
    svc.submit_task = lambda task: (order.compacted(), tasks.append(task))
    svc._turn_persistence = lambda turn_id: SimpleNamespace(write_debug_turn=debug)
    project.side_effect = lambda *args, **kwargs: order.saved()
    ctx.svc = svc
    # The loaded pool alone is under the threshold; this reply crosses it.
    ctx.progress.text = "word " * 400
    ctx.llm_bawt.history_manager = SimpleNamespace(
        messages=[], compaction=CompactionWindow(threshold=50, target=10))
    if stopped:
        protocol.interrupt(ctx.turn_log_id, status="aborted", end_reason="aborted",
                           response_text="word " * 300)

    finalizer.finalize(prepared_messages=["sent prompt"])

    assert [call[0] for call in order.method_calls] == ["saved", "compacted"]
    assert tasks[0].payload["session_id"] == ctx.terminal_history_session_id
    logged = debug.call_args.kwargs
    assert logged["prepared_messages"] == ["sent prompt"]
    assert logged["response"] == snapshot(protocol, ctx)["response_text"]


def test_the_ending_records_which_tools_the_turn_was_offered(protocol, stream_case):
    ctx, finalizer, *_ = stream_case
    ctx.llm_bawt.advertised_tools = {"tools": ["search"], "tool_search_lists": []}
    finalizer.finalize(prepared_messages=[])
    payload = json.loads(read(protocol.engine, ctx.turn_log_id).request_json)
    assert payload["advertised_tools"] == {"tools": ["search"], "tool_search_lists": []}


def test_the_bridges_own_cancel_keeps_its_cause(protocol, stream_case):
    """Delivery retry reads this to resend a turn a bridge restart cut off."""
    from agent_bridge.abort_contract import HOST_SHUTDOWN
    from llm_bawt.delivery.retry import restart_abort_cause

    ctx, finalizer, *_ = stream_case
    ctx.progress.cancelled, ctx.progress.abort_cause = True, HOST_SHUTDOWN
    finalizer.finalize(prepared_messages=[])
    row = read(protocol.engine, ctx.turn_log_id)
    assert row.status == "aborted" and restart_abort_cause(row) == HOST_SHUTDOWN
