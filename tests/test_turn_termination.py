"""TASK-952: terminal truth, request targeting, unknown tools and exception safety."""
from __future__ import annotations

import asyncio
import io
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock, AsyncMock

import pytest
from rich.console import Console
from sqlmodel import Session, SQLModel, create_engine

from agent_bridge.tool_results import ToolResultPayload
from llm_bawt.service.tool_call_store import ToolCallRecord, ToolCallResultPayloadRecord, ToolCallStore
from llm_bawt.service.turn_logs import TurnLog, TurnLogStore
from llm_bawt.service.turn_termination import TurnAbortCoordinator, settle_open_turn, turn_payload
from llm_bawt.service.turn_stream_finalize import TurnStreamFinalizer
from llm_bawt.service.routes.turn_logs import _records_to_calls


@pytest.fixture
def store():
    # One shared in-memory DB: storage and Stop now read it from worker threads (TASK-3313).
    from sqlalchemy.pool import StaticPool
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine, tables=[TurnLog.__table__, ToolCallRecord.__table__, ToolCallResultPayloadRecord.__table__])
    store = TurnLogStore.__new__(TurnLogStore)
    store.engine = engine
    store.ttl_hours = None
    with Session(engine) as session:
        session.add(TurnLog(id="turn", bot_id="al", user_id="operator", status="streaming", agent_session_key="al:operator", agent_request_id="req-original"))
        session.add(TurnLog(id="sibling", bot_id="al", user_id="operator", status="streaming"))
        session.add(ToolCallRecord(turn_id="turn", call_id="call", tool_use_id="tool", tool_name="Bash"))
        session.add(ToolCallRecord(turn_id="sibling", call_id="other", tool_name="Bash"))
        session.commit()
    return store


def tool(store, record_id=1):
    with Session(store.engine) as session:
        return session.get(ToolCallRecord, record_id)


@pytest.mark.parametrize("later_status", ["ok", "completed", "error", "streaming", "timeout"])
def test_abort_is_monotonic_and_settles_only_matching_tools(store, later_status):
    coordinator = TurnAbortCoordinator(store)
    assert coordinator.request("turn", source="chat_stop", peer="proxy")
    assert store.get_turn("turn").status == "cancelling"
    assert tool(store).ended_at is None
    store.update_turn(turn_id="turn", status="aborted", end_reason="aborted")
    ended = store.get_turn("turn").ended_at
    store.update_turn(turn_id="turn", status=later_status, end_reason="stop", response_text="partial", request_payload={"messages": []})
    row = store.get_turn("turn")
    assert (row.status, row.end_reason, row.ended_at) == ("aborted", "aborted", ended)
    assert row.response_text == "partial"
    assert json.loads(row.request_json)["abort_request"]["source"] == "chat_stop"
    assert tool(store).ended_at is not None
    assert tool(store).result_text is None and tool(store).is_error is None
    assert _records_to_calls([tool(store)])[0]["status"] == "interrupted"
    assert tool(store, 2).ended_at is None
    assert not coordinator.request("turn", source="bot_list_stop", peer="other")


@pytest.mark.parametrize("request_json", [None, "", "not json", "[1]", "42", '"text"', "null"])
def test_an_unreadable_or_non_object_request_payload_reads_as_empty(request_json):
    """Loopy r2 should-fix: every request_json reader goes through turn_payload."""
    assert turn_payload(request_json) == {}


@pytest.mark.parametrize(("request_json", "warned"), [
    ("not json", True), ("[1]", True), ("null", True), (None, False), ("", False), ('{"a": 1}', False),
])
def test_an_unreadable_request_payload_leaves_a_warning(request_json, warned, caplog):
    """TASK-1259 N2: callers overwrite the row from this dict, so say so."""
    with caplog.at_level("WARNING", logger="llm_bawt.service.turn_termination"):
        turn_payload(request_json)
    assert ("not a JSON object" in caplog.text) is warned


def test_a_turn_with_an_unreadable_request_payload_still_stops_and_settles(store):
    from datetime import datetime, timezone

    with Session(store.engine) as session:
        session.get(TurnLog, "turn").request_json = "not json"
        session.commit()
    assert TurnAbortCoordinator(store).request("turn", source="chat_stop", peer=None)
    assert json.loads(store.get_turn("turn").request_json)["abort_request"]["source"] == "chat_stop"
    with Session(store.engine) as session:
        row = session.get(TurnLog, "turn")
        row.request_json = "[1]"
        assert settle_open_turn(session, row, audit_key="user_stop", audit={"bridge_state": "cancelled"},
                                now=datetime.now(timezone.utc))
        session.commit()
    row = store.get_turn("turn")
    assert (row.status, row.end_reason) == ("aborted", "aborted")
    assert json.loads(row.request_json)["user_stop"]["bridge_state"] == "cancelled"


def test_completed_turn_cannot_be_aborted(store):
    store.update_turn(turn_id="turn", status="ok", end_reason="stop")
    assert not TurnAbortCoordinator(store).request("turn", source="chat_stop", peer=None)
    assert store.get_turn("turn").status == "ok"


def test_late_tool_result_reconciles_without_reopening_or_duplicate(store):
    TurnAbortCoordinator(store).request("turn", source="unknown", peer=None)
    store.update_turn(turn_id="turn", status="aborted", end_reason="aborted")
    calls = ToolCallStore(store.engine)
    record_id, _ = calls.save_result(turn_id="turn", call_id="different-call", tool_use_id="tool", tool_name="Bash", bot_id="al", user_id="operator", payload=ToolResultPayload.from_value("real output"), ended_at=123.0, is_error=False)
    assert record_id == 1
    assert _records_to_calls([tool(store)])[0]["result"] == "real output"
    assert _records_to_calls([tool(store)])[0]["status"] == "completed"
    assert store.get_turn("turn").status == "aborted"
    assert calls.save_start(turn_id="turn", bot_id="al", user_id="operator", call_id="late-start-id", tool_use_id="tool", tool_name="Bash") == record_id
    assert tool(store).result_text == "real output"


def test_late_start_and_legacy_history_remain_terminal(store):
    store.update_turn(turn_id="turn", status="error", end_reason="upstream_error")
    calls = ToolCallStore(store.engine)
    record_id = calls.save_start(turn_id="turn", bot_id="al", user_id="operator", call_id="late", tool_name="Read")
    assert _records_to_calls([tool(store, record_id)])[0]["status"] == "interrupted"
    legacy = ToolCallRecord(tool_name="Bash", result_text=None)
    assert _records_to_calls([legacy], turn_ended_at=store.get_turn("turn").ended_at)[0]["status"] == "interrupted"
    assert legacy.ended_at is None  # projection, no manual data cleanup


def test_abort_is_persisted_before_request_scoped_rpc(store, monkeypatch):
    from agent_bridge.abort_contract import AbortReply, AbortState
    from llm_bawt.service.turn_abort import abort_turn
    from llm_bawt.agent_backends import agent_bridge
    import llm_bawt.bots
    publish = AsyncMock()
    monkeypatch.setattr("llm_bawt.service.turn_abort.publish_abort_snapshot", publish)
    monkeypatch.setattr(llm_bawt.bots, "BotManager", lambda config: SimpleNamespace(get_bot=lambda bot: SimpleNamespace(agent_backend="claude-code")))
    async def send_rpc(method, params, request_id, **kwargs):
        assert store.get_turn("turn").status == "cancelling"
        assert params == {"sessionKey": "al:operator", "requestId": "req-original"}
        store.update_turn(turn_id="turn", status="ok", end_reason="stop", response_text="EOF partial")
        return AbortReply.build(backend="claude-code", boot_id="b", request_id="req-original",
                                state=AbortState.CANCELLED, detail="task_cancelled").to_dict()
    rpc = AsyncMock(side_effect=send_rpc)
    monkeypatch.setattr(agent_bridge, "get_agent_subscriber", lambda: SimpleNamespace(send_rpc=rpc))
    service = SimpleNamespace(_turn_log_store=store, config=None)
    assert asyncio.run(abort_turn(service, store.get_turn("turn"), source="chat_stop", peer="proxy")) == "aborted:cancelled"
    assert store.get_turn("turn").status == "aborted"
    payload = json.loads(store.get_turn("turn").request_json)
    assert payload["abort_request"]["outcome"] == "cancelled" and payload["abort_request"]["actor"] is None
    # The worker's terminal stood; the bridge's answer is still recorded.
    stop = payload["user_stop"]
    assert (stop["bridge_state"], stop["confirmed"], stop["settled"]) == ("cancelled", True, False)
    asyncio.run(abort_turn(service, store.get_turn("turn"), source="unknown", peer=None))
    assert rpc.await_count == 1
    publish.assert_awaited_once()


@pytest.mark.parametrize(("rpc_reply", "bridge_state"), [
    (None, "rpc_unconfirmed"),
    ({"ok": False, "error": "worker did not acknowledge"}, "error"),
])
def test_unconfirmed_abort_still_stops_and_records_it_unconfirmed(store, monkeypatch, rpc_reply, bridge_state):
    """TASK-1232 P4 replaces TASK-1015's 503-and-stay-cancelling for user Stop:
    the row settles aborted/aborted and the audit says the bridge never confirmed."""
    from llm_bawt.service.turn_abort import abort_turn
    from llm_bawt.agent_backends import agent_bridge
    import llm_bawt.bots
    publish = AsyncMock()
    monkeypatch.setattr("llm_bawt.service.turn_abort.publish_abort_snapshot", publish)
    monkeypatch.setattr(llm_bawt.bots, "BotManager", lambda config: SimpleNamespace(get_bot=lambda bot: SimpleNamespace(agent_backend="claude-code")))
    rpc = AsyncMock(side_effect=TimeoutError() if rpc_reply is None else None, return_value=rpc_reply)
    monkeypatch.setattr(agent_bridge, "get_agent_subscriber", lambda: SimpleNamespace(send_rpc=rpc))
    service = SimpleNamespace(_turn_log_store=store, config=None)
    assert asyncio.run(abort_turn(service, store.get_turn("turn"), source="chat_stop", peer=None)) == f"aborted:{bridge_state}"
    row = store.get_turn("turn")
    assert (row.status, row.end_reason) == ("aborted", "aborted") and row.ended_at is not None
    assert tool(store).result_text is None and tool(store).ended_at is not None
    stop = json.loads(row.request_json)["user_stop"]
    assert (stop["bridge_state"], stop["confirmed"]) == (bridge_state, False)
    publish.assert_awaited_once()
    # A retry finds the row settled and sends no second RPC.
    assert asyncio.run(abort_turn(service, store.get_turn("turn"), source="chat_stop", peer=None)) == "already_completed"
    assert rpc.await_count == 1


def finalizer_context(store, monkeypatch, *, partial="partial"):
    svc = SimpleNamespace(config=None, _turn_log_store=store, _resolve_turn_token_usage=lambda *args: {}, _update_turn_log=store.update_turn)
    def persist(**kwargs):
        store.update_turn(turn_id="turn", status=kwargs.get("status", "ok"), end_reason=kwargs.get("end_reason"), response_text=kwargs["response_text"])
    svc._finalize_turn = persist
    ctx = SimpleNamespace(svc=svc, turn_log_id="turn", bridge_reset_action=None, timing_holder=[1., 2.], cancelled_holder=[False], llm_bawt=None, model_failure=None, token_usage_holder=[{}], full_response_holder=[partial], tool_context_holder=[""], tool_call_details_holder=[], user_prompt="test", model_alias="test-model", bot_id="al", user_id="operator", animation_holder=[None], agent_attachments_holder=[], reasoning_holder=[""], assistant_message_id="assistant", question_id_holder=[None], approval_id_holder=[None], approval_persist_failed_holder=[None], tts_scrub=False, tts_scrubber=None, thread_binding={"thread_session_id": "thread"}, loop=None, chunk_queue=[], is_agent_backend=True, done_event=threading.Event())
    monkeypatch.setattr("llm_bawt.service.turn_stream_finalize.put_queue_item_threadsafe", lambda loop, queue, value: queue.append(value))
    return ctx


@pytest.mark.parametrize("partial", [
    "",
    "Partial **answer**.",
    "First **paragraph**.\n\nLast sentence.",
    "First **paragraph**.\n\n",
])
def test_upstream_error_speech_retains_failure_marker_and_offsets(store, monkeypatch, partial):
    from llm_bawt.bots import StreamingTTSScrubber

    ctx = finalizer_context(store, monkeypatch, partial=partial)
    ctx.tts_scrub = True
    ctx.tts_scrubber = StreamingTTSScrubber()
    prefix = ctx.tts_scrubber.feed(partial)
    store.update_turn(
        turn_id="turn", status="error", end_reason="upstream_error",
        error_text="Backend unavailable.",
    )
    events = []
    TurnStreamFinalizer(ctx, publish_event_direct=events.append, enrich_attachment_refs=lambda refs: refs).finalize(prepared_messages=[])
    speech = [event for event in events if event["_type"] == "tts_delta"]
    assert len(speech) == 1
    assert speech[0]["tts_offset"] == len(prefix)
    terminal = events[-1]
    assert terminal["_type"] == "turn_complete" and terminal["status"] == "error"
    text = terminal["tts_text"]
    assert text == prefix + speech[0]["delta"]
    assert text.count("Turn failed") == 1 and "Backend unavailable." in text
    assert "**" not in text
    if partial:
        assert ("Partial answer." if partial.startswith("Partial") else "First paragraph.") in text
    if "Last sentence." in partial:
        assert "Last sentence." in text


@pytest.mark.parametrize("reason", ["question", "approval"])
def test_legacy_textless_deferral_keeps_successful_terminal(store, monkeypatch, reason):
    ctx = finalizer_context(store, monkeypatch, partial="")
    getattr(ctx, f"{reason}_id_holder")[0] = "deferred-id"
    ctx.svc._pending_question_store = SimpleNamespace(get=lambda _: None)
    events = []
    TurnStreamFinalizer(ctx, publish_event_direct=events.append,
                        enrich_attachment_refs=lambda refs: refs).finalize(prepared_messages=[])
    row = store.get_turn("turn")
    assert row.status == "ok" and row.end_reason == reason
    assert events[-1]["status"] == "completed" and events[-1]["end_reason"] == reason
    assert events[-1][f"{reason}_id"] == "deferred-id"


@pytest.mark.parametrize("empty_response", [False, True])
def test_legacy_empty_reply_is_recorded_as_empty_response_not_timeout(store, monkeypatch, empty_response):
    ctx = finalizer_context(store, monkeypatch, partial="")
    ctx.empty_response = empty_response
    events = []
    TurnStreamFinalizer(ctx, publish_event_direct=events.append,
                        enrich_attachment_refs=lambda refs: refs).finalize(prepared_messages=[])
    row = store.get_turn("turn")
    terminal = events[-1]
    if empty_response:
        assert (row.status, row.end_reason) == ("error", "empty_response")
        assert row.error_text == "the model returned an empty reply"
        assert (terminal["status"], terminal["end_reason"]) == ("error", "empty_response")
        assert terminal["error_text"] == "the model returned an empty reply"
    else:
        assert (row.status, row.end_reason) == ("timeout", "error")
        assert (terminal["status"], terminal["end_reason"]) == ("timeout", "error")


@pytest.mark.parametrize("partial", ["", "partial"])
def test_finalizer_race_preserves_partial_and_cancelled_outcome(store, monkeypatch, partial):
    ctx = finalizer_context(store, monkeypatch, partial=partial)
    original = ctx.svc._finalize_turn
    def racing_persist(**kwargs):
        TurnAbortCoordinator(store).request("turn", source="unknown", peer=None)
        original(**kwargs)
    ctx.svc._finalize_turn = racing_persist
    if not partial:
        TurnAbortCoordinator(store).request("turn", source="unknown", peer=None)
    events = []
    TurnStreamFinalizer(ctx, publish_event_direct=events.append, enrich_attachment_refs=lambda refs: refs).finalize(prepared_messages=[])
    assert events[-1]["status"] == "cancelled" and events[-1]["end_reason"] == "aborted"
    assert events[-1]["response_text"] == partial
    assert ctx.chunk_queue == [None] and ctx.done_event.is_set()


def test_persistence_and_diagnostic_failure_still_emits_terminal_and_closes(store, monkeypatch):
    ctx = finalizer_context(store, monkeypatch)
    ctx.svc._finalize_turn = Mock(side_effect=RuntimeError("bad [/]"))
    monkeypatch.setattr("llm_bawt.service.turn_stream_finalize.log.error", Mock(side_effect=RuntimeError("logger failed")))
    events = []
    TurnStreamFinalizer(ctx, publish_event_direct=events.append, enrich_attachment_refs=lambda refs: refs).finalize(prepared_messages=[])
    assert events[-1]["status"] == "error"
    assert tool(store).ended_at is not None
    assert ctx.chunk_queue == [None] and ctx.done_event.is_set()


def test_publish_failure_cannot_orphan_http_stream(store, monkeypatch):
    ctx = finalizer_context(store, monkeypatch)
    with pytest.raises(RuntimeError, match="publish"):
        TurnStreamFinalizer(ctx, publish_event_direct=Mock(side_effect=RuntimeError("publish")), enrich_attachment_refs=lambda refs: refs).finalize(prepared_messages=[])
    assert ctx.chunk_queue == [None] and ctx.done_event.is_set()


def test_approval_failure_is_committed_before_terminal_guard(store, monkeypatch):
    ctx = finalizer_context(store, monkeypatch)
    ctx.approval_persist_failed_holder[0] = {"error": "approval DB unavailable"}
    # Match the real _finalize_turn default: an omitted reason becomes stop.
    ctx.svc._finalize_turn = lambda **kw: store.update_turn(
        turn_id="turn", status=kw.get("status", "ok"),
        end_reason=kw.get("end_reason") or "stop", response_text=kw["response_text"],
    )
    events = []
    TurnStreamFinalizer(ctx, publish_event_direct=events.append, enrich_attachment_refs=lambda refs: refs).finalize(prepared_messages=[])
    assert store.get_turn("turn").end_reason == "approval_persist_failed"
    assert "approval DB unavailable" in store.get_turn("turn").error_text
    assert events[-1]["end_reason"] == "approval_persist_failed"


def test_response_and_error_logging_treat_markup_as_literal(monkeypatch):
    from llm_bawt.service import logging as logging_module
    from rich.logging import RichHandler
    output = io.StringIO()
    console = Console(file=output, color_system=None)
    monkeypatch.setattr(logging_module, "_verbose", True)
    service_log = logging_module.ServiceLogger("task952-test")
    service_log._console = console
    service_log._logger.handlers = [RichHandler(console=console, markup=True)]
    service_log._logger.propagate = False
    service_log.llm_response("[Continuity] [/] Message")
    service_log.error("failure: %s", "[/]")
    assert "[Continuity] [/] Message" in output.getvalue()
    assert "failure: [/]" in output.getvalue()


# TASK-1231B: the bridge's machine cause reaches the turn row, and only there.
def test_host_shutdown_cause_is_stamped_and_read_back_by_the_retry_predicate(store):
    from agent_bridge.abort_contract import HOST_SHUTDOWN
    from llm_bawt.inter_bot_delivery_retry import restart_abort_cause

    store.update_turn(turn_id="turn", status="aborted", end_reason="aborted", abort_cause=HOST_SHUTDOWN)
    row = store.get_turn("turn")
    assert (row.status, row.end_reason) == ("aborted", "aborted")  # A1: the cause never moves end_reason
    assert json.loads(row.request_json)["abort_cause"]["cause"] == HOST_SHUTDOWN
    assert restart_abort_cause(row) == HOST_SHUTDOWN
    # A late write within the same attempt keeps the per-attempt key.
    store.update_turn(turn_id="turn", request_payload={"messages": []})
    assert restart_abort_cause(store.get_turn("turn")) == HOST_SHUTDOWN


def test_user_stop_owns_the_cause_of_a_cancelling_turn(store):
    from agent_bridge.abort_contract import HOST_SHUTDOWN
    from llm_bawt.inter_bot_delivery_retry import restart_abort_cause

    assert TurnAbortCoordinator(store).request("turn", source="chat_stop", peer=None)
    store.update_turn(turn_id="turn", status="aborted", end_reason="aborted", abort_cause=HOST_SHUTDOWN)
    row = store.get_turn("turn")
    assert "abort_cause" not in json.loads(row.request_json)
    assert restart_abort_cause(row) is None


def test_abort_cause_never_rewrites_an_ended_turn(store):
    from agent_bridge.abort_contract import HOST_SHUTDOWN

    store.update_turn(turn_id="turn", status="ok", end_reason="stop")
    store.update_turn(turn_id="turn", status="aborted", end_reason="aborted", abort_cause=HOST_SHUTDOWN)
    row = store.get_turn("turn")
    assert (row.status, row.end_reason) == ("ok", "stop")
    assert "abort_cause" not in json.loads(row.request_json or "{}")


def test_stop_provenance_is_recorded_and_survives_the_settle(store, monkeypatch):
    """TASK-2681: how the Stop was pressed stays on the turn's abort audit."""
    from agent_bridge.abort_contract import AbortReply, AbortState
    from llm_bawt.service.turn_abort import abort_turn
    from llm_bawt.agent_backends import agent_bridge
    import llm_bawt.bots
    monkeypatch.setattr("llm_bawt.service.turn_abort.publish_abort_snapshot", AsyncMock())
    monkeypatch.setattr(llm_bawt.bots, "BotManager", lambda config: SimpleNamespace(get_bot=lambda bot: SimpleNamespace(agent_backend="claude-code")))
    reply = AbortReply.build(backend="claude-code", boot_id="b", request_id="req-original",
                             state=AbortState.CANCELLED, detail="task_cancelled").to_dict()
    monkeypatch.setattr(agent_bridge, "get_agent_subscriber", lambda: SimpleNamespace(send_rpc=AsyncMock(return_value=reply)))
    provenance = {"input": "pointer", "pointer_type": "touch", "chat_open_ms": 1700, "visible_ms": 900, "resumed_ms": 400}
    service = SimpleNamespace(_turn_log_store=store, config=None)
    asyncio.run(abort_turn(service, store.get_turn("turn"), source="chat_stop", peer="proxy", provenance=provenance))
    audit = json.loads(store.get_turn("turn").request_json)["abort_request"]
    assert audit["provenance"] == provenance
    assert audit["outcome"] == "cancelled"


def test_a_stop_without_provenance_keeps_its_old_audit_shape(store):
    assert TurnAbortCoordinator(store).request("turn", source="chat_stop", peer="proxy")
    assert "provenance" not in json.loads(store.get_turn("turn").request_json)["abort_request"]


@pytest.mark.parametrize(("raw", "expected"), [
    (None, None),
    ("touch", None),
    ({"input": "keyboard", "chat_open_ms": 250.7}, {"input": "keyboard", "pointer_type": None, "chat_open_ms": 250, "visible_ms": None, "resumed_ms": None}),
    ({"input": "voice", "pointer_type": "laser", "chat_open_ms": -5, "visible_ms": True, "extra": "x"},
     {"input": "unknown", "pointer_type": None, "chat_open_ms": None, "visible_ms": None, "resumed_ms": None}),
    ({"input": "pointer", "pointer_type": "pen", "visible_ms": 10**15, "resumed_ms": 30}, {"input": "pointer", "pointer_type": "pen", "chat_open_ms": None, "visible_ms": None, "resumed_ms": 30}),
])
def test_stop_provenance_keeps_only_known_values(raw, expected):
    from llm_bawt.service.turn_abort import stop_provenance
    assert stop_provenance(raw) == expected


@pytest.mark.parametrize("provenance", [None, "junk", 7, {"input": "pointer"}])
def test_any_provenance_shape_is_accepted_so_a_stop_never_422s(provenance):
    from llm_bawt.service.routes.chat import ChatAbortRequest
    body = {"turn_id": "turn", "source": "chat_stop"}
    if provenance is not None:
        body["provenance"] = provenance
    assert ChatAbortRequest.model_validate(body).turn_id == "turn"
