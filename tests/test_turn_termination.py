"""TASK-952: terminal truth, request targeting, unknown tools and exception safety."""
from __future__ import annotations

import asyncio
import io
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from rich.console import Console
from sqlmodel import Session, SQLModel, create_engine

from agent_bridge.tool_results import ToolResultPayload
from llm_bawt.sessions.tool_call_store import ToolCallRecord, ToolCallResultPayloadRecord, ToolCallStore
from llm_bawt.service.turn_logs import TurnLog, TurnLogStore
from llm_bawt.service.turn_terminal_follower import TerminalFollower
from llm_bawt.service.turn_terminal_protocol import FollowerLease, TurnTerminalProtocol
from llm_bawt.service.turn_termination import TurnAbortCoordinator, turn_payload
from llm_bawt.service.routes.turn_logs import _records_to_calls
from tests.test_turn_terminal_protocol import end_turn, insert_turn
from tests.service_stub import ServiceStub


@pytest.fixture
def store():
    # One shared in-memory DB: storage and Stop now read it from worker threads (TASK-3313).
    from sqlalchemy.pool import StaticPool
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine, tables=[TurnLog.__table__, ToolCallRecord.__table__, ToolCallResultPayloadRecord.__table__])
    store = TurnLogStore.__new__(TurnLogStore)
    store.engine = engine
    store.ttl_hours = None
    insert_turn(engine, id="turn", bot_id="al", user_id="operator",
                agent_session_key="al:operator", agent_request_id="req-original")
    insert_turn(engine, id="sibling", bot_id="al", user_id="operator")
    with Session(engine) as session:
        session.add(ToolCallRecord(turn_id="turn", call_id="call", tool_use_id="tool", tool_name="Bash"))
        session.add(ToolCallRecord(turn_id="sibling", call_id="other", tool_name="Bash"))
        session.commit()
    return store


def tool(store, record_id=1):
    with Session(store.engine) as session:
        return session.get(ToolCallRecord, record_id)


@pytest.mark.parametrize("later_status", ["ok", "completed", "error", "timeout"])
def test_abort_is_monotonic_and_settles_only_matching_tools(store, later_status):
    coordinator = TurnAbortCoordinator(store)
    assert coordinator.request("turn", source="chat_stop", peer="proxy")
    assert store.get_turn("turn").status == "cancelling"
    assert tool(store).ended_at is None
    # Whatever the worker had to say, a pressed Stop owns the outcome.
    assert end_turn(store, "turn", status=later_status, response_text="partial")
    ended = store.get_turn("turn").ended_at
    assert not end_turn(store, "turn", status=later_status, response_text="late")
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
    with Session(store.engine) as session:
        session.get(TurnLog, "turn").request_json = "not json"
        session.commit()
    assert TurnAbortCoordinator(store).request("turn", source="chat_stop", peer=None)
    assert json.loads(store.get_turn("turn").request_json)["abort_request"]["source"] == "chat_stop"
    with Session(store.engine) as session:
        session.get(TurnLog, "turn").request_json = "[1]"
        session.commit()
    assert TurnAbortCoordinator(store).settle("turn", {"bridge_state": "cancelled"})
    row = store.get_turn("turn")
    assert (row.status, row.end_reason) == ("aborted", "aborted")
    assert json.loads(row.request_json)["user_stop"]["bridge_state"] == "cancelled"


def test_completed_turn_cannot_be_aborted(store):
    end_turn(store, "turn")
    assert not TurnAbortCoordinator(store).request("turn", source="chat_stop", peer=None)
    assert store.get_turn("turn").status == "ok"


def test_late_tool_result_reconciles_without_reopening_or_duplicate(store):
    TurnAbortCoordinator(store).request("turn", source="unknown", peer=None)
    end_turn(store, "turn", status="aborted", end_reason="aborted")
    calls = ToolCallStore(store.engine)
    record_id, _ = calls.save_result(turn_id="turn", call_id="different-call", tool_use_id="tool", tool_name="Bash", bot_id="al", user_id="operator", payload=ToolResultPayload.from_value("real output"), ended_at=123.0, is_error=False)
    assert record_id == 1
    assert _records_to_calls([tool(store)])[0]["result"] == "real output"
    assert _records_to_calls([tool(store)])[0]["status"] == "completed"
    assert store.get_turn("turn").status == "aborted"
    assert calls.save_start(turn_id="turn", bot_id="al", user_id="operator", call_id="late-start-id", tool_use_id="tool", tool_name="Bash") == record_id
    assert tool(store).result_text == "real output"


def test_late_start_and_legacy_history_remain_terminal(store):
    end_turn(store, "turn", status="error", end_reason="upstream_error")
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
        end_turn(store, "turn", response_text="EOF partial")
        return AbortReply.build(backend="claude-code", boot_id="b", request_id="req-original",
                                state=AbortState.CANCELLED, detail="task_cancelled").to_dict()
    rpc = AsyncMock(side_effect=send_rpc)
    monkeypatch.setattr(agent_bridge, "get_agent_subscriber", lambda: SimpleNamespace(send_rpc=rpc))
    service = ServiceStub(_turn_log_store=store, config=None)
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
    service = ServiceStub(_turn_log_store=store, config=None)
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
    svc = ServiceStub(config=None, _turn_log_store=store, _resolve_turn_token_usage=lambda *args: {},
                          _extract_agent_backend_tool_calls=lambda **kwargs: [],
                          _after_turn_ended=lambda **kwargs: None)
    ctx = SimpleNamespace(svc=svc, turn_log_id="turn", bridge_reset_action=None, timing_holder=[1., 2.], cancelled_holder=[False], llm_bawt=None, model_failure=None, token_usage_holder=[{}], full_response_holder=[partial], tool_context_holder=[""], tool_call_details_holder=[], user_prompt="test", model_alias="test-model", bot_id="al", user_id="operator", animation_holder=[None], agent_attachments_holder=[], reasoning_holder=[""], assistant_message_id="assistant", question_id_holder=[None], approval_id_holder=[None], approval_persist_failed_holder=[None], tts_scrub=False, tts_scrubber=None, thread_binding={"thread_session_id": "thread"}, loop=None, chunk_queue=[], is_agent_backend=True, done_event=threading.Event())
    monkeypatch.setattr("llm_bawt.service.turn_stream_finalize.put_queue_item_threadsafe", lambda loop, queue, value: queue.append(value))
    return ctx


def lease_worker(ctx, store, owner, monkeypatch, publish):
    """Give *ctx* the lease its admission would hold, and publish each ending it wins to *publish*."""
    row = store.get_turn(owner.turn_id)
    ctx.terminal_follower = TerminalFollower(
        TurnTerminalProtocol(store),
        FollowerLease(row.id, row.follower_owner, row.follower_lease_until, row.assistant_message_id), owner)
    ctx.terminal_history_session_id = row.history_session_id

    def project(protocol, turn_id, subscriber, loop, *, publish_lock=None):
        snapshot = json.loads(store.get_turn(turn_id).terminal_snapshot_json)
        if snapshot["tts_tail"]:
            publish(snapshot["tts_tail"])
        publish(snapshot["completion"])

    monkeypatch.setattr(
        "llm_bawt.service.turn_terminal_finalize.project_execution_terminal_from_worker", project)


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


def test_user_stop_owns_the_cause_of_a_cancelling_turn(store):
    from agent_bridge.abort_contract import HOST_SHUTDOWN
    from llm_bawt.delivery.retry import restart_abort_cause

    assert TurnAbortCoordinator(store).request("turn", source="chat_stop", peer=None)
    end_turn(store, "turn", status="aborted", end_reason="aborted", abort_cause=HOST_SHUTDOWN)
    row = store.get_turn("turn")
    assert "abort_cause" not in json.loads(row.request_json)
    assert restart_abort_cause(row) is None


def test_abort_cause_never_rewrites_an_ended_turn(store):
    from agent_bridge.abort_contract import HOST_SHUTDOWN

    end_turn(store, "turn")
    end_turn(store, "turn", status="aborted", end_reason="aborted", abort_cause=HOST_SHUTDOWN)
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
    service = ServiceStub(_turn_log_store=store, config=None)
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
