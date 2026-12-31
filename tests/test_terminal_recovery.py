"""Fenced recovery composition without inference, live UI or shared services."""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from redis.exceptions import RedisError
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel

from agent_bridge.events import AgentEvent, AgentEventKind
from agent_bridge.run_contract import RunTerminal, TeardownReport
from agent_bridge.terminal_replay import ReplayDisposition, RetainedRun
from llm_bawt.approvals.models import ToolApprovalRequest
from llm_bawt.memory.cut_off_text import STOPPED_NOTE
from llm_bawt.sessions.chat_pending_questions import PendingQuestion
from llm_bawt.sessions.tool_call_store import ToolCallRecord
from llm_bawt.sessions.turn_log_schema import TurnLog
from llm_bawt.service.recovery import run_failure as failure_mod
from llm_bawt.service.model_failure import OFFLINE, ModelFailure
from llm_bawt.service.turn_stream_finalize import turn_failure_suffix
from llm_bawt.service.turn_terminal_evidence import load_recovery_evidence, recovery_candidate
from llm_bawt.service.turn_terminal_observe import RunObservation
from llm_bawt.service.turn_terminal_protocol import FollowerFenceLost, TurnTerminalProtocol
from llm_bawt.service import turn_terminal_recovery as mod
from tests.support.terminal_turns import insert_turn, read


@pytest.fixture
def harness(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine, tables=[TurnLog.__table__, ToolCallRecord.__table__,
                                               PendingQuestion.__table__, ToolApprovalRequest.__table__])
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE sessions (id TEXT PRIMARY KEY, bot_id TEXT, user_id TEXT, status TEXT)"))
    effects = Mock()
    monkeypatch.setattr("llm_bawt.service.turn_terminal_effects.record_terminal_effects", effects)
    monkeypatch.setattr("llm_bawt.service.usage.balance.balance_update_for_turn", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "reconcile_finished_tool_safely", Mock())
    store = SimpleNamespace(engine=engine, _encode_token_usage=lambda usage, model: json.dumps(usage),
                            changed_files_summary=Mock(return_value=[]))
    protocol = TurnTerminalProtocol(store)
    turn = insert_turn(engine, response_text="durable partial", reasoning="durable reasoning",
                       agent_request_id="request", agent_session_key="fixture:user", agent_backend="claude-code")
    terminal = RunTerminal("request", "claude-code", "boot", TeardownReport(exited=True))
    done = AgentEvent("aggregate", "fixture:user", "run", AgentEventKind.ASSISTANT_DONE,
                      "system", text="full answer", token_usage={"output_tokens": 5})
    replay = RetainedRun(ReplayDisposition.COMPLETE, "retained_terminal_run", (done,), terminal)
    observer = AsyncMock(return_value=RunObservation(replay, None))
    monkeypatch.setattr(mod, "observe_bound_run", observer)
    redis = SimpleNamespace(hgetall=AsyncMock(return_value={}))
    subscriber = SimpleNamespace(_redis=redis, _pub_redis=object())
    projection = AsyncMock()
    monkeypatch.setattr(mod, "project_committed_terminal", projection)
    abort = AsyncMock(return_value=None)
    status = AsyncMock(return_value=None)
    monkeypatch.setattr(mod, "BridgeRunProbe", lambda factory, **kwargs: SimpleNamespace(abort=abort, status=status))
    monkeypatch.setattr(mod.TurnExecution, "record_exit", Mock(return_value=True))
    yield SimpleNamespace(engine=engine, protocol=protocol, turn=turn, observer=observer, redis=redis,
                          subscriber=subscriber, projection=projection, abort=abort, terminal=terminal,
                          effects=effects, done=done, status=status)
    engine.dispose()


def run(h):
    return asyncio.run(mod.recover_terminal_turn(h.protocol, h.turn, h.subscriber))


def test_complete_recovery_commits_before_projection_without_rerunning_effects(harness):
    h = harness
    async def project(*args, **kwargs):
        row = read(h.engine, h.turn)
        assert row.terminal_protocol_state == "pending"
        assert json.loads(row.terminal_snapshot_json)["response_text"] == "full answer"
    h.projection.side_effect = project
    result = run(h)
    assert result.won and result.snapshot["completion"]["status"] == "completed"
    assert result.snapshot["completion"]["token_usage"] == {"output_tokens": 5}
    h.abort.assert_not_awaited()
    h.effects.assert_called_once()
    h.projection.assert_awaited_once()


def test_missing_stream_requires_bounded_abort_and_preserves_durable_partial(harness):
    h = harness
    h.observer.return_value = RunObservation(RetainedRun(ReplayDisposition.MISSING, "run_stream_missing"),
                                             "run_stream_missing")
    result = run(h)
    h.abort.assert_awaited_once_with(backend="claude-code", session_key="fixture:user", request_id="request")
    assert result.snapshot["response_text"] == "durable partial"
    assert result.snapshot["reasoning"] == "durable reasoning"
    assert result.snapshot["completion"]["status"] == "error"
    payload = json.loads(read(h.engine, h.turn).request_json)
    assert payload["recovery"]["execution_exit_confirmed"] is False
    assert "run_stream_missing" in result.snapshot["completion"]["error_text"]


def test_retained_exit_proof_avoids_abort_but_never_promotes_missing_text(harness):
    h = harness
    h.observer.return_value = RunObservation(None, "run_stream_missing")
    h.redis.hgetall.return_value = h.terminal.to_fields()
    result = run(h)
    h.abort.assert_not_awaited()
    assert result.snapshot["completion"]["status"] == "error"
    assert result.snapshot["response_text"] == "durable partial"


def test_foreign_terminal_record_is_not_exit_evidence(harness):
    h = harness
    h.observer.return_value = RunObservation(None, "run_stream_missing")
    h.redis.hgetall.return_value = RunTerminal("foreign", "claude-code", "boot", TeardownReport(exited=True)).to_fields()
    run(h)
    h.abort.assert_awaited_once()


def test_complete_retention_without_aggregate_falls_back_not_delta_success(harness):
    h = harness
    h.observer.return_value = RunObservation(RetainedRun(ReplayDisposition.COMPLETE, "complete", (), h.terminal), None)
    result = run(h)
    assert result.snapshot["response_text"] == "durable partial"
    assert result.snapshot["completion"]["status"] == "error"
    assert "aggregate_unavailable" in result.snapshot["completion"]["error_text"]


def test_stop_during_observation_keeps_winner_and_denies_recovery_commit(harness):
    h = harness
    async def stop(*args, **kwargs):
        h.protocol.interrupt(h.turn, status="aborted", end_reason="aborted")
        return RunObservation(None, "run_stream_missing")
    h.observer.side_effect = stop
    with pytest.raises(FollowerFenceLost):
        run(h)
    assert read(h.engine, h.turn).status == "aborted"
    h.effects.assert_called_once()
    h.projection.assert_not_awaited()  # next projection pass owns that winner


def test_committed_retry_only_projects_and_never_observes(harness):
    h = harness
    h.protocol.interrupt(h.turn, status="error", end_reason="error")
    run(h)
    h.observer.assert_not_awaited()
    h.abort.assert_not_awaited()
    h.projection.assert_awaited_once()
    h.effects.assert_called_once()


def test_healthy_owner_is_not_stolen(harness):
    h = harness
    lease = h.protocol.claim(h.turn)
    run(h)
    assert read(h.engine, h.turn).follower_owner == lease.token
    h.observer.assert_not_awaited()
    h.effects.assert_not_called()


def test_cancelled_aggregate_persists_restart_cause(harness):
    h = harness
    h.done.raw = {"end_reason": "aborted", "abort_cause": "host_shutdown"}
    result = run(h)
    assert result.snapshot["completion"]["status"] == "cancelled"
    assert json.loads(read(h.engine, h.turn).request_json)["abort_cause"]["cause"] == "host_shutdown"


def test_unbound_loss_has_no_history_content_or_bridge_observation(harness):
    h = harness
    h.turn = insert_turn(h.engine, unbound=True)
    result = run(h)
    assert result.snapshot["history_disposition"] == "unbound"
    assert result.snapshot["response_text"] == ""
    h.observer.assert_not_awaited()
    h.abort.assert_not_awaited()


@pytest.mark.parametrize("reason", ["recovery_run_not_terminal", "recovery_observation_timeout"])
@pytest.mark.parametrize("state", ["running", "queued", "preflight"])
def test_pending_but_confirmed_live_run_is_left_for_next_pass(harness, state, reason):
    h = harness
    pending = RetainedRun(ReplayDisposition.PENDING, "pending") if reason == "recovery_run_not_terminal" else None
    h.observer.return_value = RunObservation(pending, reason)
    h.status.return_value = SimpleNamespace(request_id="request", backend="claude-code",
        boot_id="boot", state=SimpleNamespace(value=state))
    assert run(h) is None
    row = read(h.engine, h.turn)
    assert row.ended_at is None and row.terminal_snapshot_json is None
    h.abort.assert_not_awaited()
    h.projection.assert_not_awaited()
    h.effects.assert_not_called()


def test_pending_without_positive_liveness_uses_bounded_fallback(harness):
    h = harness
    h.observer.return_value = RunObservation(RetainedRun(ReplayDisposition.PENDING, "pending"),
                                             "recovery_run_not_terminal")
    result = run(h)
    h.status.assert_awaited_once()
    h.abort.assert_awaited_once()
    assert result.snapshot["completion"]["status"] == "error"


def test_durable_tool_result_is_recovered_into_snapshot(harness):
    h = harness
    row = read(h.engine, h.turn)
    with Session(h.engine) as session:
        session.add(ToolCallRecord(turn_id=h.turn, bot_id=row.bot_id, user_id=row.user_id,
                                   call_id="call", tool_name="Read", result_text="durable result", result_complete=True))
        session.commit()
    result = run(h)
    assert result.snapshot["tool_context"] == "[Read]\ndurable result"


def test_missing_interaction_receipt_does_not_replay_it(harness):
    h = harness
    interaction = AgentEvent("ask", "fixture:user", "run", AgentEventKind.AWAIT_TOOL_RESULT,
                             "system", tool_use_id="missing")
    h.observer.return_value = RunObservation(RetainedRun(ReplayDisposition.COMPLETE, "complete",
        (interaction, h.done), h.terminal), None)
    result = run(h)
    assert result.snapshot["completion"]["status"] == "error"
    assert "interaction_receipt_missing" in result.snapshot["completion"]["error_text"]


def test_evidence_loader_rejects_expired_owner(harness):
    h = harness
    lease = h.protocol.claim(h.turn)
    from tests.support.terminal_turns import expire
    expire(h.engine, h.turn)
    with pytest.raises(FollowerFenceLost):
        load_recovery_evidence(h.protocol, lease)


def test_candidate_without_replay_never_discards_persisted_partial(harness):
    h = harness
    lease = h.protocol.claim(h.turn)
    evidence = load_recovery_evidence(h.protocol, lease)
    candidate = recovery_candidate(evidence, None, incomplete_reason="transport_unavailable")
    assert candidate["response_text"] == "durable partial"
    assert candidate["status"] == "error" and candidate["end_reason"] == "error"


def test_live_run_is_released_for_the_very_next_pass(harness):
    h = harness

    async def observe(*args, confirmed_live, **kwargs):
        assert await confirmed_live()
        return RunObservation(RetainedRun(ReplayDisposition.PENDING, "pending"), "recovery_run_live")

    h.observer.side_effect = observe
    h.status.return_value = SimpleNamespace(request_id="request", backend="claude-code",
        boot_id="boot", state=SimpleNamespace(value="running"))
    assert run(h) is None
    h.status.assert_awaited_once()
    h.abort.assert_not_awaited()
    assert h.turn in h.protocol.recoverable_ids()


NOTED = f"durable partial\n\n{STOPPED_NOTE}"


def response(usage_state):
    return AgentEvent(f"r-{usage_state}", "fixture:user", "run", AgentEventKind.LLM_RESPONSE, "system",
                      raw={"response_id": "r", "usage_state": usage_state})


@pytest.fixture
def lost(harness, monkeypatch):
    """``lost(events)``: the text the person is left with after a run that never finished its turn."""
    def go(events, *, terminal=None, stop="not_found", reread=None):
        disposition = ReplayDisposition.COMPLETE if terminal else ReplayDisposition.PENDING
        replay = RetainedRun(disposition, "fixture", tuple(events), terminal)
        harness.observer.return_value = RunObservation(
            replay, None if terminal else "recovery_run_not_terminal")
        harness.abort.return_value = stop and SimpleNamespace(state=SimpleNamespace(value=stop))
        monkeypatch.setattr(mod, "read_retained_run", AsyncMock(
            **({"side_effect": reread} if isinstance(reread, Exception) else {"return_value": reread or replay})))
        result = run(harness)
        assert result.snapshot["completion"]["status"] == "error"
        assert read(harness.engine, harness.turn).response_text == result.snapshot["response_text"]
        return result.snapshot["response_text"]
    return go


@pytest.mark.parametrize("stop", ["cancelled", "not_found", "tombstoned"])
def test_a_reply_cut_off_partway_says_so_and_is_saved_that_way(harness, lost, stop):
    assert lost([response("initial")], stop=stop) == NOTED
    # Delivery retry reads this prefix.
    assert read(harness.engine, harness.turn).error_text.startswith("Incomplete turn recovery: ")


def test_a_run_that_failed_before_its_answer_was_whole_says_so(harness, lost):
    assert lost([response("initial")], terminal=harness.terminal) == NOTED


def test_a_reply_that_finished_before_its_run_failed_gets_no_note(harness, lost):
    assert lost([response("initial"), response("final")], terminal=harness.terminal) == "durable partial"


@pytest.mark.parametrize("stop", ["error", None])
def test_a_run_that_may_still_be_going_gets_no_note(lost, stop):
    assert lost([response("initial")], stop=stop) == "durable partial"


@pytest.mark.parametrize("reread", [
    RedisError("gone"), TimeoutError(), RetainedRun(ReplayDisposition.LIMIT, "run_stream_payload_limit"),
    RetainedRun(ReplayDisposition.PENDING, "finished during the stop", (response("initial"), response("final"))),
])
def test_a_run_that_cannot_be_read_as_cut_off_after_the_stop_gets_no_note(lost, reread):
    assert lost([response("initial")], reread=reread) == "durable partial"


@pytest.mark.parametrize("text", ["", " \n"])
def test_a_reply_cut_off_before_any_text_is_saved_as_the_note(harness, lost, text):
    with harness.engine.begin() as conn:
        conn.execute(TurnLog.__table__.update().values(response_text=text))
    assert lost([response("initial")]) == STOPPED_NOTE

@pytest.mark.parametrize("reasoning, author", [(None, "bawthub"), ("durable reasoning", None)])
def test_the_note_alone_is_bawthubs_and_a_turn_with_the_bots_thoughts_is_the_bots(harness, lost, reasoning, author):
    """TASK-4791."""
    with harness.engine.begin() as conn:
        conn.execute(TurnLog.__table__.update().values(response_text="", reasoning=reasoning))
    lost([response("initial")])
    completion = json.loads(read(harness.engine, harness.turn).terminal_snapshot_json)["completion"]
    assert (completion.get("assistant_author") or {}).get("entity_id") == author


def test_a_finished_reply_that_said_nothing_gets_no_note(harness, lost):
    with harness.engine.begin() as conn:
        conn.execute(TurnLog.__table__.update().values(response_text=""))
    assert lost([response("initial"), response("final")]) == ""


RUN_ERROR = "HTTP 500: API Error: 500 Proxy retry budget exhausted."
FAILURE = ModelFailure(OFFLINE, "Rook's model isn't answering. Start it.")


@pytest.fixture
def failed(harness, lost, monkeypatch):
    """``failed(events, saved)``: what is left of a turn whose run then reported an error."""
    explain = Mock(return_value=FAILURE)
    monkeypatch.setattr(failure_mod, "explain_recovered", explain)

    def go(events=(), saved="durable partial", raw=None):
        with harness.engine.begin() as conn:
            conn.execute(TurnLog.__table__.update().values(response_text=saved, reasoning=None))
        error = AgentEvent("e", "fixture:user", "run", AgentEventKind.ERROR, "system", text=RUN_ERROR, raw=raw or {})
        return lost([*events, error], terminal=harness.terminal)
    go.explain = explain
    return go


def author(h):
    completion = json.loads(read(h.engine, h.turn).terminal_snapshot_json)["completion"]
    return (completion.get("assistant_author") or {}).get("entity_id")


@pytest.mark.parametrize("saved, by", [("", "bawthub"), ("durable partial", None)])
@pytest.mark.parametrize("events", [(), (response("initial"),)])
def test_a_run_that_failed_shows_the_message_the_live_turn_would_have(harness, failed, events, saved, by):
    """TASK-4877."""
    assert failed(events, saved) == saved + turn_failure_suffix(saved, None, FAILURE)
    row = read(harness.engine, harness.turn)
    assert (row.error_text, row.end_reason) == (f"claude-code error: {RUN_ERROR}", "upstream_error")
    assert author(harness) == by


def test_a_failed_run_with_no_known_cause_shows_its_error(failed):
    failed.explain.return_value = None
    assert failed(saved="") == turn_failure_suffix("", f"claude-code error: {RUN_ERROR}")


def test_a_reply_that_finished_before_its_run_reported_an_error_gets_no_note(failed):
    whole = [response("initial"), response("final")]
    assert failed(whole) == "durable partial"
    assert failed.explain.called


def test_an_empty_answer_with_an_error_still_says_so(harness, failed):
    done = replace(harness.done, text="")
    assert failed([done], saved="") == turn_failure_suffix("", None, FAILURE)


def test_a_failed_turn_knows_its_tool_was_running_and_keeps_its_code(harness, failed):
    record = harness.protocol.turn_store.set_error_code = Mock()
    tool = AgentEvent("t", "fixture:user", "run", AgentEventKind.TOOL_START, "system", tool_name="Bash", tool_use_id="u")
    failed([tool], raw={"error_code": "sample_code"})
    assert failed.explain.call_args.kwargs == {"tool_running": True, "compacting": False}
    record.assert_called_once_with(harness.turn, "sample_code")


def test_a_stopped_turn_gets_no_failure_message(harness, monkeypatch):
    explain = Mock(return_value=FAILURE)
    monkeypatch.setattr(failure_mod, "explain_recovered", explain)
    with harness.engine.begin() as conn:
        conn.execute(TurnLog.__table__.update().values(status="cancelling"))
    error = AgentEvent("e", "fixture:user", "run", AgentEventKind.ERROR, "system", text=RUN_ERROR)
    harness.observer.return_value = RunObservation(
        RetainedRun(ReplayDisposition.COMPLETE, "fixture", (error,), harness.terminal), None)
    monkeypatch.setattr(mod, "read_retained_run", AsyncMock(
        return_value=harness.observer.return_value.replay))
    result = run(harness)
    assert result.snapshot["response_text"] == "durable partial"
    assert result.snapshot["completion"]["status"] == "cancelled"
    explain.assert_not_called()


@pytest.mark.parametrize("waiting", ["question", "approval"])
def test_a_failed_turn_waiting_on_the_person_gets_no_message(harness, waiting):
    evidence = replace(load_recovery_evidence(harness.protocol, harness.protocol.claim(harness.turn)),
                       **{f"{waiting}s": (Mock(),)})
    failure = failure_mod.RunFailure("claude-code error: x", None, FAILURE, False)
    assert recovery_candidate(evidence, None, incomplete_reason="x", failed=failure)["response_text"] == "durable partial"


@pytest.mark.parametrize("waiting", ["question", "approval"])
def test_a_turn_waiting_on_the_person_gets_no_note(harness, waiting):
    evidence = replace(load_recovery_evidence(harness.protocol, harness.protocol.claim(harness.turn)),
                       **{f"{waiting}s": (Mock(),)})
    candidate = recovery_candidate(evidence, None, incomplete_reason="x", cut_off=True)
    assert candidate["response_text"] == "durable partial"


@pytest.mark.parametrize("state", ["started", "unstarted"])
def test_a_turn_this_app_generated_itself_gets_no_note(harness, state):
    # Its whole reply can be saved before its ending is, so a crash proves nothing.
    h = harness
    h.turn = insert_turn(h.engine, response_text="durable partial", request_json=json.dumps(
        {"in_process_run": {"state": state}}))
    assert run(h).snapshot["response_text"] == "durable partial"
