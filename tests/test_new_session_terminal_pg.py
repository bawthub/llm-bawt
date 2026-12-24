"""Resets end through the one terminal path: frozen reply, projection, then receipt."""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy import text

from agent_bridge.events import AgentEvent, AgentEventKind
from agent_bridge.run_contract import RunTerminal, TeardownReport
from agent_bridge.terminal_replay import ReplayDisposition, RetainedRun
from llm_bawt.memory.heard_cut import INTERRUPTION_MARK
from llm_bawt.memory.session_reset_lineage import SessionResetLineage
from llm_bawt.service import turn_terminal_recovery as recovery
from llm_bawt.service.session_lifecycle.receipt import (
    NewSessionReceipt, RESET_CONFIRMATION, ReceiptPending,
)
from llm_bawt.service.session_lifecycle.recovery import NewSessionRecovery
from llm_bawt.service.turn_log_schema import TurnLog
from llm_bawt.service.turn_terminal_observe import RunObservation
from llm_bawt.service.turn_terminal_protocol import TurnTerminalProtocol, protocol_insert_fields
from tests.test_new_session_typed_pg import _admit, _dispatcher
from tests.test_turn_terminal_protocol import expire, read

pytest_plugins = ["tests.session_lifecycle_pg_fixtures"]
pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def running(rig, monkeypatch):
    """A typed /new its bridge has finished while the app's worker was lost."""
    from llm_bawt.approval_models import ToolApprovalRequest
    from llm_bawt.service.chat_pending_questions import PendingQuestion
    from llm_bawt.service.run_accepts import ensure_accept_schema
    from llm_bawt.service.turn_logs import TurnLogStore

    PendingQuestion.__table__.create(rig.engine, checkfirst=True)
    ToolApprovalRequest.__table__.create(rig.engine, checkfirst=True)
    ensure_accept_schema(rig.engine)
    deliveries, record = _admit(rig)
    claim = deliveries.claim_next(rig.bot, claim_owner="fixture", steer_capable=False)
    assert claim is not None and claim.id == record.id
    assert deliveries.mark_transport_accepted(claim.id, claim.claim_token)
    payload = deliveries.payload(claim.id)
    successor = SessionResetLineage.delivery_successor_id(claim.id)
    request_id = payload["inter_bot_bridge_request_id"]
    with rig.engine.begin() as conn:
        SessionResetLineage.rotate(
            None, connection=conn, bot_id=rig.bot, user_id=rig.user,
            new_id=successor, idempotency_key=claim.id, accept_pointer=True,
            working_memory_mode="pinned",
        )
        conn.execute(text("""
            INSERT INTO messages (bot_id, id, role, content, timestamp, session_id,
                                  author_entity_type, author_entity_id)
            VALUES (:bot, :id, 'user', '/new', 2, :session, 'user', :user)
        """), {"bot": rig.bot, "id": claim.user_message_id, "session": successor, "user": rig.user})
        conn.execute(TurnLog.__table__.update().where(TurnLog.id == claim.turn_id).values(
            **protocol_insert_fields(connection=conn, assistant_message_id=payload["assistant_message_id"],
                                     history_session_id=successor),
            status="streaming", trigger_message_id=claim.user_message_id, response_text="bridge prose",
            agent_request_id=request_id, agent_session_key=f"{rig.bot}:{rig.user}",
            agent_backend="claude-code",
        ))
    expire(rig.engine, claim.turn_id)
    done = AgentEvent(
        uuid.uuid4().hex, f"{rig.bot}:{rig.user}", request_id, AgentEventKind.ASSISTANT_DONE, "system",
        text="bridge prose", provider="claude-code", trigger_message_id=claim.user_message_id,
        raw={"new_session_ack": {"thread_session_id": successor, "clean_start": True,
                                 "provider_session_id": None}},
    )
    replay = RetainedRun(ReplayDisposition.COMPLETE, "retained_terminal_run", (done,), RunTerminal(
        request_id, "claude-code", "boot", TeardownReport(exited=True)))
    monkeypatch.setattr(recovery, "observe_bound_run", AsyncMock(return_value=RunObservation(replay, None)))
    monkeypatch.setattr("llm_bawt.service.turn_terminal_effects.record_terminal_effects", Mock())
    protocol = TurnTerminalProtocol(TurnLogStore(rig.config))
    subscriber = SimpleNamespace(_redis=SimpleNamespace(hgetall=AsyncMock(return_value={})), _pub_redis=None)

    def commit(*, project):
        """One recovery pass; without Redis it stops right after saving history."""
        with monkeypatch.context() as patch:
            if not project:
                patch.setattr(recovery, "project_committed_terminal", AsyncMock())
                asyncio.run(recovery.recover_terminal_turn(protocol, claim.turn_id, subscriber))
            else:
                with pytest.raises(RuntimeError, match="requires the service Redis publisher"):
                    asyncio.run(recovery.recover_terminal_turn(protocol, claim.turn_id, subscriber))

    return SimpleNamespace(rig=rig, deliveries=deliveries, claim=claim, payload=payload,
                           successor=successor, commit=commit, event=done)


def test_recovery_records_the_ack_and_commits_the_app_confirmation(running):
    state = running
    state.commit(project=False)
    row = read(state.rig.engine, state.claim.turn_id)
    assert row.status == "ok" and row.error_text is None
    assert json.loads(row.terminal_snapshot_json)["response_text"] == RESET_CONFIRMATION
    metadata = state.deliveries.get(state.claim.id).metadata
    assert metadata["new_session_provider_ack"]["thread_session_id"] == state.successor


def test_a_receipt_waits_for_the_committed_reply_to_reach_history(running):
    state = running
    state.commit(project=False)
    delivered = state.deliveries.mark_delivered(
        state.claim.id, state.claim.claim_token, response_model="fixture", response_chars=1)
    with pytest.raises(ReceiptPending):
        NewSessionReceipt.ensure(state.rig.engine, delivered, NewSessionReceipt.typed_intent(delivered))
    dispatcher = _dispatcher(state.deliveries)
    asyncio.run(dispatcher._finish_delivered(delivered))
    dispatcher._emit.assert_not_awaited()
    assert NewSessionReceipt.reconcile_typed(state.rig.engine) == []
    assert state.deliveries.get(state.claim.id).status == "DELIVERED"

    expire(state.rig.engine, state.claim.turn_id)
    state.commit(project=True)
    settled = NewSessionReceipt.reconcile_typed(state.rig.engine)
    assert [(row.id, row.status) for row in settled] == [(state.claim.id, "DELIVERED")]
    receipt = settled[0].metadata["new_session_receipt"]
    assert receipt["message_id"] == state.payload["assistant_message_id"]
    assert receipt["content"] == RESET_CONFIRMATION


def test_a_lost_dispatch_leaves_an_open_reset_to_its_terminal_owner(running):
    state = running
    with state.rig.engine.begin() as conn:
        kept = NewSessionRecovery.mark_ambiguous(
            conn, delivery_id=state.claim.id, claim_token=state.claim.claim_token, reason="app stopped")
    assert kept.status == "DISPATCHING" and kept.claim_token == state.claim.claim_token
    assert "new_session_ambiguous" not in kept.metadata
    assert state.deliveries.recover_expired() == []

    state.commit(project=True)
    recovered = state.deliveries.recover_expired()
    assert [(row.id, row.status) for row in recovered] == [(state.claim.id, "DELIVERED")]
    settled = NewSessionReceipt.reconcile_typed(state.rig.engine)
    assert settled[0].status == "DELIVERED" and settled[0].metadata["new_session_receipt"]


@pytest.mark.parametrize("ended_ok", [True, False])
def test_an_ended_reset_under_a_dead_dispatcher_settles_without_the_lease(running, ended_ok):
    state = running
    state.commit(project=True)
    if not ended_ok:
        with state.rig.engine.begin() as conn:
            conn.execute(text("UPDATE turn_logs SET status='error', error_text='lost' WHERE id=:id"),
                         {"id": state.claim.turn_id})
    recovered = state.deliveries.recover_expired(live_owner="another-process")
    assert [(row.id, row.status) for row in recovered] == [
        (state.claim.id, "DELIVERED" if ended_ok else "FAILED")]
    assert state.deliveries.claim_next(state.rig.bot, claim_owner="retry", steer_capable=False) is None


@pytest.mark.parametrize("stored, outcome", [
    ("bridge prose", "FAILED"),
    (f"{RESET_CONFIRMATION.split()[0]} {INTERRUPTION_MARK}", "DELIVERED"),
])
def test_only_the_confirmation_or_a_heard_cut_of_it_is_a_receipt(running, stored, outcome):
    state = running
    state.commit(project=True)
    with state.rig.engine.begin() as conn:
        conn.execute(text("UPDATE messages SET content=:content WHERE bot_id=:bot AND id=:id"),
                     {"content": stored, "bot": state.rig.bot,
                      "id": state.payload["assistant_message_id"]})
    delivered = state.deliveries.mark_delivered(
        state.claim.id, state.claim.claim_token, response_model="fixture", response_chars=1)
    dispatcher = _dispatcher(state.deliveries)
    asyncio.run(dispatcher._finish_delivered(delivered))
    assert dispatcher._emit.await_args.args[0].status == outcome


def test_only_an_acknowledged_bare_reset_has_a_frozen_reply(running):
    state = running
    engine, turn = state.rig.engine, state.claim.turn_id
    assert NewSessionReceipt.frozen_text(engine, turn_id=turn) is None
    assert NewSessionReceipt.record_provider_ack(
        engine, request_id=state.event.run_id, bot_id=state.rig.bot, event=state.event)
    assert NewSessionReceipt.frozen_text(engine, turn_id=turn) == RESET_CONFIRMATION
    with engine.begin() as conn:
        conn.execute(text("""
            UPDATE inter_bot_deliveries
            SET payload_json=payload_json || '{"inter_bot_typed_follow_up": true}'::jsonb WHERE id=:id
        """), {"id": state.claim.id})
    assert NewSessionReceipt.frozen_text(engine, turn_id=turn) is None
