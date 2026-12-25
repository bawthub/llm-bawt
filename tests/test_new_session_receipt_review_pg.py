"""Independent adversarial checks of reset completion and event publication."""
from __future__ import annotations

import asyncio
import json
import uuid
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import event, text

from llm_bawt.memory.session_reset_lineage import SessionResetLineage
from llm_bawt.service.session_lifecycle.outbox import NewSessionOutbox
from agent_bridge.continuity import RESET_CONFIRMATION
from llm_bawt.service.session_lifecycle.receipt import NewSessionReceipt
from llm_bawt.service.session_lifecycle.recovery import NewSessionRecovery
from llm_bawt.service.session_lifecycle.reset_proof import ResetUnproven
from tests.session_lifecycle_pg_fixtures import scheduled_intent
from tests.test_turn_terminal_protocol import start_run
from tests.service_stub import ServiceStub

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def pending_receipt(rig, real_lifecycle):
    intent = scheduled_intent(rig)
    result = asyncio.run(real_lifecycle.submit(intent, timeout_seconds=0))
    claim = real_lifecycle.store.claim_next(rig.bot, claim_owner="review", steer_capable=False)
    assert claim is not None and claim.id == result.delivery_id
    payload = real_lifecycle.store.payload(claim.id)
    successor = str(uuid.uuid4())
    with rig.engine.begin() as conn:
        SessionResetLineage.rotate(
            None, connection=conn, bot_id=rig.bot, user_id=rig.user,
            new_id=successor, idempotency_key=claim.id, accept_pointer=True,
            working_memory_mode="pinned",
        )
        conn.execute(text("""
            INSERT INTO messages (bot_id, id, role, content, timestamp,
                session_id, author_entity_type, author_entity_id)
            VALUES (:bot, :id, 'user', '/new', 2, :session, 'bot', 'system')
        """), {"bot": rig.bot, "id": claim.user_message_id, "session": successor})
        conn.execute(text("""
            INSERT INTO messages (bot_id, id, role, content, timestamp, session_id,
                                  author_entity_type, author_entity_id)
            VALUES (:bot, :id, 'assistant', :reply, 3, :session, 'bot', :bot)
        """), {"bot": rig.bot, "id": payload["assistant_message_id"], "session": successor,
               "reply": RESET_CONFIRMATION})
        conn.execute(text("""
            UPDATE turn_logs SET status='ok', terminal_protocol_state='published', terminal_history_projected_at=now(),
                ended_at=now(),
                response_text=:reply, assistant_message_id=:assistant,
                trigger_message_id=:trigger WHERE id=:turn
        """), {"assistant": payload["assistant_message_id"], "trigger": claim.user_message_id,
               "turn": claim.turn_id, "reply": RESET_CONFIRMATION})
    outbox = NewSessionOutbox(rig.engine)
    event = SimpleNamespace(
        run_id=payload["inter_bot_bridge_request_id"], provider="claude-code",
        session_key=rig.bot, trigger_message_id=claim.user_message_id,
        raw={"new_session_ack": {"thread_session_id": successor, "clean_start": True}},
    )
    state = SimpleNamespace(rig=rig, lifecycle=real_lifecycle, intent=intent,
                            claim=claim, payload=payload, successor=successor,
                            event=event, outbox=outbox)
    try:
        yield state
    finally:
        with rig.engine.begin() as conn:
            conn.execute(text("DELETE FROM new_session_event_outbox WHERE bot_id=:bot"), {"bot": rig.bot})


def acknowledge(state):
    return NewSessionReceipt.record_provider_ack(
        state.rig.engine, request_id=state.payload["inter_bot_bridge_request_id"],
        bot_id=state.rig.bot, event=state.event,
    )


def finish(state):
    state.lifecycle.store.mark_delivered(state.claim.id, state.claim.claim_token,
                                         response_model="fixture", response_chars=10)
    return NewSessionReceipt.ensure(state.rig.engine,
                                   state.lifecycle.store.get(state.claim.id), state.intent)


@pytest.mark.parametrize("field,value", [
    ("run_id", "another-run"), ("provider", "another-provider"),
    ("trigger_message_id", "another-trigger"),
])
def test_wrong_provider_run_or_trigger_cannot_ack(pending_receipt, field, value):
    state = pending_receipt
    setattr(state.event, field, value)
    assert acknowledge(state) is False
    with pytest.raises(ResetUnproven, match="the bridge never acknowledged the reset"):
        finish(state)


def test_empty_provider_evidence_cannot_ack(pending_receipt):
    state = pending_receipt
    state.event.raw["new_session_ack"]["clean_start"] = False
    assert acknowledge(state) is False
    with pytest.raises(ResetUnproven, match="the bridge never acknowledged the reset"):
        finish(state)


@pytest.mark.parametrize("lifecycle_backend", ["codex"], indirect=True)
@pytest.mark.parametrize("damage", ["digest", "count", "clean_start", "empty_provider", "trigger"])
def test_codex_scheduled_seed_ack_remains_exact(pending_receipt, damage):
    import json

    state = pending_receipt
    state.event.provider = "codex"
    ack = state.event.raw["new_session_ack"]
    ack.update(seed_digest="bound", seeded_count=3, clean_start=False,
               provider_session_id="new-provider")
    with state.rig.engine.begin() as conn:
        conn.execute(text("""
            UPDATE inter_bot_deliveries SET metadata_json=metadata_json || CAST(:meta AS jsonb)
            WHERE id=:id
        """), {"id": state.claim.id, "meta": json.dumps({
            "new_session_seed": {"payload_digest": "bound", "count": 3},
        })})
    if damage == "trigger":
        state.event.trigger_message_id = "another-trigger"
    else:
        key, value = {
            "digest": ("seed_digest", "other"),
            "count": ("seeded_count", 2),
            "clean_start": ("clean_start", True),
            "empty_provider": ("provider_session_id", ""),
        }[damage]
        ack[key] = value
    assert acknowledge(state) is False
    with pytest.raises(ResetUnproven, match="the bridge never acknowledged the reset"):
        finish(state)


@pytest.mark.parametrize("damage,check", [
    ("user_author", "the command has another author"),
    ("user_author_type", "the command has another author"),
    ("user_session", "the command and its reply are in different sessions"),
    ("assistant_missing", "the reply is not in history"),
    ("assistant_session", "the command and its reply are in different sessions"),
    ("assistant_role", "the reply is not in history"),
    ("failed_turn", "the turn failed"),
    ("unfinished_turn", "the turn has not ended"),
    ("turn_owner", "the turn belongs to another user"),
    ("turn_trigger", "the turn answered another message"),
    ("provider_session", "the new session is bound to another provider session"),
    ("ack_session", "the bridge acknowledged another session"),
])
def test_receipt_requires_exact_completed_turn_and_message_identity(pending_receipt, damage, check):
    state = pending_receipt
    rig = state.rig
    if damage == "provider_session":
        state.event.raw["new_session_ack"]["provider_session_id"] = "wrong-provider-key"
    if damage == "ack_session":
        state.event.raw["new_session_ack"]["thread_session_id"] = rig.session_id
    assert acknowledge(state) is True
    with rig.engine.begin() as conn:
        params = {"bot": rig.bot, "user_msg": state.claim.user_message_id,
                  "assistant": state.payload["assistant_message_id"],
                  "turn": state.claim.turn_id, "old": rig.session_id}
        statements = {
            "user_author": "UPDATE messages SET author_entity_id='someone-else' WHERE bot_id=:bot AND id=:user_msg",
            "user_author_type": "UPDATE messages SET author_entity_type='user' WHERE bot_id=:bot AND id=:user_msg",
            "user_session": "UPDATE messages SET session_id=:old WHERE bot_id=:bot AND id=:user_msg",
            "assistant_missing": "DELETE FROM messages WHERE bot_id=:bot AND id=:assistant",
            "assistant_session": "UPDATE messages SET session_id=:old WHERE bot_id=:bot AND id=:assistant",
            "assistant_role": "UPDATE messages SET role='user' WHERE bot_id=:bot AND id=:assistant",
            "failed_turn": "UPDATE turn_logs SET status='error', error_text='seed failed' WHERE id=:turn",
            "unfinished_turn": "UPDATE turn_logs SET ended_at=NULL WHERE id=:turn",
            "turn_owner": "UPDATE turn_logs SET user_id='wrong-owner' WHERE id=:turn",
            "turn_trigger": "UPDATE turn_logs SET trigger_message_id='wrong-trigger' WHERE id=:turn",
        }
        if damage in statements:
            conn.execute(text(statements[damage]), params)
    with pytest.raises(ResetUnproven, match=check):
        finish(state)
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM new_session_event_outbox WHERE delivery_id=:id"),
                            {"id": state.claim.id}).scalar_one() == 0


def test_repeated_receipt_and_drain_publish_once_sequentially(pending_receipt):
    state = pending_receipt
    assert acknowledge(state) is True
    first = finish(state)
    assert first is not None
    replay = NewSessionReceipt.ensure(state.rig.engine,
                                     state.lifecycle.store.get(state.claim.id), state.intent)
    assert replay == first
    subscriber = SimpleNamespace(publish_tool_event=AsyncMock(return_value="event-id"))
    assert asyncio.run(state.outbox.drain(subscriber)) == 1
    assert asyncio.run(state.outbox.drain(subscriber)) == 0
    subscriber.publish_tool_event.assert_awaited_once()
    payload = subscriber.publish_tool_event.call_args.args[2]
    assert payload["event_id"] == f"new-session:{state.claim.id}"
    assert payload["receipt_message_id"] == first.receipt_message_id


@pytest.mark.parametrize("drift,completes", [
    ("message_content", False),
    ("receipt_content", False),
    ("legacy_receipt", True),
    ("legacy_receipt_message_content", False),
])
def test_bare_receipt_replay_requires_the_committed_content(pending_receipt, drift, completes):
    """TASK-1225: a bare /new or scheduler replay compares the committed bubble
    with the receipt's recorded content; a legacy receipt means the plain text."""
    state = pending_receipt
    rig = state.rig
    assert acknowledge(state) is True
    first = finish(state)
    assert first is not None
    params = {"bot": rig.bot, "assistant": state.payload["assistant_message_id"],
              "id": state.claim.id}
    tamper_message = "UPDATE messages SET content='tampered bubble' WHERE bot_id=:bot AND id=:assistant"
    drop_content = """UPDATE inter_bot_deliveries
        SET metadata_json = metadata_json #- '{new_session_receipt,content}' WHERE id=:id"""
    statements = {
        "message_content": [tamper_message],
        "receipt_content": ["""UPDATE inter_bot_deliveries
            SET metadata_json = jsonb_set(metadata_json, '{new_session_receipt,content}',
                                          '"tampered receipt"') WHERE id=:id"""],
        "legacy_receipt": [drop_content],
        "legacy_receipt_message_content": [drop_content, tamper_message],
    }
    with rig.engine.begin() as conn:
        for statement in statements[drift]:
            conn.execute(text(statement), params)
    replay = partial(NewSessionReceipt.ensure, rig.engine,
                     state.lifecycle.store.get(state.claim.id), state.intent)
    if completes:
        assert replay() == first
    else:
        with pytest.raises(ResetUnproven, match="the reply is not the app's confirmation"):
            replay()


def test_delayed_old_event_never_rewinds_a_newer_pointer(pending_receipt):
    state = pending_receipt
    assert acknowledge(state) is True
    assert finish(state) is not None
    newer = str(uuid.uuid4())
    with state.rig.engine.begin() as conn:
        SessionResetLineage.rotate(None, connection=conn, bot_id=state.rig.bot,
                                   user_id=state.rig.user, new_id=newer, accept_pointer=True,
                                   working_memory_mode="pinned")
    subscriber = SimpleNamespace(publish_tool_event=AsyncMock(return_value="event-id"))
    assert asyncio.run(state.outbox.drain(subscriber)) == 1
    subscriber.publish_tool_event.assert_not_awaited()
    with state.rig.engine.connect() as conn:
        assert conn.execute(text("SELECT last_session_id FROM bot_profiles WHERE slug=:bot"),
                            {"bot": state.rig.bot}).scalar_one() == newer


def test_publish_exception_preserves_pending_event(pending_receipt):
    state = pending_receipt
    assert acknowledge(state) is True and finish(state) is not None
    subscriber = SimpleNamespace(publish_tool_event=AsyncMock(side_effect=RuntimeError("offline")))
    assert asyncio.run(state.outbox.drain(subscriber)) == 0
    with state.rig.engine.connect() as conn:
        assert conn.execute(text("SELECT published_at FROM new_session_event_outbox WHERE delivery_id=:id"),
                            {"id": state.claim.id}).scalar_one() is None
    subscriber.publish_tool_event.side_effect = None
    subscriber.publish_tool_event.return_value = "event-id"
    assert asyncio.run(state.outbox.drain(subscriber)) == 1


def test_receipt_and_event_insert_roll_back_together(pending_receipt):
    state = pending_receipt
    assert acknowledge(state) is True
    def reject_event(conn, cursor, statement, parameters, context, executemany):
        if "INSERT INTO new_session_event_outbox" in statement:
            raise RuntimeError("outbox write unavailable")
    event.listen(state.rig.engine, "before_cursor_execute", reject_event)
    try:
        with pytest.raises(RuntimeError, match="outbox write unavailable"):
            finish(state)
    finally:
        event.remove(state.rig.engine, "before_cursor_execute", reject_event)
    with state.rig.engine.connect() as conn:
        assert conn.execute(text("SELECT content FROM messages WHERE bot_id=:bot AND id=:id"),
                            {"bot": state.rig.bot, "id": state.payload["assistant_message_id"]}).scalar_one() == RESET_CONFIRMATION
        metadata = conn.execute(text("SELECT metadata_json FROM inter_bot_deliveries WHERE id=:id"),
                                {"id": state.claim.id}).scalar_one()
        assert "new_session_receipt" not in metadata
    assert finish(state) is not None


def test_concurrent_drain_keeps_one_stable_invalidation_identity(pending_receipt):
    state = pending_receipt
    assert acknowledge(state) is True and finish(state) is not None
    events = []
    async def concurrent():
        started, release = asyncio.Event(), asyncio.Event()
        async def publish(bot, user, payload):
            events.append(payload)
            started.set()
            await release.wait()
            return "redis-id"
        subscriber = SimpleNamespace(publish_tool_event=publish)
        drains = [asyncio.create_task(state.outbox.drain(subscriber)) for _ in range(2)]
        await asyncio.wait_for(started.wait(), timeout=3)
        await asyncio.sleep(0)
        release.set()
        await asyncio.wait_for(asyncio.gather(*drains), timeout=3)
    asyncio.run(concurrent())
    # At-least-once transport is deliberate: both copies invalidate from DB,
    # never navigate to the event's session. The logical event key is stable.
    assert events and all(payload == events[0] for payload in events)
    assert events[0]["event_id"] == f"new-session:{state.claim.id}"


def accepted_reset(rig, lifecycle, mode):
    if mode == "structured":
        result = asyncio.run(lifecycle.submit(scheduled_intent(rig), timeout_seconds=0))
        assert result.delivery_id
    else:
        lifecycle.store.enqueue(
            sender_bot_id="test-sender", target_bot_id=rig.bot,
            message="follow-up task", session_policy="reset_retain_history",
            payload={"user": rig.user, "messages": [{"role": "user", "content": "follow-up task"}]},
        )
    claim = lifecycle.store.claim_next(rig.bot, claim_owner="review", steer_capable=False)
    assert claim is not None
    assert lifecycle.store.mark_transport_accepted(claim.id, claim.claim_token)
    return claim


@pytest.mark.parametrize("mode", ["structured", "policy"])
def test_accepted_reset_expiry_never_replays_unknown_provider_outcome(rig, real_lifecycle, mode):
    claim = accepted_reset(rig, real_lifecycle, mode)
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE inter_bot_deliveries SET lease_expires_at=now()-interval '1 minute' WHERE id=:id"),
                     {"id": claim.id})
    recovered = real_lifecycle.store.recover_expired()
    row = next(row for row in recovered if row.id == claim.id)
    assert row.status == "FAILED" and "ambiguous" in row.last_error.lower()
    assert row.next_retry_at is None
    assert real_lifecycle.store.claim_next(rig.bot, claim_owner="retry", steer_capable=False) is None
    if mode == "structured":
        from llm_bawt.service.session_lifecycle.intent import Outcome
        observed = asyncio.run(real_lifecycle.submit(scheduled_intent(rig), timeout_seconds=0))
        assert observed.outcome is Outcome.AMBIGUOUS


@pytest.mark.parametrize("mode", ["structured", "policy"])
def test_accepted_reset_dispatch_timeout_never_replays(rig, real_lifecycle, mode):
    from llm_bawt.service.inter_bot_dispatcher import InterBotDeliveryDispatcher
    from llm_bawt.service.turn_logs import TurnLogStore
    claim = accepted_reset(rig, real_lifecycle, mode)
    async def failing_stream(request):
        raise TimeoutError("transport disconnected after provider acceptance")
    service = ServiceStub(config=rig.config, start_turn=failing_stream,
                          _turn_log_store=TurnLogStore(rig.config))
    dispatcher = InterBotDeliveryDispatcher(service)
    asyncio.run(dispatcher._dispatch(claim))
    row = real_lifecycle.store.get(claim.id)
    assert row.status == "FAILED" and "ambiguous" in row.last_error.lower()
    assert row.next_retry_at is None
    assert real_lifecycle.store.claim_next(rig.bot, claim_owner="retry", steer_capable=False) is None


@pytest.mark.parametrize("mode", ["structured", "policy"])
@pytest.mark.parametrize("source", ["chat_stop", "bot_list_stop"])
@pytest.mark.parametrize("recovery", ["direct", "lease"])
@pytest.mark.parametrize("started", [False, True])
def test_recorded_stop_wins_accepted_reset_recovery(rig, real_lifecycle, mode, source, recovery, started):
    from llm_bawt.service.turn_logs import TurnLogStore
    from llm_bawt.service.turn_termination import TurnAbortCoordinator

    claim = accepted_reset(rig, real_lifecycle, mode)
    # Stop committed, the app died before settling it, and terminal recovery did.
    audit = {"abort_request": {"source": source, "requested_at": "2026-01-01T00:00:00+00:00"}}
    start_run(rig.engine, claim.turn_id, status="cancelling", request_json=json.dumps(audit),
              agent_request_id=f"request-{claim.id}" if started else None)
    assert TurnAbortCoordinator(TurnLogStore(rig.config)).settle(
        claim.turn_id, {"bridge_state": "cancelled", "confirmed": True})
    with rig.engine.begin() as conn:
        if recovery == "direct":
            row = NewSessionRecovery.mark_ambiguous(
                conn, delivery_id=claim.id, claim_token=claim.claim_token,
                reason="accepted reset outcome is ambiguous; never replay provider reset",
            )
        else:
            conn.execute(text("""
                UPDATE inter_bot_deliveries SET lease_expires_at=now()-interval '1 minute'
                WHERE id=:id
            """), {"id": claim.id})
    if recovery == "lease":
        row = next(row for row in real_lifecycle.store.recover_expired() if row.id == claim.id)
    assert row.status == ("DELIVERED" if started else "CANCELLED")
    assert row.last_error == ("Stopped by user after it ran" if started else "Stopped by user")
    assert row.metadata["new_session_ambiguous"] is True
    assert "never replay" in row.metadata["new_session_ambiguous_reason"]
    assert row.claim_token is None
    assert row.next_retry_at is None
    # The same leader iteration runs both receipt pumps after lease recovery.
    # Stop is already a settled, explicitly ambiguous reset, not a new failure.
    assert NewSessionRecovery.reconcile_receipts(rig.engine) == []
    assert NewSessionRecovery.fail_missing_receipt(
        rig.engine, claim.id, "stale receipt failure",
    ) is None
    current = real_lifecycle.store.get(claim.id)
    assert current.status == row.status and current.last_error == row.last_error
    assert "new_session_receipt" not in current.metadata
    with rig.engine.connect() as conn:
        assert conn.execute(text("""
            SELECT count(*) FROM new_session_event_outbox WHERE delivery_id=:id
        """), {"id": claim.id}).scalar_one() == 0
        assert tuple(conn.execute(text("""
            SELECT claim_owner, lease_expires_at FROM inter_bot_deliveries WHERE id=:id
        """), {"id": claim.id}).one()) == (None, None)
        turn = conn.execute(text("""
            SELECT status, end_reason, ended_at, error_text, request_json
            FROM turn_logs WHERE id=:turn
        """), {"turn": claim.turn_id}).mappings().one()
    assert (turn["status"], turn["end_reason"]) == ("aborted", "aborted")
    assert turn["ended_at"] is not None and turn["error_text"] is None
    payload = json.loads(turn["request_json"])
    assert payload["abort_request"] == audit["abort_request"]
    assert payload["user_stop"]["bridge_state"] == "cancelled"
    # Neither the claim nor its terminal can be replayed or rewritten.
    with rig.engine.begin() as conn:
        assert NewSessionRecovery.mark_ambiguous(
            conn, delivery_id=claim.id, claim_token=claim.claim_token, reason="late failure",
        ) is None
    assert real_lifecycle.store.recover_expired() == []
    assert NewSessionRecovery.reconcile_receipts(rig.engine) == []
    assert real_lifecycle.store.claim_next(rig.bot, claim_owner="retry", steer_capable=False) is None
    with rig.engine.connect() as conn:
        assert conn.execute(text("""
            SELECT ended_at FROM turn_logs WHERE id=:turn
        """), {"turn": claim.turn_id}).scalar_one() == turn["ended_at"]


@pytest.mark.parametrize("mode", ["structured", "policy"])
@pytest.mark.parametrize("markers", [
    {}, {"stopped_after_start": True}, {"new_session_ambiguous": True},
    {"stopped_after_start": False, "new_session_ambiguous": True},
    {"stopped_after_start": True, "new_session_ambiguous": False},
    {"stopped_after_start": "true", "new_session_ambiguous": True},
    {"stopped_after_start": True, "new_session_ambiguous": "true"},
])
def test_missing_reset_receipts_still_fail_without_exact_stopped_ambiguous_pair(
    rig, real_lifecycle, mode, markers,
):

    claim = accepted_reset(rig, real_lifecycle, mode)
    with rig.engine.begin() as conn:
        conn.execute(text("""
            UPDATE inter_bot_deliveries SET status='DELIVERED',
                metadata_json=metadata_json || CAST(:markers AS jsonb) WHERE id=:id
        """), {"id": claim.id, "markers": json.dumps(markers)})
    assert [row.id for row in NewSessionRecovery.reconcile_receipts(rig.engine)] == [claim.id]
    current = real_lifecycle.store.get(claim.id)
    assert current.status == "FAILED"
    assert current.metadata["new_session_ambiguous"] is True
    assert "new_session_receipt" not in current.metadata


@pytest.mark.parametrize("mode", ["structured", "policy"])
@pytest.mark.parametrize("state", ["ended", "reserved", "open"])
def test_stopped_reset_recovery_respects_claim_and_terminal_ownership(rig, real_lifecycle, mode, state):
    from llm_bawt.service.turn_logs import TurnLog
    from llm_bawt.service.turn_terminal_protocol import protocol_insert_fields, protocol_reservation_fields

    claim = accepted_reset(rig, real_lifecycle, mode)
    with rig.engine.begin() as conn:
        values = {
            "request_json": json.dumps({"abort_request": {"source": "chat_stop"}}),
            "status": "reserved" if state == "reserved" else "streaming",
        }
        if state == "reserved":
            values.update(protocol_reservation_fields(assistant_message_id=str(uuid.uuid4())))
        elif state == "open":
            values.update(protocol_insert_fields(
                connection=conn, assistant_message_id=str(uuid.uuid4()), history_session_id=claim.new_session_id,
            ))
            values["agent_request_id"] = f"request-{claim.id}"
        conn.execute(TurnLog.__table__.update().where(TurnLog.id == claim.turn_id).values(**values))
        if state == "ended":
            conn.execute(text("""
                UPDATE turn_logs SET terminal_protocol_state=NULL, status='ok', end_reason='completed',
                    ended_at=now(), response_text='already finished' WHERE id=:turn
            """), {"turn": claim.turn_id})
        before = dict(conn.execute(text(
            "SELECT * FROM turn_logs WHERE id=:turn"
        ), {"turn": claim.turn_id}).mappings().one())
        delivery_before = dict(conn.execute(text(
            "SELECT * FROM inter_bot_deliveries WHERE id=:id"
        ), {"id": claim.id}).mappings().one())
        assert NewSessionRecovery.mark_ambiguous(
            conn, delivery_id=claim.id, claim_token="stale-claim", reason="ambiguous",
        ) is None
        assert dict(conn.execute(text(
            "SELECT * FROM inter_bot_deliveries WHERE id=:id"
        ), {"id": claim.id}).mappings().one()) == delivery_before
        assert dict(conn.execute(text(
            "SELECT * FROM turn_logs WHERE id=:turn"
        ), {"turn": claim.turn_id}).mappings().one()) == before
        result = NewSessionRecovery.mark_ambiguous(
            conn, delivery_id=claim.id, claim_token=claim.claim_token, reason="ambiguous",
        )
        after = dict(conn.execute(text(
            "SELECT * FROM turn_logs WHERE id=:turn"
        ), {"turn": claim.turn_id}).mappings().one())
    assert result.status == ("CANCELLED" if state == "reserved" else "DELIVERED")
    assert result.metadata["new_session_ambiguous"] is True
    if state == "reserved":
        assert (after["status"], after["end_reason"]) == ("aborted", "aborted")
        assert after["ended_at"] is not None and after["terminal_snapshot_json"] is not None
    else:
        assert after == before  # no competing terminal or protocol-owner writes


def test_unacknowledged_publish_preserves_pending_event(pending_receipt):
    state = pending_receipt
    assert acknowledge(state) is True and finish(state) is not None
    subscriber = SimpleNamespace(publish_tool_event=AsyncMock(return_value=None))
    assert asyncio.run(state.outbox.drain(subscriber)) == 0
    with state.rig.engine.connect() as conn:
        assert conn.execute(text("SELECT published_at FROM new_session_event_outbox WHERE delivery_id=:id"),
                            {"id": state.claim.id}).scalar_one() is None
