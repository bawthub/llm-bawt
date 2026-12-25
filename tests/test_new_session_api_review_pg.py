"""Standalone APIs must survive actual admission, claim and persisted receipt."""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text

from agent_bridge.continuity import seed_receipt
from llm_bawt.message_authorship import AuthorReference
from llm_bawt.service.inter_bot_dispatcher import InterBotDeliveryDispatcher
from llm_bawt.service.session_lifecycle.execution import NewSessionExecution
from llm_bawt.service.session_lifecycle.intent import (
    Admission, Continuity, NewSessionIntent, Origin, Outcome,
)
from agent_bridge.continuity import RESET_CONFIRMATION
from llm_bawt.service.session_lifecycle.receipt import NewSessionReceipt

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


def intent_for(rig, origin=Origin.CONTEXT_API, continuity=Continuity.CLEAN):
    return NewSessionIntent(
        bot_id=rig.bot, user_id=rig.user, author=AuthorReference.user(rig.user),
        continuity=continuity, admission=Admission.SKIP, origin=origin,
        idempotency_key=f"api-review:{rig.bot}",
    )


RETAINED = [{"source_id": "m1", "role": "user", "content": "earlier", "timestamp": 1.0}]


def bind_seed(store, delivery_id, seed):
    """What ``prepare_agent`` records for the bridge ack to match (TASK-1579)."""
    NewSessionExecution.record_seed(
        SimpleNamespace(_inter_bot_dispatcher=SimpleNamespace(store=store)), delivery_id, seed,
    )


def finish(rig, lifecycle, record, *, backend, continuity, seed=None):
    claim = lifecycle.store.claim_next(rig.bot, claim_owner="api-review", steer_capable=False)
    assert claim is not None and claim.id == record.id
    assert claim.old_session_id == rig.session_id and claim.new_session_id != rig.session_id
    assert claim.reset_status == "ROTATED"
    assert lifecycle.store.mark_transport_accepted(claim.id, claim.claim_token)
    payload = lifecycle.store.payload(claim.id)
    assert payload["inter_bot_reset_only"] is True
    if seed is None:
        seed = RETAINED if continuity is Continuity.RETAIN else []
    bind_seed(lifecycle.store, claim.id, seed)
    provider = "retained-provider" if seed else None
    with rig.engine.begin() as conn:
        if provider:
            conn.execute(text("""
                UPDATE sessions SET session_metadata=jsonb_set(session_metadata,
                    '{agent_session_keys}', CAST(:keys AS jsonb)) WHERE id=:id
            """), {"id": claim.new_session_id,
                    "keys": json.dumps({backend.replace("-", "_"): provider})})
        conn.execute(text("""
            INSERT INTO messages (bot_id,id,role,content,timestamp,session_id,
                                  author_entity_type,author_entity_id)
            VALUES (:bot,:id,'user','/new',2,:session,'user',:owner)
        """), {"bot": rig.bot, "id": claim.user_message_id,
                "session": claim.new_session_id, "owner": rig.user})
        conn.execute(text("""
            INSERT INTO messages (bot_id,id,role,content,timestamp,session_id,
                                  author_entity_type,author_entity_id)
            VALUES (:bot,:id,'assistant',:reply,3,:session,'bot',:bot)
        """), {"bot": rig.bot, "id": payload["assistant_message_id"], "session": claim.new_session_id,
               "reply": RESET_CONFIRMATION})
        conn.execute(text("""
            UPDATE turn_logs SET status='ok', terminal_protocol_state='published', terminal_history_projected_at=now(),
                ended_at=now(),response_text=:reply,
                assistant_message_id=:assistant,trigger_message_id=:trigger WHERE id=:turn
        """), {"assistant": payload["assistant_message_id"],
                "trigger": claim.user_message_id, "turn": claim.turn_id,
                "reply": RESET_CONFIRMATION})
    event = SimpleNamespace(
        run_id=payload["inter_bot_bridge_request_id"], provider=backend,
        trigger_message_id=claim.user_message_id,
        raw={"new_session_ack": {"thread_session_id": claim.new_session_id,
                                 "provider_session_id": provider, "clean_start": not bool(provider),
                                 **seed_receipt(seed)}},
    )
    return claim, payload, event


@pytest.mark.parametrize("origin", [Origin.CONTEXT_API, Origin.SESSION_API])
@pytest.mark.parametrize("backend,continuity,seed", [
    ("claude-code", Continuity.CLEAN, None), ("claude-code", Continuity.RETAIN, None),
    ("codex", Continuity.CLEAN, None), ("codex", Continuity.RETAIN, None),
    # Retaining an empty history is a digest-proven clean start (TASK-1579).
    ("claude-code", Continuity.RETAIN, []), ("codex", Continuity.RETAIN, []),
])
def test_api_admission_claim_receipt_and_retry_are_one_operation(rig, real_lifecycle, monkeypatch, origin, backend, continuity, seed):
    bot = SimpleNamespace(slug=rig.bot, agent_backend=backend, harness=backend)
    monkeypatch.setattr("llm_bawt.service.session_lifecycle.lifecycle.BotManager",
                        lambda _config: SimpleNamespace(get_bot=lambda _slug: bot))
    intent = intent_for(rig, origin, continuity)
    record, reason = real_lifecycle._admit(intent)
    assert record is not None and reason is None
    assert record.message == "/new" and record.author == AuthorReference.user(rig.user)
    assert record.metadata["new_session_intent"]["expected_session_id"] == rig.session_id
    assert real_lifecycle._admit(intent)[0].id == record.id
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT last_session_id FROM bot_profiles WHERE slug=:bot"),
                            {"bot": rig.bot}).scalar_one() == rig.session_id
    claim, payload, event = finish(rig, real_lifecycle, record, backend=backend,
                                   continuity=continuity, seed=seed)
    assert NewSessionReceipt.record_provider_ack(
        rig.engine, request_id=event.run_id, bot_id=rig.bot, event=event,
    )
    delivered = real_lifecycle.store.mark_delivered(claim.id, claim.claim_token,
                                                   response_model="fixture", response_chars=18)
    dispatcher = InterBotDeliveryDispatcher.__new__(InterBotDeliveryDispatcher)
    dispatcher.store = real_lifecycle.store
    dispatcher._emit = AsyncMock()
    asyncio.run(dispatcher._finish_delivered(delivered))
    result = real_lifecycle._observe(intent, record.id)
    assert result.outcome is Outcome.COMPLETED
    assert result.old_session_id == rig.session_id and result.new_session_id == claim.new_session_id
    assert result.receipt_message_id == payload["assistant_message_id"]
    assert real_lifecycle._admit(intent)[0].id == record.id
    assert real_lifecycle._observe(intent, record.id) == result
    # A normal subsequent turn mints/rebinds the provider session. The original
    # committed receipt is still observable, including a clean reset's null key.
    with rig.engine.begin() as conn:
        conn.execute(text("""
            UPDATE sessions SET session_metadata=jsonb_set(session_metadata,
                '{agent_session_keys}', CAST(:keys AS jsonb)) WHERE id=:id
        """), {"id": claim.new_session_id,
                "keys": json.dumps({backend.replace("-", "_"): "subsequent-turn"})})
    assert real_lifecycle._observe(intent, record.id) == result
    with rig.engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT role,content FROM messages WHERE bot_id=:bot AND session_id=:session
        """), {"bot": rig.bot, "session": claim.new_session_id}).all()
        assert sorted(rows) == sorted([("user", "/new"), ("assistant", RESET_CONFIRMATION)])
        assert conn.execute(text("SELECT count(*) FROM new_session_event_outbox WHERE delivery_id=:id"),
                            {"id": record.id}).scalar_one() == 1
    assert real_lifecycle.store.claim_next(rig.bot, claim_owner="retry", steer_capable=False) is None


@pytest.mark.parametrize("changed", ["pointer", "active"])
def test_api_claim_rechecks_idle_pointer_before_any_rotation(rig, real_lifecycle, changed):
    from uuid import uuid4

    from llm_bawt.memory.session_reset_lineage import SessionResetLineage

    intent = intent_for(rig)
    record, reason = real_lifecycle._admit(intent)
    assert record is not None and reason is None
    expected_pointer = rig.session_id
    with rig.engine.begin() as conn:
        if changed == "pointer":
            expected_pointer = str(uuid4())
            SessionResetLineage.rotate(None, connection=conn, bot_id=rig.bot,
                                       user_id=rig.user, new_id=expected_pointer,
                                       accept_pointer=True, working_memory_mode="pinned")
        else:
            conn.execute(text("UPDATE turn_logs SET ended_at=NULL,status='running' WHERE id=:id"),
                         {"id": rig.turn_id})
    assert real_lifecycle.store.claim_next(rig.bot, claim_owner="race", steer_capable=False) is None
    skipped = real_lifecycle.store.get(record.id)
    assert skipped.status == "FAILED" and skipped.metadata["new_session_skip_reason"]
    assert real_lifecycle._observe(intent, record.id).outcome is Outcome.SKIPPED
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT last_session_id FROM bot_profiles WHERE slug=:bot"),
                            {"bot": rig.bot}).scalar_one() == expected_pointer


@pytest.mark.parametrize("blocked", ["wrong-owner", "stale-session", "active", "queued"])
def test_api_admission_skips_without_rotation_or_delayed_work(rig, real_lifecycle, blocked):
    intent = intent_for(rig)
    if blocked == "wrong-owner":
        intent = replace(intent, user_id="other-owner", author=AuthorReference.user("other-owner"))
    elif blocked == "stale-session":
        intent = replace(intent, expected_session_id="stale-session")
    elif blocked == "active":
        with rig.engine.begin() as conn:
            conn.execute(text("UPDATE turn_logs SET ended_at=NULL,status='running' WHERE id=:id"),
                         {"id": rig.turn_id})
    else:
        real_lifecycle.store.enqueue(sender_bot_id="sender", target_bot_id=rig.bot,
                                     message="queued work", payload={"user": rig.user})
    record, reason = real_lifecycle._admit(intent)
    assert record is None and reason
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT last_session_id FROM bot_profiles WHERE slug=:bot"),
                            {"bot": rig.bot}).scalar_one() == rig.session_id
        assert conn.execute(text("""
            SELECT count(*) FROM inter_bot_deliveries
            WHERE target_bot_id=:bot AND idempotency_key=:key
        """), {"bot": rig.bot, "key": intent.idempotency_key}).scalar_one() == 0



def test_null_session_pointer_has_its_own_reset_reason(rig, real_lifecycle):
    """TASK-1342: a missing pointer is not reported as a session/owner change."""
    from llm_bawt.service.session_lifecycle.lifecycle import NO_ACCEPTED_SESSION

    intent = intent_for(rig)
    record, reason = real_lifecycle._admit(intent)
    assert record is not None and reason is None
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE bot_profiles SET last_session_id=NULL WHERE slug=:bot"),
                     {"bot": rig.bot})
    assert real_lifecycle.store.claim_next(rig.bot, claim_owner="race", steer_capable=False) is None
    skipped = real_lifecycle.store.get(record.id)
    assert skipped.status == "FAILED"
    assert skipped.metadata["new_session_skip_reason"] == NO_ACCEPTED_SESSION

    retry = replace(intent_for(rig), idempotency_key="null-pointer-admission")
    assert real_lifecycle._admit(retry) == (None, NO_ACCEPTED_SESSION)
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT last_session_id FROM bot_profiles WHERE slug=:bot"),
                            {"bot": rig.bot}).scalar_one() is None

def _seeded_ack(rig, real_lifecycle, monkeypatch, *, backend, bound, ack):
    bot = SimpleNamespace(slug=rig.bot, agent_backend=backend, harness=backend)
    monkeypatch.setattr("llm_bawt.service.session_lifecycle.lifecycle.BotManager",
                        lambda _config: SimpleNamespace(get_bot=lambda _slug: bot))
    record, _reason = real_lifecycle._admit(intent_for(rig, continuity=Continuity.RETAIN))
    claim, _payload, event = finish(rig, real_lifecycle, record, backend=backend,
                                    continuity=Continuity.RETAIN, seed=bound)
    event.raw["new_session_ack"] = {"thread_session_id": claim.new_session_id, **ack}
    return NewSessionReceipt.record_provider_ack(
        rig.engine, request_id=event.run_id, bot_id=rig.bot, event=event,
    )


@pytest.mark.parametrize("backend", ["claude-code", "codex"])
@pytest.mark.parametrize("case", [
    "other-digest", "wrong-count", "seeded-claims-clean", "empty-retain-without-digest",
    "seeded-without-digest", "malformed-count",
])
def test_provider_ack_must_match_the_bound_seed(rig, real_lifecycle, monkeypatch, backend, case):
    bound, applied = RETAINED, RETAINED
    seeded = {"provider_session_id": "retained-provider", "clean_start": False}
    clean = {"provider_session_id": None, "clean_start": True}
    if case == "other-digest":
        applied = [{**RETAINED[0], "content": "something else"}]
        ack = {**seeded, **seed_receipt(applied)}
    elif case == "wrong-count":
        ack = {**seeded, **seed_receipt(applied), "seeded_count": 2}
    elif case == "seeded-claims-clean":
        ack = {**clean, **seed_receipt(applied)}
    elif case == "empty-retain-without-digest":
        bound, ack = [], clean
    elif case == "seeded-without-digest":
        ack = seeded if backend == "codex" else clean
    else:
        ack = {**seeded, **seed_receipt(applied), "seeded_count": True}
    assert not _seeded_ack(rig, real_lifecycle, monkeypatch, backend=backend, bound=bound, ack=ack)


def test_seed_record_tracks_redispatch_until_acknowledged(rig, real_lifecycle, monkeypatch):
    bot = SimpleNamespace(slug=rig.bot, agent_backend="codex", harness="codex")
    monkeypatch.setattr("llm_bawt.service.session_lifecycle.lifecycle.BotManager",
                        lambda _config: SimpleNamespace(get_bot=lambda _slug: bot))
    record, _reason = real_lifecycle._admit(intent_for(rig, continuity=Continuity.RETAIN))
    claim, _payload, event = finish(rig, real_lifecycle, record, backend="codex",
                                    continuity=Continuity.RETAIN, seed=[])
    # A retried dispatch rebuilt its seed before any ack: the record follows it.
    bind_seed(real_lifecycle.store, claim.id, RETAINED)
    event.raw["new_session_ack"].update(provider_session_id="retained-provider",
                                        clean_start=False, **seed_receipt(RETAINED))
    assert NewSessionReceipt.record_provider_ack(
        rig.engine, request_id=event.run_id, bot_id=rig.bot, event=event,
    )
    # Once acknowledged, the bound seed is final.
    with pytest.raises(RuntimeError, match="could not be bound"):
        bind_seed(real_lifecycle.store, claim.id, [])
    with rig.engine.connect() as conn:
        assert conn.execute(text("""
            SELECT metadata_json->'new_session_seed' FROM inter_bot_deliveries WHERE id=:id
        """), {"id": claim.id}).scalar_one() == {
            "payload_digest": seed_receipt(RETAINED)["seed_digest"], "count": 1}
