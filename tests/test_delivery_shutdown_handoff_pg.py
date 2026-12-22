"""Graceful-shutdown claim handoff (TASK-1286 defect #1, slice B).

On shutdown the dispatcher expires only its own turn claims whose detached
worker provably exited. The next leader's first recover_expired then sends
each through the unchanged lease-expired branch, instead of the row waiting
out up to 300s of lease.
"""
from __future__ import annotations

import json

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.inter_bot_delivery_retry import restart_retry_recovered
from llm_bawt.service.turn_logs import TurnLogStore
from llm_bawt.service.turn_termination import BRIDGE_COMMAND_KEY
from tests.test_inter_bot_delivery import _enqueue, delivery_store  # noqa: F401  (fixture)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


def _lease_live(store, delivery_id) -> bool:
    with store.engine.connect() as conn:
        return bool(conn.execute(sa_text(
            "SELECT lease_expires_at > now() FROM inter_bot_deliveries WHERE id=:id"
        ), {"id": delivery_id}).scalar_one())


def _running_claim(store, sender, target, owner="dispatcher-old"):
    """A turn claim whose bridge run was accepted and is still streaming."""
    record, _ = _enqueue(store, sender, target, "still running at shutdown")
    claim = store.claim_next(target, claim_owner=owner, steer_capable=False, lease_seconds=300)
    assert claim and claim.id == record.id and claim.delivery_mode == "turn"
    assert store.mark_transport_accepted(claim.id, claim.claim_token or "")
    with store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='streaming' WHERE id=:id"), {"id": claim.turn_id})
    return claim


def test_expire_own_claims_touches_only_our_listed_turn_claims(delivery_store):
    store, sender, target = delivery_store
    claim = _running_claim(store, sender, target)

    assert store.expire_own_claims(claim_owner="dispatcher-peer", turn_ids=[claim.turn_id]) == []
    assert store.expire_own_claims(claim_owner="dispatcher-old", turn_ids=["turn-elsewhere"]) == []
    assert store.expire_own_claims(claim_owner="dispatcher-old", turn_ids=[]) == []
    assert _lease_live(store, claim.id)

    # I2: a steer row keeps its lease even when it matches owner and turn.
    with store.engine.begin() as conn:
        conn.execute(sa_text(
            "UPDATE inter_bot_deliveries SET status='STEERING', delivery_mode='steer' WHERE id=:id"
        ), {"id": claim.id})
    assert store.expire_own_claims(claim_owner="dispatcher-old", turn_ids=[claim.turn_id]) == []
    assert _lease_live(store, claim.id)
    with store.engine.begin() as conn:
        conn.execute(sa_text(
            "UPDATE inter_bot_deliveries SET status='DISPATCHING', delivery_mode='turn' WHERE id=:id"
        ), {"id": claim.id})

    assert store.expire_own_claims(claim_owner="dispatcher-old", turn_ids=[claim.turn_id]) == [claim.id]
    assert not _lease_live(store, claim.id)
    current = store.get(claim.id)
    # Only the lease moved: the row is still our DISPATCHING claim.
    assert (current.status, current.claim_token) == ("DISPATCHING", claim.claim_token)


def test_a_released_running_claim_is_requeued_for_the_next_dispatcher_to_reattach(delivery_store):
    store, sender, target = delivery_store
    claim = _running_claim(store, sender, target)

    # Before the handoff the new leader must leave a live claim alone.
    assert not [r for r in store.recover_expired(live_owner="dispatcher-new") if r.id == claim.id]
    assert store.get(claim.id).status == "DISPATCHING"

    assert store.expire_own_claims(claim_owner="dispatcher-old", turn_ids=[claim.turn_id]) == [claim.id]
    recovered = [r for r in store.recover_expired(live_owner="dispatcher-new") if r.id == claim.id]
    assert recovered and recovered[0].status == "QUEUED" and recovered[0].claim_token is None
    turn = TurnLogStore(store.config).get_turn(claim.turn_id)
    assert (turn.status, turn.ended_at) == ("reserved", None)  # re-armed, not settled

    again = store.claim_next(target, claim_owner="dispatcher-new", steer_capable=False)
    # Same row and turn: the deterministic bridge request id follows the
    # delivery id, so dispatch reattaches to the still-running run.
    assert again and (again.id, again.turn_id) == (claim.id, claim.turn_id)
    assert again.attempt_count == claim.attempt_count + 1


def test_a_turn_that_finished_before_shutdown_is_delivered_by_the_next_dispatcher(delivery_store):
    store, sender, target = delivery_store
    claim = _running_claim(store, sender, target)
    with store.engine.begin() as conn:
        conn.execute(sa_text(
            "UPDATE turn_logs SET status='ok', ended_at=now(), response_text='done' WHERE id=:id"
        ), {"id": claim.turn_id})

    assert store.expire_own_claims(claim_owner="dispatcher-old", turn_ids=[claim.turn_id]) == [claim.id]
    recovered = [r for r in store.recover_expired(live_owner="dispatcher-new") if r.id == claim.id]
    assert recovered and recovered[0].status == "DELIVERED"


def test_a_dead_owners_turn_ended_by_recovery_settles_without_waiting_for_the_lease(delivery_store):
    # TASK-3707: the app died before releasing the claim; terminal recovery
    # then committed its turn as an error. The delivery must settle (and be
    # marked for restart retry) on the next sweep, not after the 5-min lease.
    store, sender, target = delivery_store
    claim = _running_claim(store, sender, target)
    with store.engine.begin() as conn:
        conn.execute(sa_text(
            "UPDATE turn_logs SET status='error', ended_at=now(), "
            "error_text='Incomplete turn recovery: owner lost before history binding.' WHERE id=:id"
        ), {"id": claim.turn_id})
    assert _lease_live(store, claim.id)

    # The owning dispatcher itself still settles its own claim in-process.
    assert not [r for r in store.recover_expired(live_owner="dispatcher-old") if r.id == claim.id]
    recovered = [r for r in store.recover_expired(live_owner="dispatcher-new") if r.id == claim.id]
    assert recovered and recovered[0].status == "FAILED" and recovered[0].claim_token is None
    assert (recovered[0].metadata or {}).get("restart_retry_pending") is True


def test_a_retracted_acceptance_lets_an_unstarted_reset_run_again(delivery_store):
    """TASK-3736: only the owning claim can retract, and the reset is then
    requeued rather than settled as ambiguous."""
    store, sender, target = delivery_store
    record, _ = _enqueue(store, sender, target, "/new")
    claim = store.claim_next(target, claim_owner="dispatcher-old", steer_capable=False, lease_seconds=300)
    assert claim and claim.id == record.id
    assert store.mark_transport_accepted(claim.id, claim.claim_token)

    store.retract_transport_accepted(claim.id, "another-claim")
    assert store.get(claim.id).transport_accepted_at is not None
    store.retract_transport_accepted(claim.id, claim.claim_token)
    assert store.get(claim.id).transport_accepted_at is None

    assert store.expire_own_claims(claim_owner="dispatcher-old", turn_ids=[claim.turn_id]) == [claim.id]
    recovered = [r for r in store.recover_expired(live_owner="dispatcher-new") if r.id == claim.id]
    assert recovered and recovered[0].status == "QUEUED"


@pytest.mark.parametrize("bound, error, request_json, retried", [
    (False, "Incomplete turn recovery: recovery_no_resumable_run.", {}, True),
    (False, "Incomplete turn recovery: owner lost before history binding.", {}, True),
    (True, "Incomplete turn recovery: recovery_run_not_terminal.", {}, False),
    (False, "model is not configured", {}, False),
    # Bound, then stopped before publication: only the turn's own record proves it.
    (True, "Incomplete turn recovery: run_stream_missing.", {}, False),
    (True, "Incomplete turn recovery: run_stream_missing.",
     {BRIDGE_COMMAND_KEY: {"request_id": "req-1", "state": "unsent"}}, True),
    (True, "Incomplete turn recovery: run_stream_missing.",
     {BRIDGE_COMMAND_KEY: {"request_id": "req-0", "state": "unsent"}}, False),
    (True, "Incomplete turn recovery: run_stream_missing.",
     {BRIDGE_COMMAND_KEY: {"request_id": "req-1", "state": "sending"}}, False),
])
def test_a_turn_recovery_ended_before_any_bridge_run_is_sent_again(
    delivery_store, bound, error, request_json, retried,
):
    """TASK-3736: shutdown landed after the turn row opened but before its
    command was published. Nothing ran, so the message is resent once."""
    store, sender, target = delivery_store
    claim = _running_claim(store, sender, target)
    with store.engine.begin() as conn:
        conn.execute(sa_text(
            "UPDATE turn_logs SET status='error', ended_at=now(), terminal_protocol_state='published', "
            "agent_request_id=:request, error_text=:error, request_json=:request_json WHERE id=:id"
        ), {"id": claim.turn_id, "error": error, "request": "req-1" if bound else None,
            "request_json": json.dumps(request_json)})

    # The same sweep that settles the original also inserts its one retry.
    settled = [r for r in store.recover_expired(live_owner="dispatcher-new") if r.target_bot_id == target]
    assert [r.status for r in settled if r.id == claim.id] == ["FAILED"]
    children = [r for r in settled if r.id != claim.id]
    assert len(children) == (1 if retried else 0)
    if retried:
        assert children[0].status == "QUEUED" and "still running at shutdown" in children[0].message
        assert store.get(claim.id).metadata["restart_retry_outcome"]["outcome"] == "retried"
    assert not [c for c in restart_retry_recovered(store) if c.target_bot_id == target]


def test_a_stopped_turn_recovery_already_ended_settles_without_a_resend(delivery_store):
    """TASK-3736: this row used to raise and roll back the sweep for every bot."""
    store, sender, target = delivery_store
    claim = _running_claim(store, sender, target)
    with store.engine.begin() as conn:
        conn.execute(sa_text(
            "UPDATE turn_logs SET status='error', ended_at=now(), terminal_protocol_state='published', "
            "agent_request_id='req-1', error_text='Incomplete turn recovery: run_stream_missing.', "
            "request_json=:request_json WHERE id=:id"
        ), {"id": claim.turn_id, "request_json": json.dumps({
            BRIDGE_COMMAND_KEY: {"request_id": "req-1", "state": "unsent"},
            "abort_request": {"source": "chat_stop"},
        })})

    settled = [r for r in store.recover_expired(live_owner="dispatcher-new") if r.target_bot_id == target]
    assert [r.id for r in settled] == [claim.id]
    assert settled[0].claim_token is None and settled[0].status not in {"QUEUED", "DISPATCHING"}
    assert not [c for c in restart_retry_recovered(store) if c.target_bot_id == target]
