"""One bad delivery row never holds up the others (TASK-3997)."""
from __future__ import annotations

import pytest
from sqlalchemy import text

from llm_bawt.inter_bot_delivery_claim import MAX_CLAIM_ERRORS
from llm_bawt.inter_bot_delivery_recovery import DeliveryLeaseRecovery
from llm_bawt.service import gate_steer_escalation
from tests.test_inter_bot_delivery import _enqueue, delivery_store  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


def _expire(store, delivery_id):
    with store.engine.begin() as conn:
        conn.execute(text("UPDATE inter_bot_deliveries SET lease_expires_at=now() - interval '1 second' "
                          "WHERE id=:id"), {"id": delivery_id})


def test_a_row_that_cannot_be_recovered_does_not_stop_the_sweep(delivery_store, monkeypatch, caplog):  # noqa: F811
    store, sender, target = delivery_store
    claims = []
    for bot in (target, f"{target}-b"):
        _enqueue(store, sender, bot, f"for {bot}")
        claims.append(store.claim_next(bot, claim_owner="dead", steer_capable=False))
        _expire(store, claims[-1].id)
    bad, good = claims
    recover = DeliveryLeaseRecovery._recover_claim

    def one_bad_row(store, conn, row, turn_ids):
        if row["id"] == bad.id:
            raise ValueError("unreadable metadata")
        return recover(store, conn, row, turn_ids)

    monkeypatch.setattr(DeliveryLeaseRecovery, "_recover_claim", staticmethod(one_bad_row))
    assert [record.id for record in store.recover_expired()] == [good.id]
    assert store.get(good.id).status == "QUEUED"
    assert store.get(bad.id).status == "DISPATCHING"
    assert bad.id in caplog.text


def test_running_out_of_attempts_ends_the_reserved_turn(delivery_store):  # noqa: F811
    store, sender, target = delivery_store
    delivery, _ = _enqueue(store, sender, target, "last try", max_attempts=1)
    assert store.claim_next(target, claim_owner="dead", steer_capable=False).id == delivery.id
    _expire(store, delivery.id)
    store.recover_expired()
    failed = store.get(delivery.id)
    assert failed.status == "FAILED"
    with store.engine.connect() as conn:
        turn = conn.execute(text("SELECT status, ended_at, error_text FROM turn_logs WHERE id=:id"),
                            {"id": delivery.turn_id}).mappings().one()
    assert turn["ended_at"] is not None and turn["status"] == "error" and turn["error_text"]


def test_a_row_whose_claim_keeps_failing_waits_longer_then_fails_and_frees_the_queue(
        delivery_store, monkeypatch):  # noqa: F811
    store, sender, target = delivery_store
    bad, _ = _enqueue(store, sender, target, "bad row")
    good, _ = _enqueue(store, sender, target, "next in line")
    exemption = gate_steer_escalation.send_now_exemption

    def raises_for_bad(conn, head):
        if head["id"] == bad.id:
            raise KeyError("metadata")
        return exemption(conn, head)

    monkeypatch.setattr(gate_steer_escalation, "send_now_exemption", raises_for_bad)
    waits = []
    for _attempt in range(MAX_CLAIM_ERRORS):
        with pytest.raises(KeyError):
            store.claim_next(target, claim_owner="live", steer_capable=False)
        with store.engine.begin() as conn:
            waits.append(conn.execute(text(
                "SELECT extract(epoch FROM available_at - now()) FROM inter_bot_deliveries WHERE id=:id"
            ), {"id": bad.id}).scalar_one())
            conn.execute(text("UPDATE inter_bot_deliveries SET available_at=now() WHERE id=:id"), {"id": bad.id})
    assert all(later > earlier for earlier, later in zip(waits[:-1], waits[1:-1]))
    failed = store.get(bad.id)
    assert failed.status == "FAILED" and "KeyError" in failed.last_error
    assert store.claim_next(target, claim_owner="live", steer_capable=False).id == good.id
