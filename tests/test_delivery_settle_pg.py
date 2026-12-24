"""The one settlement helper against the real table (TASK-3991)."""
from __future__ import annotations

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.delivery.settle import (
    CANCELLED, CLAIMED, DELIVERED, DISPATCHING, FAILED, QUEUED, settle,
)
from tests.test_steer_order_pg import _send
from tests.test_turn_gates_pg import gated  # noqa: F401  (fixture)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def claimed(gated):  # noqa: F811
    bot = gated.bot()
    store, delivery_id = _send(gated, bot, "hello")
    row = store.claim_next(bot, claim_owner="worker", steer_capable=False)
    assert row.id == delivery_id and row.status == DISPATCHING and row.claim_token
    return store, row


def _settle(store, delivery_id, status, **fields):
    with store.engine.begin() as conn:
        return settle(conn, delivery_id, status, **fields)


def test_a_settled_row_holds_no_claim_and_keeps_its_first_delivery_time(claimed):
    store, row = claimed
    done = _settle(store, row.id, DELIVERED, expect=CLAIMED, claim_token=row.claim_token,
                   error=None, metadata={"note": "kept"})
    assert (done["status"], done["claim_token"], done["claim_owner"]) == (DELIVERED, None, None)
    assert done["lease_expires_at"] is None and done["next_retry_at"] is None
    assert done["delivered_at"] is not None and done["metadata_json"]["note"] == "kept"
    failed = _settle(store, row.id, FAILED, expect=None, error="x" * 5000)
    assert failed["delivered_at"] == done["delivered_at"] and len(failed["last_error"]) == 4000


@pytest.mark.parametrize("fence", [
    {"expect": QUEUED},
    {"expect": CLAIMED, "claim_token": "another-worker"},
    {"expect": CLAIMED, "claim_token": None},
])
def test_a_row_that_moved_on_is_left_alone(claimed, fence):
    store, row = claimed
    assert _settle(store, row.id, CANCELLED, error="late", **fence) is None
    after = store.get(row.id)
    assert (after.status, after.claim_token, after.last_error) == (
        DISPATCHING, row.claim_token, row.last_error)


def test_an_accepted_row_is_not_cancelled_as_unaccepted(claimed):
    store, row = claimed
    with store.engine.begin() as conn:
        conn.execute(sa_text(
            "UPDATE inter_bot_deliveries SET transport_accepted_at=now() WHERE id=:id"), {"id": row.id})
    assert _settle(store, row.id, CANCELLED, expect=DISPATCHING, unaccepted=True) is None
    assert store.get(row.id).status == DISPATCHING


def test_only_finished_states_and_known_columns_are_written(claimed):
    store, row = claimed
    with pytest.raises(ValueError, match="not a finished"):
        _settle(store, row.id, QUEUED, expect=None)
    with pytest.raises(ValueError, match="does not write"):
        _settle(store, row.id, FAILED, expect=None, turn_id="other")
