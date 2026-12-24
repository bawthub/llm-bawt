"""Put a delivery into a state the tests need, through the store's own rules."""
from __future__ import annotations


def fail_queued(store, delivery_id: str, error: str):
    """Fail a QUEUED delivery, as a refused enqueue does; None if it isn't queued."""
    with store.engine.begin() as conn:
        return store._fail_queued(conn, delivery_id, error)
