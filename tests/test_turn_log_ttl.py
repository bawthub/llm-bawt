"""The turn-log TTL never deletes a turn whose ending is still unfinished."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlmodel import Session

from llm_bawt.service.turn_logs import TurnLog, TurnLogStore


@pytest.mark.parametrize("state,history_done,removed", [
    (None, False, True),
    ("binding", False, False),
    ("open", False, False),
    ("pending", False, False),
    ("projected", True, False),
    ("published", False, False),
    ("published", True, True),
    ("publication_expired", False, False),
    ("publication_expired", True, True),
])
def test_short_telemetry_ttl_preserves_unfinished_protocol_work(state, history_done, removed):
    now = datetime.now(timezone.utc)
    store = TurnLogStore.__new__(TurnLogStore)
    store.engine = create_engine("sqlite://")
    store.ttl_hours = 1
    TurnLog.__table__.create(store.engine)
    with Session(store.engine) as session:
        session.add(TurnLog(
            id="protocol", bot_id="test-terminal", user_id="test-user", status="streaming",
            terminal_protocol_state=state, created_at=now - timedelta(hours=2),
            terminal_history_projected_at=now if history_done else None,
        ))
        session.commit()
    store._cleanup_expired_if_due(force=True)
    assert (store.get_turn("protocol") is None) is removed
