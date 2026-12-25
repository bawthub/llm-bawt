"""Active turns are found by ``turn_logs.ended_at``, whatever their age."""

from datetime import datetime, timedelta, timezone

from sqlmodel import Session, SQLModel, create_engine

from llm_bawt.service.turn_logs import TurnLog, TurnLogStore


def _store():
    engine = create_engine("sqlite://")
    from llm_bawt.sessions.tool_call_store import ToolCallRecord
    SQLModel.metadata.create_all(engine, tables=[TurnLog.__table__, ToolCallRecord.__table__])
    store = TurnLogStore.__new__(TurnLogStore)
    store.engine = engine
    return store


def test_active_turns_are_not_hidden_by_the_history_age_window():
    store = _store()
    store.ttl_hours = None
    old = datetime.now(timezone.utc) - timedelta(hours=8)
    with Session(store.engine) as session:
        session.add_all([
            TurnLog(id="old-active", bot_id="al", status="streaming", created_at=old),
            TurnLog(id="old-finished", bot_id="al", status="ok", created_at=old, ended_at=old),
        ])
        session.commit()

    active, total = store.list_turns(bot_id="al", active_only=True, since_hours=1)
    assert total == 1
    assert [turn.id for turn in active] == ["old-active"]
    historical, total = store.list_turns(bot_id="al", since_hours=1)
    assert total == 0
    assert historical == []
