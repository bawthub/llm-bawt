"""The owner check inside a message write: what is refused before any SQL, and the SQL text.

What the statement does to stored rows is tested on PostgreSQL in
test_native_selected_write_guard_pg.py and test_message_native_upsert_pg.py.
"""
from __future__ import annotations

from unittest.mock import MagicMock, Mock

import pytest
from sqlalchemy.dialects import postgresql

from llm_bawt.memory import message_store
from llm_bawt.memory.message_store import (
    MessageRowStore, SessionOwnerDenied, SessionOwnerConstraint,
)
from llm_bawt.memory.postgresql import get_message_table_pg

BOT, USER = "caid", "operator"
SID = "10000000-0000-4000-8000-000000000001"
OTHER_SID = "10000000-0000-4000-8000-000000000002"
MID = "20000000-0000-4000-8000-000000000001"


def test_malformed_constraint_is_denied_and_blank_text_is_never_written():
    engine = Mock()
    store = MessageRowStore(engine, get_message_table_pg(BOT), "partition")

    def write(**updates):
        return store.upsert(**{
            "message_id": MID, "role": "user", "content": "hello", "timestamp": 10.0,
            "session_id": SID, "session_owner": SessionOwnerConstraint(SID, BOT, USER, True),
            **updates,
        })

    for updates in ({"session_id": OTHER_SID}, {"content": " ", "session_id": OTHER_SID},
                    {"session_owner": {"session_id": SID}}):
        with pytest.raises(SessionOwnerDenied):
            write(**updates)
    assert write(content=" ") is None
    assert write(content="", session_owner=None) is None
    assert not engine.mock_calls


def test_postgresql_compilation_retains_inherited_default_and_conflict_target(monkeypatch):
    execution = Mock()
    execution.execute.return_value.first.return_value = (None,)
    context = MagicMock()
    context.__enter__.return_value = execution
    context.__exit__.return_value = False
    monkeypatch.setattr(message_store, "Session", lambda engine: context)
    pg_store = MessageRowStore(Mock(), get_message_table_pg(BOT), "partition")
    pg_store.upsert(message_id=MID, role="user", content="hello", timestamp=1.0,
                    session_id=SID,
                    session_owner=SessionOwnerConstraint(SID, BOT, USER, True))
    statement = execution.execute.call_args.args[0]
    sql = str(statement.compile(dialect=postgresql.dialect()))
    assert "ON CONFLICT (bot_id, id) DO UPDATE" in sql
    assert "FROM sessions" in sql and "sessions.bot_id =" in sql and "sessions.user_id =" in sql
    assert "bot_id" not in sql.split(" SELECT ")[0].split("(", 1)[1]
    assert "FOR UPDATE" not in sql.upper() and "FOR KEY SHARE" not in sql.upper()
    assert execution.execute.call_count == 1
    execution.commit.assert_called_once()
