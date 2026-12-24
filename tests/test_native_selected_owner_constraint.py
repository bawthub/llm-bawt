"""The owner check inside a message write: SQLite row semantics, PostgreSQL SQL text.

Hermetic only: no services, inference, or live database access.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from sqlalchemy import (Column, DateTime, Float, JSON, MetaData, String,
                        Table, create_engine, event, select, update)
from sqlalchemy.dialects import postgresql

from llm_bawt.memory import message_store
from llm_bawt.memory.message_store import (
    MessageRowStore, SessionOwnerDenied, SessionOwnerConstraint,
)
from llm_bawt.memory.postgresql_messages import PostgreSQLMessageMixin
from llm_bawt.memory.postgresql_short_term import PostgreSQLShortTermManager
from llm_bawt.message_authorship import AuthorReference

BOT, USER = "caid", "operator"
SID = "10000000-0000-4000-8000-000000000001"
OTHER_SID = "10000000-0000-4000-8000-000000000002"
MID = "20000000-0000-4000-8000-000000000001"


@pytest.fixture
def store():
    # One shared in-memory DB, whichever thread opens the connection (TASK-3313).
    from sqlalchemy.pool import StaticPool
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    metadata = MetaData()
    table = Table("messages_constraint_test", metadata,
                  Column("id", String, primary_key=True), Column("role", String),
                  Column("content", String), Column("timestamp", Float),
                  Column("session_id", String), Column("attachments", JSON),
                  Column("reasoning", String), Column("author_entity_type", String),
                  Column("author_entity_id", String),
                  Column("summary_metadata", JSON), Column("created_at", DateTime))
    sessions = Table("sessions", metadata, Column("id", String, primary_key=True),
                     Column("bot_id", String), Column("user_id", String))
    metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(sessions.insert(), [
            {"id": SID, "bot_id": BOT, "user_id": USER},
            {"id": OTHER_SID, "bot_id": BOT, "user_id": USER},
        ])
    row_store = MessageRowStore(engine, table, table.name)
    sql, commits = [], []
    event.listen(engine, "before_cursor_execute", lambda c, cur, stmt, p, ctx, many: sql.append(stmt))
    event.listen(engine, "commit", lambda c: commits.append(True))
    yield SimpleNamespace(rows=row_store, sessions=sessions, sql=sql, commits=commits)
    engine.dispose()


def write(store, **updates):
    return store.rows.upsert(**{
        "message_id": MID, "role": "user", "content": "hello", "timestamp": 10.0,
        "session_id": SID, "session_owner": SessionOwnerConstraint(SID, BOT, USER, True),
        **updates,
    })


def stored(store):
    with store.rows.engine.connect() as conn:
        return conn.execute(select(store.rows.table)).mappings().one()


@pytest.mark.parametrize("private,owner_bot,owner_user,allowed", [
    (True, BOT, USER, True), (True, BOT, "other", False),
    (False, BOT, "other", True), (False, "other", USER, False),
    (True, "other", USER, False),
])
def test_exact_bot_and_only_applicable_private_user_predicate(store, private, owner_bot, owner_user, allowed):
    with store.rows.engine.begin() as conn:
        conn.execute(update(store.sessions).where(store.sessions.c.id == SID)
                     .values(bot_id=owner_bot, user_id=owner_user))
    store.sql.clear()
    store.commits.clear()
    constraint = SessionOwnerConstraint(SID, BOT, USER, private)
    if allowed:
        assert write(store, session_owner=constraint) is None
        assert len(store.commits) == 1
    else:
        with pytest.raises(SessionOwnerDenied):
            write(store, session_owner=constraint)
        assert not store.commits
    assert len(store.sql) == 1
    sql = store.sql[0].upper()
    assert sql.startswith("INSERT") and "SELECT" in sql and "FROM SESSIONS" in sql
    assert "ON CONFLICT" in sql and "RETURNING" in sql
    assert "FOR UPDATE" not in sql and "FOR KEY SHARE" not in sql


def test_missing_source_denies_before_commit_even_on_conflict_or_bad_metadata(store):
    write(store)
    with store.rows.engine.begin() as conn:
        conn.execute(update(store.rows.table).values(summary_metadata=["malformed"]))
        conn.execute(store.sessions.delete().where(store.sessions.c.id == OTHER_SID))
    original = dict(stored(store))
    store.sql.clear()
    store.commits.clear()
    with pytest.raises(SessionOwnerDenied):
        write(store, session_id=OTHER_SID, content="must not update",
              session_owner=SessionOwnerConstraint(OTHER_SID, BOT, USER, True))
    assert not store.commits and len(store.sql) == 1
    assert dict(stored(store)) == original


def test_conflict_retry_keeps_stored_identity_and_optional_fields(store):
    author = AuthorReference("user", USER)
    write(store, attachments=[{"asset_id": "old"}], reasoning="old", author=author)
    before = dict(stored(store))
    write(store, role="assistant", timestamp=20.0, content="edited")
    after = dict(stored(store))
    for key in ("id", "role", "session_id", "created_at", "timestamp", "attachments",
                "reasoning", "author_entity_type", "author_entity_id"):
        assert after[key] == before[key]
    assert after["content"] == "edited"
    write(store, attachments=[], reasoning="", author=AuthorReference("bot", BOT))
    after = dict(stored(store))
    assert after["attachments"] == [] and after["reasoning"] == ""
    assert (after["author_entity_type"], after["author_entity_id"]) == ("bot", BOT)


@pytest.mark.parametrize("stored_owner", [(BOT, USER), (BOT, "other"), ("other", USER), None])
def test_a_reused_id_never_updates_a_row_outside_the_written_session(store, stored_owner):
    """The writer's own session is valid; the row stored under the id is in another one."""
    write(store, content="theirs")
    with store.rows.engine.begin() as conn:
        this = store.sessions.c.id == SID
        if stored_owner is None:
            conn.execute(store.sessions.delete().where(this))
        else:
            conn.execute(update(store.sessions).where(this).values(
                bot_id=stored_owner[0], user_id=stored_owner[1]))
    before = dict(stored(store))
    store.commits.clear()
    with pytest.raises(SessionOwnerDenied):
        write(store, content="overwritten", session_id=OTHER_SID,
              session_owner=SessionOwnerConstraint(OTHER_SID, BOT, USER, True))
    assert not store.commits and dict(stored(store)) == before


def test_assistant_retry_with_null_metadata_is_not_missing_source(store):
    write(store, role="assistant")  # null summary metadata is still one row
    write(store, role="user", timestamp=30.0)
    assert stored(store)["timestamp"] == 30.0


def test_malformed_constraint_is_denied_and_blank_text_is_never_written(store):
    for updates in ({"session_id": OTHER_SID}, {"content": " ", "session_id": OTHER_SID},
                    {"session_owner": {"session_id": SID}}):
        with pytest.raises(SessionOwnerDenied):
            write(store, **updates)
    assert write(store, content=" ") is None
    assert write(store, content="", session_owner=None) is None
    assert not store.sql and not store.commits


def test_postgresql_compilation_retains_inherited_default_and_conflict_target(store, monkeypatch):
    execution = Mock()
    execution.execute.return_value.first.return_value = (None,)
    context = MagicMock()
    context.__enter__.return_value = execution
    context.__exit__.return_value = False
    monkeypatch.setattr(message_store, "Session", lambda engine: context)
    pg_store = MessageRowStore(SimpleNamespace(dialect=postgresql.dialect()), store.rows.table, "partition")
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


def test_unconstrained_sqlite_stays_plain_upsert_without_sessions_read(store):
    assert write(store, session_owner=None) is None
    assert len(store.sql) == 1
    assert "FROM sessions" not in store.sql[0]
    assert "ON CONFLICT (id)" in store.sql[0]


def test_manager_write_is_refused_when_its_session_is_gone(store):
    """The manager builds the constraint itself, and a retry cannot revive a purged session."""
    backend = SimpleNamespace(bot_id=BOT, _message_rows=store.rows, ensure_schema=lambda: None)
    backend.add_message = lambda **kwargs: PostgreSQLMessageMixin.add_message(backend, **kwargs)
    manager = PostgreSQLShortTermManager.__new__(PostgreSQLShortTermManager)
    manager.bot_id, manager.user_id, manager._backend = BOT, USER, backend
    assert manager.add_message("assistant", "hello", session_id=SID, message_id=MID) == MID
    assert manager.last_write_session_id == SID
    assert len(store.sql) == 1 and "FROM sessions" in store.sql[0]
    with store.rows.engine.begin() as conn:
        conn.execute(store.sessions.delete().where(store.sessions.c.id == SID))
    store.commits.clear()
    with pytest.raises(SessionOwnerDenied) as refused:
        manager.add_message("assistant", "stale", session_id=SID, message_id=MID)
    assert str(refused.value) and SID not in str(refused.value)  # a reason, without the id
    assert not store.commits
    assert stored(store)["content"] == "hello"
