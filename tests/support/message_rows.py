"""A real message partition, SQL receipts and the stable-id write contract for its tests."""
from __future__ import annotations

from contextlib import contextmanager
import uuid

import pytest
from sqlalchemy import event, select, text, update

from llm_bawt.memory.message_store import SessionOwnerDenied
from llm_bawt.memory.postgresql import PARENT_TABLES, PostgreSQLMemoryBackend, partition_name
from llm_bawt.message_authorship import AuthorReference

ROW_SESSIONS = ("thread", "pinned-session", "other")


@pytest.fixture
def message_rows(private_app_pg):
    """The message store of a throwaway bot, with the threads its rows may name."""
    bot = f"testrows{uuid.uuid4().hex}"
    store = PostgreSQLMemoryBackend(private_app_pg, bot_id=bot)._message_rows
    with store.engine.begin() as conn:
        conn.execute(text("INSERT INTO sessions (id, bot_id, user_id, status) "
                          "VALUES (:id, :bot, 'test-user', 'archived')"),
                     [{"id": name, "bot": bot} for name in ROW_SESSIONS])
    yield store
    with store.engine.begin() as conn:
        for parent in PARENT_TABLES:
            conn.execute(text(f"DROP TABLE IF EXISTS {partition_name(parent, bot)}"))
        conn.execute(text("DELETE FROM sessions WHERE bot_id = :bot"), {"bot": bot})


class SQLReceipt(list):
    """Application statements plus separately visible driver pre-ping reads."""

    def __init__(self):
        super().__init__()
        self.pool_ping_sql = []
        self.all_statements = []


@contextmanager
def capture_sql(engine):
    statements = SQLReceipt()

    def capture(_conn, _cursor, statement, *_args):
        statements.append(statement)
        statements.all_statements.append(statement)

    original_ping = engine.dialect.do_ping

    def ping(connection):
        # psycopg2 do_ping calls cursor.execute directly, bypassing SQLAlchemy's
        # before_cursor_execute. Delegate the REAL check; do not suppress it or
        # claim zero total SELECTs from the application-event list alone.
        sql = engine.dialect._dialect_specific_select_one
        statements.pool_ping_sql.append(sql)
        statements.all_statements.append(sql)
        return original_ping(connection)

    event.listen(engine, "before_cursor_execute", capture)
    engine.dialect.do_ping = ping
    try:
        yield statements
    finally:
        engine.dialect.do_ping = original_ping
        event.remove(engine, "before_cursor_execute", capture)


def one_upsert(statements):
    assert len(statements) == 1, statements
    assert statements[0].lstrip().startswith("INSERT INTO"), statements
    assert "ON CONFLICT" in statements[0], statements
    assert statements.pool_ping_sql == ["SELECT 1"], statements.all_statements
    assert len(statements.all_statements) == 2


def row(store, message_id="stable"):
    with store.engine.connect() as conn:
        return dict(conn.execute(select(store.table).where(store.table.c.id == message_id)).mappings().one())


def check_retry_contract(store, stored_role, first_session):
    with capture_sql(store.engine) as sql:
        store.upsert(message_id="stable", role=stored_role, content="first", timestamp=10,
                     session_id=first_session, attachments=[{"asset_id": "old"}], reasoning="thought",
                     author=AuthorReference.user("first-author"))
    one_upsert(sql)
    first = row(store)
    with capture_sql(store.engine) as sql:
        store.upsert(message_id="stable", role="assistant" if stored_role == "user" else "user",
                     content="retry", timestamp=20, session_id=first_session)
    one_upsert(sql)
    retried = row(store)
    assert retried == {**first, "content": "retry", "timestamp": 10 if stored_role == "user" else 20}
    with capture_sql(store.engine) as sql:
        store.upsert(message_id="stable", role="assistant", content="final", timestamp=30,
                     session_id=first_session, attachments=[], reasoning="", author=AuthorReference.unknown())
    one_upsert(sql)
    final = row(store)
    assert final == {**retried, "content": "final", "timestamp": 10 if stored_role == "user" else 30,
                     "attachments": [], "reasoning": "", "author_entity_type": None,
                     "author_entity_id": None}
    # A write to another thread, or to none, never touches the stored row.
    for elsewhere in ("other-session", None):
        with capture_sql(store.engine) as sql, pytest.raises(SessionOwnerDenied):
            store.upsert(message_id="stable", role=stored_role, content="misdirected",
                         timestamp=40, session_id=elsewhere)
        one_upsert(sql)
        assert row(store) == final


FALSY_METADATA = [None, False, 0, 0.0, "", [], {}]
INVALID_METADATA = [True, 1, "invalid", ["invalid"]]
OBJECT_METADATA = [{"nested": {"keep": True}, "other": None}]


def check_metadata_contract(store, metadata, session):
    """A content retry never rewrites stored summary metadata, whatever its shape."""
    store.upsert(message_id="stable", role="assistant", content="first", timestamp=10,
                 session_id=session)
    with store.engine.begin() as conn:
        conn.execute(update(store.table).values(summary_metadata=metadata))
    first = row(store)
    with capture_sql(store.engine) as sql:
        store.upsert(message_id="stable", role="user", content="retry", timestamp=20,
                     session_id=session)
    one_upsert(sql)
    assert row(store) == {**first, "content": "retry", "timestamp": 20}
