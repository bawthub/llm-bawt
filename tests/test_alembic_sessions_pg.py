"""TASK-3977: revision 0021 owns sessions, on new and existing installs."""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from tests.full_store_fixture import load_previous_release
from tests.test_alembic_ops_store_pg import HEAD, make_db  # noqa: F401
from tests.test_alembic_turn_logs_pg import assert_same, owned

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]

INDEX = "idx_sessions_one_active_per_bot_user"


@pytest.fixture
def revision():
    return alembic_state._script().get_revision("0021_sessions").module


@pytest.fixture
def expected(make_db, revision):  # noqa: F811
    fresh = make_db()
    assert alembic_state.upgrade_on_startup(fresh) == HEAD
    return owned(fresh, revision.TABLES)


def _insert(conn, identity=None, *, bot="fixture", user=None, status="active", started="2026-01-01"):
    conn.execute(text("INSERT INTO sessions (id, bot_id, user_id, status, started_at)"
                      " VALUES (:id, :bot, :user, :status, :started)"),
                 {"id": identity or str(uuid.uuid4()), "bot": bot, "user": user, "status": status,
                  "started": started})


def test_previous_release_ends_with_the_same_tables(make_db, revision, expected):  # noqa: F811
    engine = make_db()
    load_previous_release(engine)
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    assert_same(owned(engine, revision.TABLES), expected)
    # Otherwise the revision would rebuild a correct index and archive for nothing.
    with engine.connect() as conn:
        assert conn.execute(text("SELECT pg_get_indexdef(to_regclass(:name))"),
                            {"name": INDEX}).scalar_one() == revision.ONE_ACTIVE_DEFINITION


def test_old_table_gets_later_columns_and_settled_statuses(make_db, revision, expected):  # noqa: F811
    engine = make_db()
    load_previous_release(engine)
    with engine.begin() as conn:
        conn.exec_driver_sql("DROP TABLE new_session_event_outbox")
        for index in (*revision.INDEXES, INDEX):
            conn.exec_driver_sql(f"DROP INDEX IF EXISTS {index}")
        conn.exec_driver_sql("ALTER TABLE sessions " + ", ".join(
            f"DROP COLUMN {column}" for column in revision.ADDED_COLUMNS["sessions"]))
        conn.exec_driver_sql("INSERT INTO sessions (id, bot_id, status, ended_at) VALUES"
                             " ('done', 'fixture', 'completed', '2026-01-02'),"
                             " ('old', 'fixture', 'archived', '2026-01-03')")
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    assert_same(owned(engine, revision.TABLES), expected)
    with engine.connect() as conn:
        rows = conn.exec_driver_sql(
            "SELECT id, status, archived_at = ended_at, is_private FROM sessions ORDER BY id").all()
    assert [tuple(row) for row in rows] == [("done", "archived", True, False), ("old", "archived", True, False)]


@pytest.mark.parametrize("leftover", [
    None,
    f"CREATE INDEX {INDEX} ON sessions (bot_id, user_id)",
    f"CREATE UNIQUE INDEX {INDEX} ON sessions (bot_id, user_id, id) WHERE status = 'active'",
    f"CREATE UNIQUE INDEX {INDEX} ON sessions (bot_id, user_id) NULLS NOT DISTINCT WHERE status = 'archived'",
])
def test_missing_or_wrong_index_keeps_the_newest_session_active(make_db, revision, expected, leftover):  # noqa: F811
    engine = make_db()
    load_previous_release(engine)
    with engine.begin() as conn:
        conn.exec_driver_sql(f"DROP INDEX {INDEX}")
        if leftover:
            conn.exec_driver_sql(leftover)
        for user in (None, "person"):
            _insert(conn, f"{user}-1", user=user, started="2026-01-01")
            _insert(conn, f"{user}-2", user=user, started="2026-01-02")
            _insert(conn, f"{user}-3", user=user, started="2026-01-02")  # a tie goes to the higher id
        _insert(conn, "other", bot="other")
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    assert_same(owned(engine, revision.TABLES), expected)
    with engine.connect() as conn:
        active = set(conn.exec_driver_sql("SELECT id FROM sessions WHERE status = 'active'").scalars())
        archived = conn.exec_driver_sql(
            "SELECT count(*) FROM sessions WHERE status = 'archived' AND archived_at IS NOT NULL"
            " AND ended_at IS NOT NULL").scalar_one()
    assert active == {"None-3", "person-3", "other"}
    assert archived == 4


def test_one_active_session_per_person_and_any_number_archived(make_db):  # noqa: F811
    engine = make_db()
    alembic_state.upgrade_on_startup(engine)
    with engine.begin() as conn:
        _insert(conn)
        _insert(conn, status="archived")
        _insert(conn, status="archived")
        _insert(conn, user="other")
        _insert(conn, bot="another")
    for user in (None, "other"):
        with pytest.raises(IntegrityError), engine.begin() as conn:
            _insert(conn, user=user)
