"""TASK-3977: revision 0020 owns the turn log tables on existing installs too."""

from __future__ import annotations

import pytest
from sqlalchemy import text

from tests.full_store_fixture import load_previous_release
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import HEAD, make_db  # noqa: F401

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]


QUERIES = {
    "columns": "SELECT table_name, column_name, data_type, character_maximum_length, is_nullable, column_default"
               " FROM information_schema.columns WHERE table_schema = 'public' AND table_name = ANY(:t)",
    "indexes": "SELECT tablename, indexname, indexdef FROM pg_indexes"
               " WHERE schemaname = 'public' AND tablename = ANY(:t)",
    "constraints": "SELECT conrelid::regclass::text, conname, pg_get_constraintdef(oid) FROM pg_constraint"
                   " WHERE conrelid::regclass::text = ANY(:t)",
    "options": "SELECT relname, reloptions::text FROM pg_class"
               " WHERE relnamespace = 'public'::regnamespace AND relname = ANY(:t)",
}


def owned(engine, tables) -> dict:
    with engine.connect() as conn:
        return {name: set(map(tuple, conn.execute(text(sql), {"t": list(tables)})))
                for name, sql in QUERIES.items()}


def assert_same(found: dict, expected: dict) -> None:
    drift = [f"{sign} {str(row)[:600]}" for name in QUERIES
             for sign, rows in (("extra", found[name] - expected[name]), ("missing", expected[name] - found[name]))
             for row in sorted(rows, key=str)]
    assert not drift, "\n".join(drift)


@pytest.fixture
def revision():
    return alembic_state._script().get_revision("0020_turn_logs").module


def test_fresh_and_previous_release_end_with_the_same_tables(make_db, revision):  # noqa: F811
    fresh = make_db()
    assert alembic_state.upgrade_on_startup(fresh) == HEAD
    expected = owned(fresh, revision.TABLES)

    existing = make_db()
    load_previous_release(existing)
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert_same(owned(existing, revision.TABLES), expected)


def test_every_later_column_and_index_reaches_an_old_table_and_its_rows_stay(make_db, revision):  # noqa: F811
    fresh = make_db()
    assert alembic_state.upgrade_on_startup(fresh) == HEAD
    expected = owned(fresh, revision.TABLES)
    engine = make_db()
    load_previous_release(engine)
    with engine.begin() as conn:
        for table, columns in revision.ADDED_COLUMNS.items():
            conn.exec_driver_sql(
                f"ALTER TABLE {table} " + ", ".join(f"DROP COLUMN {column}" for column in columns))
        for index in revision.INDEXES:
            conn.exec_driver_sql(f"DROP INDEX IF EXISTS {index}")
        for index in revision.RETIRED_INDEXES:
            table = "turn_logs" if "turn_logs" in index else "tool_call_records"
            conn.exec_driver_sql(f"CREATE INDEX IF NOT EXISTS {index} ON {table} (id)")
        conn.exec_driver_sql("ALTER TABLE tool_call_records RESET (autovacuum_vacuum_scale_factor)")
        conn.exec_driver_sql("ALTER TABLE turn_changed_files ADD COLUMN overlapping BOOLEAN,"
                             " ADD COLUMN manifest_truncated BOOLEAN")
        conn.exec_driver_sql("ALTER TABLE session_resumption_receipts ALTER COLUMN title TYPE VARCHAR(300)")
        conn.exec_driver_sql("INSERT INTO tool_call_records (tool_name, iteration, created_at)"
                             " VALUES ('legacy', 1, now())")
        conn.exec_driver_sql("INSERT INTO turn_logs (id, created_at, path, stream, status, latency_ms)"
                             " VALUES ('legacy', now(), '/', false, 'ok', 5)")

    assert alembic_state.upgrade_on_startup(engine) == HEAD

    assert_same(owned(engine, revision.TABLES), expected)
    with engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT exec_tracked FROM tool_call_records").scalar_one() is False
        assert conn.exec_driver_sql(
            "SELECT lane, ended_at IS NOT NULL FROM turn_logs").one() == ("main", True)
