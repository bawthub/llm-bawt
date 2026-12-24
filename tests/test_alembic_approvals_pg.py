"""TASK-3977: revision 0024 owns the approval tables, on new and existing installs."""

from __future__ import annotations

import pytest
from sqlalchemy.exc import IntegrityError

from tests.full_store_fixture import load_previous_release
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import HEAD, make_db  # noqa: F401
from tests.test_alembic_turn_logs_pg import assert_same, owned

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]

REQUEST = {
    "bot_id": "helper", "user_id": "sam", "turn_id": "t", "trigger_message_id": "m",
    "session_key": "helper:sam", "backend": "claude-code", "tool_name": "ops_run", "tool_arguments_json": "{}",
    "subject": "s", "grant_key": "g", "severity": "high", "prompt": "p", "status": "pending",
    "request_kind": "mcp", "tool_use_id": "tu", "mcp_server": "bawthub", "invocation_hash": "a" * 64,
    "caller_context_json": "{}", "continuation_capable": True, "operations_snapshot_json": "{}",
}


def _request(conn, request_id: str, **over) -> None:
    row = {"id": request_id, **REQUEST, **over}
    conn.exec_driver_sql(
        f"INSERT INTO tool_approval_requests (created_at, {', '.join(row)})"
        f" VALUES (now(), {', '.join(f'%({name})s' for name in row)})", row)


def _column(engine, sql: str) -> list:
    with engine.connect() as conn:
        return list(conn.exec_driver_sql(sql).scalars())


@pytest.fixture
def revision():
    return alembic_state._script().get_revision("0024_approvals").module


@pytest.fixture
def expected(make_db, revision):  # noqa: F811
    fresh = make_db()
    assert alembic_state.upgrade_on_startup(fresh) == HEAD
    return owned(fresh, revision.TABLES)


@pytest.fixture
def existing(make_db, expected):  # noqa: F811
    engine = make_db()
    load_previous_release(engine)
    return engine


def test_the_previous_release_already_has_the_same_tables(existing, revision, expected):
    before = owned(existing, revision.TABLES)
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert_same(before, expected)
    assert_same(owned(existing, revision.TABLES), expected)


def test_missing_columns_indexes_and_check_are_added_and_rows_stay(existing, revision, expected):
    with existing.begin() as conn:
        conn.exec_driver_sql(f"ALTER TABLE tool_approval_requests DROP CONSTRAINT {revision.ROUTABLE}")
        _request(conn, "old", request_kind="harness", status="approved")
        for table, columns in revision.ADDED_COLUMNS.items():
            conn.exec_driver_sql(f"ALTER TABLE {table} " + ", ".join(f"DROP COLUMN {name}" for name in columns))
        for index in revision.INDEXES:
            conn.exec_driver_sql(f"DROP INDEX IF EXISTS {index}")

    assert alembic_state.upgrade_on_startup(existing) == HEAD

    assert_same(owned(existing, revision.TABLES), expected)
    assert _column(existing, "SELECT status || ' ' || request_kind || ' ' || grant_state"
                             " FROM tool_approval_requests") == ["approved harness pending"]


@pytest.mark.parametrize("unvalidated", [False, True])
def test_requests_nothing_could_carry_out_are_closed_before_the_check(existing, revision, unvalidated):
    with existing.begin() as conn:
        conn.exec_driver_sql(f"ALTER TABLE tool_approval_requests DROP CONSTRAINT {revision.ROUTABLE}")
        _request(conn, "good")
        _request(conn, "no-bot", bot_id=" Unknown ")
        _request(conn, "no-hash", invocation_hash=None)
        _request(conn, "no-reply", continuation_capable=False)
        _request(conn, "decided", bot_id="unknown", status="denied")
        _request(conn, "harness", request_kind="harness", tool_use_id=None)
        if unvalidated:
            conn.exec_driver_sql(
                f"ALTER TABLE tool_approval_requests ADD CONSTRAINT {revision.ROUTABLE} CHECK"
                f" (request_kind <> 'mcp' OR status <> 'pending' OR NOT ({revision.UNROUTABLE})) NOT VALID")

    assert alembic_state.upgrade_on_startup(existing) == HEAD

    assert _column(existing, "SELECT id || ' ' || status FROM tool_approval_requests ORDER BY id") == [
        "decided denied", "good pending", "harness pending", "no-bot superseded", "no-hash superseded",
        "no-reply superseded"]
    assert _column(existing, "SELECT convalidated FROM pg_constraint"
                             f" WHERE conname = '{revision.ROUTABLE}'") == [True]
    with pytest.raises(IntegrityError, match=revision.ROUTABLE), existing.begin() as conn:
        _request(conn, "new", turn_id="")


def test_cards_already_waiting_when_notices_arrive_notify_nobody(existing):
    with existing.begin() as conn:
        conn.exec_driver_sql("DROP TABLE approval_approver_fanout")
        conn.exec_driver_sql("DELETE FROM bot_profiles")
        conn.exec_driver_sql(
            "INSERT INTO bot_profiles (slug, name, description, system_prompt, requires_memory, voice_optimized,"
            " uses_tools, uses_search, uses_home_assistant, created_at, updated_at)"
            " SELECT slug, slug, '', '', false, false, false, false, false, now(), now()"
            " FROM unnest(ARRAY['helper', 'peer']) slug")
        _request(conn, "waiting")
        _request(conn, "decided", status="denied")
        _request(conn, "not-ops", tool_name="other")

    assert alembic_state.upgrade_on_startup(existing) == HEAD

    assert _column(existing, "SELECT request_id || ' ' || approver_bot_id || ' ' || user_id || ' ' || state"
                             " FROM approval_approver_fanout ORDER BY approver_bot_id") == [
        "waiting helper sam baseline", "waiting peer sam baseline"]
