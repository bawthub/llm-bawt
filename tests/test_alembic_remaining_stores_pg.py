"""TASK-3977: revision 0039 owns the last runtime-created tables, on new and existing installs."""

from __future__ import annotations

import pytest

from llm_bawt import vault_import
from llm_bawt.service.bot_admin_access import BotAdminCall
from llm_bawt.sessions.commit_authoring_turns import CommitAuthoringTurn
from tests.full_store_fixture import load_previous_release
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import HEAD, make_db  # noqa: F401
from tests.test_alembic_turn_logs_pg import assert_same, owned

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]


@pytest.fixture
def revision():
    return alembic_state._script().get_revision("0039_remaining_stores").module


@pytest.fixture
def expected(make_db, revision):  # noqa: F811
    engine = make_db()
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    with engine.connect() as conn:
        assert conn.exec_driver_sql(
            "SELECT id, kind, processed_at IS NOT NULL FROM task_chain_events").all() == [("*epoch*", "epoch", True)]
    return owned(engine, revision.TABLES)


def test_the_previous_release_ends_with_the_same_tables(make_db, revision, expected):  # noqa: F811
    engine = make_db()
    load_previous_release(engine)
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    assert_same(owned(engine, revision.TABLES), expected)


def test_an_early_install_gets_everything_added_since_and_keeps_its_rows(make_db, revision, expected):  # noqa: F811
    engine = make_db()
    load_previous_release(engine)
    with engine.begin() as conn:
        run = conn.exec_driver_sql
        # The release made most of these on first use.
        for table, ddl in revision.TABLES.items():
            if run("SELECT to_regclass(%s)", (table,)).scalar() is None:
                run(ddl)
        for index in revision.INDEXES:
            run(f"DROP INDEX IF EXISTS {index}")
        run("ALTER TABLE remote_installs DROP COLUMN account")
        run("ALTER TABLE skill_assignments DROP CONSTRAINT skill_assignments_scope_vocab,"
            " ADD CONSTRAINT skill_assignments_scope_type_check CHECK (scope_type IN ('bot', 'tag'))")
        run("INSERT INTO task_chain_events (id, kind, processed_at) VALUES ('*epoch*', 'epoch', '2026-01-02')"
            " ON CONFLICT (id) DO UPDATE SET processed_at = EXCLUDED.processed_at")
        run("INSERT INTO remote_installs (install_id, name) VALUES ('peer', 'Sample peer')")
        run("INSERT INTO skill_assignments (scope_type, scope_id, skill_ref, mode)"
            " VALUES ('bot', 'sample', 'alpha', 'disable')")
        run("INSERT INTO vault_import_ledger (name, source_sha256, outcome, at)"
            " VALUES ('SAMPLE_KEY', 'abc', 'unmapped', now())")

    assert alembic_state.upgrade_on_startup(engine) == HEAD

    assert_same(owned(engine, revision.TABLES), expected)
    with engine.begin() as conn:
        run = conn.exec_driver_sql
        # A later first-run time would hide events that already happened.
        assert run("SELECT processed_at::date::text FROM task_chain_events").scalars().all() == ["2026-01-02"]
        assert run("SELECT install_id, name, account FROM remote_installs").all() == [("peer", "Sample peer", None)]
        assert run("SELECT scope_id, skill_ref, mode FROM skill_assignments").all() == [
            ("sample", "alpha", "disable")]
        assert run("SELECT name, outcome FROM vault_import_ledger").all() == [("SAMPLE_KEY", "unmapped")]
        run("INSERT INTO skill_assignments (scope_type, scope_id, skill_ref, mode)"
            " VALUES ('global', '*', 'beta', 'inject')")


def test_the_row_models_match_what_is_created(make_db, revision):  # noqa: F811
    engine = make_db()
    alembic_state.upgrade_on_startup(engine)
    with engine.connect() as conn:
        for table in (CommitAuthoringTurn.__table__, BotAdminCall.__table__, vault_import.ledger):
            created = conn.exec_driver_sql(
                "SELECT attname, attnotnull FROM pg_attribute WHERE attnum > 0 AND NOT attisdropped"
                " AND attrelid = %s::regclass", (table.name,)).all()
            assert dict(map(tuple, created)) == {c.name: not c.nullable for c in table.columns}, table.name
            indexes = set(conn.exec_driver_sql(
                "SELECT indexname FROM pg_indexes WHERE tablename = %s", (table.name,)).scalars())
            assert {index.name for index in table.indexes} <= indexes, table.name
