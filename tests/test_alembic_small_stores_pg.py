"""TASK-3977: revision 0037 owns the small stores' tables, on new and existing installs."""

from __future__ import annotations

import pytest
from sqlmodel import SQLModel

from llm_bawt.prompts.registry import PromptTemplate, PromptTemplateVersion
from tests.full_store_fixture import load_previous_release
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.store_tables import STORES
from tests.test_alembic_ops_store_pg import HEAD, make_db  # noqa: F401
from tests.test_alembic_turn_logs_pg import assert_same, owned

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]


@pytest.fixture
def revision():
    return alembic_state._script().get_revision("0037_small_stores").module


@pytest.fixture
def expected(make_db, revision):  # noqa: F811
    engine = make_db()
    assert alembic_state.upgrade_on_startup(engine) == HEAD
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
        # v0.1.222 made three of these at startup and the others on first use.
        for table, ddl in revision.TABLES.items():
            if run("SELECT to_regclass(%s)", (table,)).scalar() is None:
                run(ddl)
        for index in revision.INDEXES:
            run(f"DROP INDEX IF EXISTS {index}")
        for table, columns in revision.ADDED_COLUMNS.items():
            run(f"ALTER TABLE {table} " + ", ".join(f"DROP COLUMN {name}" for name in columns))
        run("CREATE INDEX IF NOT EXISTS idx_system_events_outbox ON system_events (published_at, id)")
        run("INSERT INTO agent_content_lineage (source_id, target_id) VALUES ('sender', 'receiver')")
        run("INSERT INTO bawthub_auth_secrets (name, value_enc, created_at, updated_at)"
            " VALUES ('session', 'sealed', now(), now())")
        run("INSERT INTO prompt_templates (key, scope_type, scope_id, format, body, created_at, updated_at)"
            " VALUES ('greeting', 'global', '*', 'text', 'Hello', now(), now())")

    assert alembic_state.upgrade_on_startup(engine) == HEAD

    assert_same(owned(engine, revision.TABLES), expected)
    with engine.connect() as conn:
        run = conn.exec_driver_sql
        assert run("SELECT to_regclass('idx_system_events_outbox')").scalar() is None
        # "legacy" never lifts a write hold, so an old edge keeps passing exposure on.
        assert run("SELECT source_id, target_id, purpose FROM agent_content_lineage").all() == [
            ("sender", "receiver", "legacy")]
        assert run("SELECT name, value_enc, expires_at FROM bawthub_auth_secrets").all() == [
            ("session", "sealed", None)]
        assert run("SELECT body FROM prompt_templates WHERE key = 'greeting'").all() == [("Hello",)]


def test_the_row_models_match_what_is_created(make_db, revision):  # noqa: F811
    engine = make_db()
    alembic_state.upgrade_on_startup(engine)
    tables = {name: table for store in STORES for name, table in store._metadata.tables.items()}
    for model in (PromptTemplate, PromptTemplateVersion):
        tables[model.__tablename__] = SQLModel.metadata.tables[model.__tablename__]
    assert set(tables) == set(revision.TABLES)
    with engine.connect() as conn:
        for name, table in tables.items():
            created = conn.exec_driver_sql(
                "SELECT attname, attnotnull FROM pg_attribute WHERE attnum > 0 AND NOT attisdropped"
                " AND attrelid = %s::regclass", (name,)).all()
            assert dict(map(tuple, created)) == {c.name: not c.nullable for c in table.columns}, name
            indexes = set(conn.exec_driver_sql(
                "SELECT indexname FROM pg_indexes WHERE tablename = %s", (name,)).scalars())
            assert {index.name for index in table.indexes} <= indexes, name
