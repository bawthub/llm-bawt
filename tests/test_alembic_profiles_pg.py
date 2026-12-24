"""TASK-3977: revision 0026 owns the profile and settings tables, on new and existing installs."""

from __future__ import annotations

import pytest

from llm_bawt.profiles import EntityProfile, ProfileAttribute
from llm_bawt.runtime_settings import RuntimeSetting, RuntimeSettingsStore
from tests.full_store_fixture import load_previous_release
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import HEAD, make_db  # noqa: F401
from tests.test_alembic_turn_logs_pg import assert_same, owned

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]

MODELS = (EntityProfile, ProfileAttribute, RuntimeSetting)
SYSTEM = "SELECT display_name FROM entity_profiles WHERE entity_type = 'BOT' AND entity_id = 'system'"


@pytest.fixture
def revision():
    return alembic_state._script().get_revision("0026_profiles").module


@pytest.fixture
def fresh(make_db):  # noqa: F811
    engine = make_db()
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    return engine


@pytest.fixture
def expected(fresh, revision):
    return owned(fresh, revision.TABLES)


@pytest.fixture
def existing(make_db, expected):  # noqa: F811
    engine = make_db()
    load_previous_release(engine)
    return engine


def _column(engine, sql: str) -> list:
    with engine.connect() as conn:
        return list(conn.exec_driver_sql(sql).scalars())


def test_the_previous_release_ends_with_the_same_tables(existing, revision, expected):
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert_same(owned(existing, revision.TABLES), expected)


def test_the_row_models_have_every_column_that_is_created(fresh, revision):
    assert {model.__tablename__ for model in MODELS} == set(revision.TABLES)
    for model in MODELS:
        created = _column(fresh, "SELECT attname FROM pg_attribute WHERE attnum > 0 AND NOT attisdropped"
                                 f" AND attrelid = '{model.__tablename__}'::regclass")
        assert set(created) == set(model.__table__.columns.keys())


def test_everything_added_since_the_first_release_reaches_old_tables_and_rows_stay(existing, revision, expected):
    with existing.begin() as conn:
        run = conn.exec_driver_sql
        for index in revision.INDEXES:
            run(f"DROP INDEX IF EXISTS {index}")
        for table, columns in revision.ADDED_COLUMNS.items():
            run(f"ALTER TABLE {table} " + ", ".join(f"DROP COLUMN {name}" for name in columns))
        for table in revision.TABLES:
            run(f"DELETE FROM {table}")
        run("INSERT INTO entity_profiles (entity_type, entity_id, display_name, created_at, updated_at)"
            " VALUES ('USER', 'system', 'Sam', now(), now()), ('BOT', 'helper', 'Helper', now(), now())")
        run("INSERT INTO entity_profile_attributes"
            " (entity_type, entity_id, category, key, value, confidence, created_at, updated_at)"
            " VALUES ('USER', 'sam', 'fact', 'colour', '\"green\"', 1, now(), now())")
        run("INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)"
            " VALUES ('global', '*', 'default_voice', '\"calm\"', now())")

    assert alembic_state.upgrade_on_startup(existing) == HEAD

    assert_same(owned(existing, revision.TABLES), expected)
    with existing.connect() as conn:
        run = conn.exec_driver_sql
        assert run("SELECT entity_type::text, entity_id, display_name, is_service FROM entity_profiles"
                   " ORDER BY 1, 2").all() == [
            ("BOT", "helper", "Helper", False), ("BOT", "system", "System", False), ("USER", "system", "Sam", False)]
        assert run("SELECT key, status, owner_bot_id FROM entity_profile_attributes").all() == [("colour", "live", None)]
        assert run("SELECT key, value_json FROM runtime_settings").all() == [("default_voice", '"calm"')]


def test_new_installs_get_the_system_author(fresh):
    assert _column(fresh, SYSTEM) == ["System"]


def test_a_renamed_system_author_keeps_its_name(existing):
    with existing.begin() as conn:
        conn.exec_driver_sql("DELETE FROM entity_profiles WHERE entity_type = 'BOT' AND entity_id = 'system'")
        conn.exec_driver_sql("INSERT INTO entity_profiles (entity_type, entity_id, display_name, created_at, updated_at)"
                             " VALUES ('BOT', 'system', 'Automation', now(), now())")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert _column(existing, SYSTEM) == ["Automation"]


def test_settings_save_on_a_new_install(fresh):
    store = RuntimeSettingsStore.__new__(RuntimeSettingsStore)
    store.config, store.engine = None, fresh
    store.set_value("global", "*", "default_voice", "calm")
    store.set_value("global", "*", "default_voice", "bright")
    assert store.get_scope_settings("global", "*") == {"default_voice": "bright"}
