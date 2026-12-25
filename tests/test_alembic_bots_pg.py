"""TASK-3977: revision 0027 owns the bot tables, on new and existing installs."""

from __future__ import annotations

import pytest
from sqlalchemy.exc import IntegrityError

from llm_bawt.bot_tags.catalog import STARTER_ROLES
from llm_bawt.houses.retirement import RESERVATIONS
from llm_bawt.runtime_settings import BotProfile, RuntimeSettingsStore
from tests.full_store_fixture import load_previous_release
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import HEAD, make_db  # noqa: F401
from tests.test_alembic_turn_logs_pg import assert_same, owned

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]

INSERT_BOT = ("INSERT INTO bot_profiles (slug, name, description, system_prompt, requires_memory, voice_optimized,"
              " uses_tools, uses_search, uses_home_assistant, created_at, updated_at)"
              " VALUES ('{}', 'Helper', '', '', true, false, true, false, false, now(), now())")
ROLES = "SELECT slug FROM bot_tag_catalog WHERE kind = 'role' ORDER BY slug"


@pytest.fixture
def revision():
    return alembic_state._script().get_revision("0027_bots").module


@pytest.fixture
def without_setup(monkeypatch, tmp_path):
    """An install whose release ships no Setup catalog gets the starter roles."""
    from llm_bawt.seeding import bot_presets

    monkeypatch.setattr(bot_presets, "GENERATED_CATALOG", tmp_path / "setup_catalog.json")


@pytest.fixture
def fresh(make_db, without_setup):  # noqa: F811
    engine = make_db()
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    return engine


@pytest.fixture
def expected(fresh, revision):
    return owned(fresh, revision.TABLES)


@pytest.fixture
def existing(make_db, expected):  # noqa: F811
    engine = make_db()  # replaces the fresh database, so read that one first
    load_previous_release(engine)
    return engine


def _column(engine, sql: str) -> list:
    with engine.connect() as conn:
        return list(conn.exec_driver_sql(sql).scalars())


def test_the_previous_release_ends_with_the_same_tables(existing, revision, expected):
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert_same(owned(existing, revision.TABLES), expected)


def test_the_row_models_have_every_column_that_is_created(fresh):
    for table in (BotProfile.__table__, RESERVATIONS):
        created = _column(fresh, "SELECT attname FROM pg_attribute WHERE attnum > 0 AND NOT attisdropped"
                                 f" AND attrelid = '{table.name}'::regclass")
        assert set(created) == set(table.columns.keys())


def test_everything_added_since_the_first_release_reaches_old_tables_and_rows_stay(existing, revision, expected):
    with existing.begin() as conn:
        run = conn.exec_driver_sql
        run("DROP TRIGGER bot_slug_aliases_guard ON bot_slug_aliases")
        run("DROP FUNCTION bot_slug_aliases_guard()")
        run("ALTER TABLE bot_profiles DROP CONSTRAINT fk_bot_profiles_last_session")
        run("DELETE FROM bot_slug_aliases")
        run("DELETE FROM bot_profiles")
        run("INSERT INTO bot_tag_catalog (slug, name, kind) VALUES ('fixture_role', 'Fixture', 'role')")
        run(INSERT_BOT.format("helper"))
        run("INSERT INTO bot_profile_tags (bot_slug, tag_slug) VALUES ('helper', 'fixture_role')")
        run("SET CONSTRAINTS ALL IMMEDIATE")  # the endpoint key waits for commit, which blocks ALTER TABLE
        for table, columns in revision.ADDED_COLUMNS.items():
            run(f"ALTER TABLE {table} " + ", ".join(f"DROP COLUMN {name}" for name in columns))
        for index in (*revision.PROMPT_KEY_INDEX, *(n for t, ix in revision.INDEXES.items()
                                                    if t != "bot_profiles" for n in ix),
                      "ix_bot_profiles_prompt_override_id", "ix_bot_profiles_endpoint_id"):
            run(f"DROP INDEX IF EXISTS {index}")
        run("DROP TABLE house_retirements, bot_profile_changes")

    assert alembic_state.upgrade_on_startup(existing) == HEAD

    assert_same(owned(existing, revision.TABLES), expected)
    assert _column(existing, "SELECT slug FROM bot_profiles") == ["helper"]
    assert _column(existing, "SELECT tag_slug FROM bot_profile_tags WHERE bot_slug = 'helper'") == ["fixture_role"]


def test_new_installs_get_the_starter_roles(fresh):
    assert _column(fresh, ROLES) == sorted(role[0] for role in STARTER_ROLES)


def test_an_update_does_not_bring_removed_starter_roles_back(existing):
    assert _column(existing, ROLES) == []
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert _column(existing, ROLES) == []


def test_new_installs_enforce_the_alias_and_session_rules(fresh):
    with fresh.begin() as conn:
        conn.exec_driver_sql(INSERT_BOT.format("helper"))
        conn.exec_driver_sql("INSERT INTO bot_slug_aliases (old_slug, bot_slug) VALUES ('retired', 'helper')")
    with pytest.raises(IntegrityError, match="is a live bot"), fresh.begin() as conn:
        conn.exec_driver_sql("INSERT INTO bot_slug_aliases (old_slug, bot_slug) VALUES ('helper', 'helper')")
    with pytest.raises(IntegrityError, match="fk_bot_profiles_last_session"), fresh.begin() as conn:
        conn.exec_driver_sql("UPDATE bot_profiles SET last_session_id = 'missing' WHERE slug = 'helper'")


def test_an_old_last_session_that_is_gone_does_not_stop_the_update(existing):
    with existing.begin() as conn:
        conn.exec_driver_sql("ALTER TABLE bot_profiles DROP CONSTRAINT fk_bot_profiles_last_session")
        conn.exec_driver_sql(INSERT_BOT.format("orphan"))
        conn.exec_driver_sql("UPDATE bot_profiles SET last_session_id = 'gone' WHERE slug = 'orphan'")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert _column(existing, "SELECT last_session_id FROM bot_profiles WHERE slug = 'orphan'") == ["gone"]


def test_a_bots_old_turn_timeout_becomes_its_setting_unless_it_has_one(existing):
    """TASK-3996: only the setting is read now, so 300 would silently have become 600."""
    configs = {"number": '{"timeout_seconds": 300}', "words": '{"timeout_seconds": "900"}',
               "chosen": '{"timeout_seconds": 300}', "junk": '{"timeout_seconds": "soon"}',
               "zero": '{"timeout_seconds": 0}', "none": '{"effort": "high"}'}
    with existing.begin() as conn:
        for slug, config in configs.items():
            conn.exec_driver_sql(INSERT_BOT.format(slug))
            conn.exec_driver_sql("UPDATE bot_profiles SET agent_backend_config = %s::jsonb WHERE slug = %s", (config, slug))
        conn.exec_driver_sql("INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)"
                             " VALUES ('bot', 'chosen', 'timeout_seconds', '1200', now())")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    settings = RuntimeSettingsStore.on_engine(existing)
    assert {slug: settings.get_scope_settings("bot", slug).get("timeout_seconds") for slug in configs} == {
        "number": 300, "words": 900, "chosen": 1200, "junk": None, "zero": None, "none": None}
