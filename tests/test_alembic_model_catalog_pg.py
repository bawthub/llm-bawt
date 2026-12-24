"""TASK-3977: revision 0028 owns the model catalog tables, on new and existing installs."""

from __future__ import annotations

import pytest
from sqlalchemy import text

from tests.bot_tag_fixtures import insert_bot
from tests.full_store_fixture import load_previous_release
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import HEAD, make_db  # noqa: F401
from tests.test_alembic_turn_logs_pg import assert_same, owned

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]

TABLES = ("models", "access_paths", "model_endpoints", "bot_profiles")
TRIGGERS = """
    SELECT t.tgname, pg_get_triggerdef(t.oid), t.tgenabled, p.prosrc
    FROM pg_trigger t JOIN pg_proc p ON p.oid = t.tgfoid
    WHERE t.tgrelid = 'bot_profiles'::regclass AND NOT t.tgisinternal
"""
# What the first releases had: one flat model table beside the catalog, a
# looser link from the bots, and an older trigger that filled it in.
FIRST_RELEASE = (
    "DROP TRIGGER bot_profiles_model_endpoint_check ON bot_profiles",
    "DROP FUNCTION bot_profiles_check_model_endpoint()",
    "ALTER TABLE bot_profiles DROP CONSTRAINT bot_profiles_endpoint_fk, DROP CONSTRAINT bot_profiles_harness_check,"
    " ALTER COLUMN harness DROP NOT NULL, ALTER COLUMN harness DROP DEFAULT",
    "ALTER TABLE bot_profiles ADD CONSTRAINT bot_profiles_harness_check"
    " CHECK (harness IN ('chat','claude-code','codex','claude-proxy','openclaw')),"
    " ADD CONSTRAINT bot_profiles_endpoint_fk FOREIGN KEY (endpoint_id) REFERENCES model_endpoints (id)"
    " ON UPDATE CASCADE ON DELETE SET NULL DEFERRABLE INITIALLY DEFERRED",
    "DROP INDEX idx_bot_profiles_endpoint_id, idx_model_endpoints_model_id, idx_model_endpoints_access_path_id",
    "ALTER TABLE models DROP COLUMN compact_threshold, DROP COLUMN pricing_threshold",
    "ALTER TABLE access_paths DROP COLUMN system_prompt_overrides",
    "ALTER TABLE model_endpoints ADD COLUMN legacy_type VARCHAR(64)",
    "CREATE TABLE model_definitions (id SERIAL PRIMARY KEY, alias VARCHAR(128) UNIQUE)",
    "INSERT INTO model_definitions (alias) VALUES ('fixture-model')",
    "CREATE VIEW model_definitions_compat AS SELECT id, legacy_type FROM model_endpoints",
    "INSERT INTO models (key, vendor, display_name, default_context_window)"
    " VALUES ('fixture-model', 'fixture', 'Fixture', 1000)",
    "INSERT INTO access_paths (key, vendor, protocol, auth_mechanism)"
    " VALUES ('fixture-path', 'fixture', 'anthropic-messages', 'api-key')",
    "INSERT INTO model_endpoints (model_id, access_path_id) SELECT m.id, a.id FROM models m, access_paths a"
    " WHERE m.key = 'fixture-model' AND a.key = 'fixture-path'",
)
OLD_TRIGGER = (
    "CREATE FUNCTION bot_profiles_check_model_backend() RETURNS trigger LANGUAGE plpgsql"
    " AS $$ BEGIN RAISE EXCEPTION 'the old trigger ran'; END $$",
    "CREATE TRIGGER bot_profiles_model_backend_check BEFORE INSERT OR UPDATE ON bot_profiles"
    " FOR EACH ROW EXECUTE FUNCTION bot_profiles_check_model_backend()",
)


def _state(engine) -> tuple[dict, list]:
    with engine.connect() as conn:
        return owned(engine, TABLES), list(map(tuple, conn.execute(text(TRIGGERS))))


@pytest.fixture
def expected(make_db):  # noqa: F811
    fresh = make_db()
    assert alembic_state.upgrade_on_startup(fresh) == HEAD
    return _state(fresh)


@pytest.fixture
def existing(make_db, expected):  # noqa: F811
    engine = make_db()  # replaces the fresh database, so read that one first
    load_previous_release(engine)
    return engine


def _as_first_release(engine, *bots: dict) -> None:
    with engine.begin() as conn:
        conn.exec_driver_sql("DELETE FROM bot_slug_aliases")
        conn.exec_driver_sql("DELETE FROM bot_profiles")
        for statement in FIRST_RELEASE:
            conn.exec_driver_sql(statement)
        for bot in bots:
            insert_bot(conn, **bot)
            conn.execute(text("UPDATE bot_profiles SET harness = :harness WHERE slug = :slug"),
                         {"slug": bot["slug"], "harness": bot.get("harness")})
    with engine.begin() as conn:
        for statement in OLD_TRIGGER:
            conn.exec_driver_sql(statement)


def _assert_state(engine, expected) -> None:
    tables, triggers = _state(engine)
    assert_same(tables, expected[0])
    assert triggers == expected[1]


def test_the_previous_release_already_has_all_of_it(existing, expected):
    _assert_state(existing, expected)  # nothing to change, and v0.1.222 still recognises its trigger
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    _assert_state(existing, expected)


@pytest.mark.parametrize("damage", [
    "ALTER TABLE bot_profiles DISABLE TRIGGER bot_profiles_model_endpoint_check",
    "CREATE OR REPLACE TRIGGER bot_profiles_model_endpoint_check BEFORE INSERT ON bot_profiles"
    " FOR EACH ROW EXECUTE FUNCTION bot_profiles_check_model_endpoint()",
])
def test_an_endpoint_trigger_that_is_off_or_altered_is_put_right(existing, expected, damage):
    with existing.begin() as conn:
        conn.exec_driver_sql(damage)
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    _assert_state(existing, expected)


def test_an_install_from_the_first_releases_is_brought_up_and_its_bots_repaired(existing, expected):
    _as_first_release(
        existing,
        {"slug": "agent", "agent_backend": "claude-code", "default_model": "fixture-model"},
        {"slug": "talker", "default_model": "fixture-model"},
        {"slug": "outside", "agent_backend": "codex"},
    )
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    _assert_state(existing, expected)
    with existing.connect() as conn:
        bots = conn.execute(text("""
            SELECT b.slug, b.harness, b.agent_backend, b.default_model, a.key
            FROM bot_profiles b LEFT JOIN model_endpoints e ON e.id = b.endpoint_id
            LEFT JOIN access_paths a ON a.id = e.access_path_id ORDER BY b.slug
        """)).all()
        flat = conn.execute(text("""
            SELECT to_regclass('model_definitions'), to_regclass('model_definitions_compat'),
                   to_regprocedure('bot_profiles_check_model_backend()')
        """)).one()
    assert [tuple(bot) for bot in bots] == [
        ("agent", "claude-proxy", "claude-code", "fixture-model", "fixture-path"),
        ("outside", "codex", "codex", None, None),
        ("talker", "chat", None, "fixture-model", "fixture-path"),
    ]
    assert tuple(flat) == (None, None, None)


@pytest.mark.parametrize("bot, message", [
    ({"slug": "lost", "default_model": "gone"}, "bot lost: model 'gone' has no normalized endpoint"),
    ({"slug": "claw", "harness": "openclaw", "agent_backend": "openclaw"}, "removed 'openclaw' harness: claw"),
])
def test_a_bot_that_cannot_be_placed_stops_the_upgrade_with_nothing_dropped(existing, bot, message):
    _as_first_release(existing, bot)
    with pytest.raises(RuntimeError, match=message):
        alembic_state.upgrade_on_startup(existing)
    with existing.connect() as conn:
        assert conn.execute(text("SELECT alias FROM model_definitions")).scalars().all() == ["fixture-model"]
        assert conn.execute(text("SELECT slug FROM bot_profiles")).scalars().all() == [bot["slug"]]
