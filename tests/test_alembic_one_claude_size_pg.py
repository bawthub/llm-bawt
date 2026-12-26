"""TASK-4471: revision 0059 moves "1M" Claude models onto the plain ones and keeps every bot's limit."""

from __future__ import annotations

import json

import pytest
from sqlalchemy import text

from tests.bot_tag_fixtures import insert_bot
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import make_db  # noqa: F401

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]


@pytest.fixture
def db(make_db):  # noqa: F811
    engine = make_db()
    alembic_state.upgrade_on_startup(engine)
    with engine.begin() as conn:
        conn.exec_driver_sql("DELETE FROM bot_profiles")
        conn.exec_driver_sql("DELETE FROM models")
        conn.exec_driver_sql("DELETE FROM access_paths")
        for key in ("first", "second"):
            conn.execute(text("INSERT INTO access_paths (key, vendor, protocol, auth_mechanism)"
                              " VALUES (:key, 'anthropic', 'anthropic-messages', 'oauth')"), {"key": key})
    return engine


def _model(conn, key, compact, accesses, upstream=None, size=1_000_000) -> list[int]:
    model = conn.execute(text(
        "INSERT INTO models (key, vendor, display_name, default_context_window, compact_threshold)"
        " VALUES (:key, 'anthropic', :name, :size, :compact) RETURNING id"),
        {"key": key, "name": f"Name of {upstream or key}", "size": size, "compact": compact}).scalar_one()
    return [conn.execute(text(
        "INSERT INTO model_endpoints (model_id, access_path_id, upstream_model_id)"
        " SELECT :model, id, :upstream FROM access_paths WHERE key = :access RETURNING id"),
        {"model": model, "upstream": upstream, "access": access}).scalar_one() for access in accesses]


def _bot(conn, slug, endpoint, **columns) -> None:
    insert_bot(conn, slug, harness="claude-code", endpoint_id=endpoint, **columns)


def _setting(conn, scope, scope_id, key, value) -> None:
    conn.execute(text("INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)"
                      " VALUES (:scope, :id, :key, :value, NOW())"
                      " ON CONFLICT (scope_type, scope_id, key) DO UPDATE SET value_json = EXCLUDED.value_json"),
                 {"scope": scope, "id": scope_id, "key": key, "value": json.dumps(value)})


def _fold(engine) -> None:
    fold = alembic_state._script().get_revision("0059_one_claude_size").module.fold
    for _ in range(2):  # a second run finds nothing left to do
        with engine.begin() as conn:
            fold(conn)


def _bots(engine) -> dict:
    """slug -> (model, access, model id sent, own compact size, the model's, window)."""
    with engine.connect() as conn:
        return {row[0]: tuple(row[1:]) for row in conn.execute(text("""
            SELECT b.slug, b.default_model, a.key, COALESCE(e.upstream_model_id, m.key),
                   (SELECT value_json::int FROM runtime_settings
                     WHERE scope_type = 'bot' AND scope_id = b.slug AND key = 'agent_compact_size'),
                   m.compact_threshold, COALESCE(e.context_window_override, m.default_context_window)
              FROM bot_profiles b JOIN model_endpoints e ON e.id = b.endpoint_id
              JOIN models m ON m.id = e.model_id JOIN access_paths a ON a.id = e.access_path_id
        """))}


def _models(engine) -> dict:
    with engine.connect() as conn:
        return {row[0]: tuple(row[1:]) for row in conn.execute(text(
            "SELECT key, display_name, default_context_window FROM models"))}


def test_bots_move_to_the_plain_model_with_the_limit_they_had(db):
    with db.begin() as conn:
        plain = _model(conn, "claude-opus-5-6", 250_000, ["first", "second"], size=200_000)
        twin = _model(conn, "claude-opus-5-6-1m", 500_000, ["first", "second"], "claude-opus-5-6[1m]")
        _bot(conn, "stays", plain[1], secondary_endpoint_id=twin[0])
        _bot(conn, "one", twin[0])
        _bot(conn, "two", twin[1], agent_backend_config={"subagent_model": "claude-opus-5-6-1m"})
        _setting(conn, "global", "*", "maintenance_model", "claude-opus-5-6-1m")
        _setting(conn, "global", "*", "summarization_job", {"model": "claude-opus-5-6-1m@second", "size": 4})
        _setting(conn, "bot", "one", "note", "about claude-opus-5-6-1m")
    _fold(db)
    assert _bots(db) == {
        "stays": ("claude-opus-5-6", "second", "claude-opus-5-6", None, 250_000, 1_000_000),
        "one": ("claude-opus-5-6", "first", "claude-opus-5-6", 500_000, 250_000, 1_000_000),
        "two": ("claude-opus-5-6", "second", "claude-opus-5-6", 500_000, 250_000, 1_000_000),
    }
    assert _models(db) == {"claude-opus-5-6": ("Name of claude-opus-5-6", 200_000)}
    with db.connect() as conn:
        assert conn.execute(text("SELECT secondary_endpoint_id FROM bot_profiles WHERE slug = 'stays'")).scalar() == plain[0]
        assert conn.execute(text(
            "SELECT agent_backend_config->>'subagent_model' FROM bot_profiles WHERE slug = 'two'")).scalar() == "claude-opus-5-6"
        values = {key: json.loads(value) for key, value in conn.execute(text(
            "SELECT key, value_json FROM runtime_settings WHERE key IN ('maintenance_model', 'summarization_job', 'note')"))}
    assert values == {"maintenance_model": "claude-opus-5-6@first",
                      "summarization_job": {"model": "claude-opus-5-6@second", "size": 4},
                      "note": "about claude-opus-5-6-1m"}


def test_without_a_plain_model_the_twin_becomes_it(db):
    with db.begin() as conn:
        first, second = _model(conn, "my-opus", 500_000, ["first", "second"], "claude-opus-5-6[1m]")
        _bot(conn, "one", first)
        _bot(conn, "two", second)
    _fold(db)
    assert _bots(db) == {
        "one": ("claude-opus-5-6", "first", "claude-opus-5-6", None, 500_000, 1_000_000),
        "two": ("claude-opus-5-6", "second", "claude-opus-5-6", None, 500_000, 1_000_000),
    }
    assert _models(db) == {"claude-opus-5-6": ("Name of claude-opus-5-6", 1_000_000)}


def test_a_plain_model_on_another_account_takes_the_endpoint_over(db):
    with db.begin() as conn:
        _model(conn, "claude-opus-5-6", None, ["first"])
        endpoint, = _model(conn, "claude-opus-5-6-1m", None, ["second"], "claude-opus-5-6[1m]")
        _bot(conn, "one", endpoint)
    _fold(db)
    assert _bots(db) == {"one": ("claude-opus-5-6", "second", "claude-opus-5-6", None, None, 1_000_000)}
    assert list(_models(db)) == ["claude-opus-5-6"]


@pytest.mark.parametrize("shared, plain, twin, kept", [
    (None, 250_000, None, 200_000),   # the twin followed the default
    (300_000, 250_000, None, 300_000),
    (300_000, None, 300_000, None),   # same limit either way
    (0, 250_000, None, 0),            # no limit stays no limit
    (300_000, None, 500_000, 500_000),
])
def test_only_a_limit_that_would_change_is_written_down(db, shared, plain, twin, kept):
    with db.begin() as conn:
        conn.execute(text("DELETE FROM runtime_settings WHERE key = 'agent_compact_threshold'"))
        if shared is not None:
            _setting(conn, "global", "*", "agent_compact_threshold", shared)
        _model(conn, "claude-opus-5-6", plain, ["first"])
        endpoint, = _model(conn, "claude-opus-5-6-1m", twin, ["first"], "claude-opus-5-6[1m]")
        _bot(conn, "one", endpoint)
    _fold(db)
    assert _bots(db)["one"][3] == kept


def test_models_that_need_their_1m_id_stay(db):
    with db.begin() as conn:
        for key in ("claude-opus-4-6[1m]", "claude-sonnet-4-6[1m]", "opus[1m]"):
            _model(conn, key, None, ["first"])
    before = _models(db)
    _fold(db)
    assert _models(db) == before


def test_a_twin_saved_with_a_smaller_window_keeps_the_limit_it_ran_with(db):
    with db.begin() as conn:
        _model(conn, "claude-opus-5-6", 500_000, ["first"])
        endpoint, = _model(conn, "claude-opus-5-6-1m", 500_000, ["first"], "claude-opus-5-6[1m]", size=200_000)
        _bot(conn, "one", endpoint)
    _fold(db)
    assert _bots(db)["one"][3:] == (None, 500_000, 1_000_000)


@pytest.mark.parametrize("own", [False, True])  # the window is on the twin's model, or on its endpoint
@pytest.mark.parametrize("plain", [200_000, 1_000_000])
@pytest.mark.parametrize("access", ["first", "second"])
def test_a_window_saved_too_small_never_holds_a_kept_size_down(db, access, plain, own):
    """Claude Code and the fresh-session check only ever got the compact size."""
    with db.begin() as conn:
        _model(conn, "claude-opus-5-6", 250_000, [access], size=plain)
        endpoint, = _model(conn, "claude-opus-5-6-1m", 500_000, ["first"], "claude-opus-5-6[1m]",
                           size=1_000_000 if own else 200_000)
        if own:
            conn.execute(text("UPDATE model_endpoints SET context_window_override = 200000 WHERE id = :id"), {"id": endpoint})
        _bot(conn, "one", endpoint)
    _fold(db)
    assert _bots(db)["one"][3:] == (500_000, 250_000, 1_000_000)


def test_an_unused_twin_changes_nothing_for_the_plain_models_bots(db):
    with db.begin() as conn:
        endpoint, = _model(conn, "claude-opus-5-6", 250_000, ["first"], size=200_000)
        _model(conn, "claude-opus-5-6-1m", 500_000, ["first"], "claude-opus-5-6[1m]")
        _bot(conn, "one", endpoint)
    _fold(db)
    assert _bots(db)["one"][3:] == (None, 250_000, 200_000)


def test_a_custom_name_beside_a_plain_name_that_sends_the_1m_id(db):
    with db.begin() as conn:
        custom, = _model(conn, "my-opus", 500_000, ["first"], "claude-opus-5-6[1m]")
        named, = _model(conn, "claude-opus-5-6", 250_000, ["first"], "claude-opus-5-6[1m]")
        _bot(conn, "one", custom)
        _bot(conn, "two", named)
    _fold(db)
    assert _bots(db) == {
        "one": ("claude-opus-5-6", "first", "claude-opus-5-6", 500_000, 250_000, 1_000_000),
        "two": ("claude-opus-5-6", "first", "claude-opus-5-6", None, 250_000, 1_000_000),
    }


def test_a_plain_name_that_sends_another_model_is_left_alone(db):
    with db.begin() as conn:
        _model(conn, "claude-opus-5-6", 250_000, ["first"], "claude-opus-5-5")
        twin, = _model(conn, "my-opus", 500_000, ["first"], "claude-opus-5-6[1m]")
        _bot(conn, "one", twin)
    _fold(db)
    assert _bots(db) == {"one": ("my-opus", "first", "claude-opus-5-6", None, 500_000, 1_000_000)}


def test_a_helper_model_becomes_the_id_claude_knows_not_the_catalog_name(db):
    with db.begin() as conn:
        endpoint, = _model(conn, "my-opus", 250_000, ["first"], "claude-opus-5-6")
        _model(conn, "my-big-opus", 500_000, ["first"], "claude-opus-5-6[1m]")
        _bot(conn, "one", endpoint, agent_backend_config={"subagent_model": "claude-opus-5-6[1m]"})
        _setting(conn, "global", "*", "maintenance_model", "my-big-opus")
    _fold(db)
    with db.connect() as conn:
        assert conn.execute(text("SELECT agent_backend_config->>'subagent_model' FROM bot_profiles")).scalar() == "claude-opus-5-6"
        assert json.loads(conn.execute(text(
            "SELECT value_json FROM runtime_settings WHERE key = 'maintenance_model'")).scalar_one()) == "my-opus@first"
