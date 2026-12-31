"""TASK-3977: revisions own the working memory, Playground, utility usage and balance tables."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from sqlalchemy import text

from llm_bawt.playground.store import metadata as playground_models
from tests.full_store_fixture import load_previous_release
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import HEAD, make_db, revision_module, stamp  # noqa: F401
from tests.test_alembic_turn_logs_pg import assert_same, owned

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]

PLAYGROUND = ("playground_artifacts", "playground_retired_blobs", "playground_saves", "playground_versions")
WORKING_MEMORY = ("working_memory_namespaces", "working_memory_items", "working_memory_task_suppressions",
                  "working_memory_task_purge_audit", "working_memory_changes")
OWNED = (*WORKING_MEMORY, *PLAYGROUND, "utility_usage", "api_balances", "api_balance_ledger")
ANCHOR_AT = datetime(2026, 7, 1, 12, tzinfo=timezone.utc)
ANCHOR = {"amount_usd": "157", "as_of": ANCHOR_AT.isoformat()}


@pytest.fixture
def expected(make_db):  # noqa: F811
    engine = make_db()
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    tables = owned(engine, OWNED)
    with engine.connect() as conn:
        for name in OWNED:
            assert conn.execute(text("SELECT to_regclass(:n)"), {"n": name}).scalar(), name
    return tables


def _turn(conn, turn_id, usage, *, at=ANCHOR_AT + timedelta(hours=1), ended=True):
    conn.execute(text(
        "INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, user_prompt,"
        " ended_at, terminal_protocol_state, token_usage_json) VALUES (:id, :at, '/test', false,"
        " 'sample-bot', 'sample-user', :status, 'test', :ended, :state, :usage)"
    ), {"id": turn_id, "at": at, "ended": at if ended else None, "usage": json.dumps(usage),
        "status": "ok" if ended else "streaming", "state": "ended" if ended else "open"})


def _setting(conn, value):
    conn.execute(text(
        "INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)"
        " VALUES ('global', '*', 'anthropic_api_balance_anchor', :value, now())"), {"value": json.dumps(value)})


def _usage(cost, key="anthropic-api", **more):
    return {"access_path": {"key": key}, "total_cost_usd": cost, **more}


def test_the_previous_release_ends_with_the_same_tables(make_db, expected):  # noqa: F811
    engine = make_db()
    load_previous_release(engine)
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    assert_same(owned(engine, OWNED), expected)


def test_an_early_install_gets_everything_added_since_and_keeps_its_rows(make_db, expected):  # noqa: F811
    engine = make_db()
    load_previous_release(engine)
    memory, playground = revision_module("0003_working_memory"), revision_module("0005_playground")
    with engine.begin() as conn:
        run = conn.exec_driver_sql
        for table in OWNED:
            if table != "api_balances":
                run(f"DROP TABLE IF EXISTS {table}")
        for ddl in (*memory.TABLES.values(), *playground.TABLES.values(),
                    revision_module("0006_utility_usage").RELATIONS["utility_usage"]):
            run(ddl)
        run("ALTER TABLE working_memory_task_suppressions DROP COLUMN key_check")
        run("ALTER TABLE api_balances DROP CONSTRAINT IF EXISTS api_balances_anchor_usd_nonnegative,"
            " DROP CONSTRAINT IF EXISTS api_balances_anchor_usd_check")
        run("ALTER TABLE api_balances ADD CONSTRAINT api_balances_anchor_usd_check CHECK (anchor_usd > 0)")
        run("INSERT INTO api_balances (provider, anchor_usd, anchor_at, spent_usd, unpriced_turns, updated_at)"
            " VALUES ('xai', 12.5, now(), 1.25, 2, now())")
        run("INSERT INTO working_memory_namespaces (bot_id, user_id, version) VALUES ('b', 'u', 7)")
        run("INSERT INTO playground_artifacts (id, user_id, sender_bot_id, title, kind, mime, size_bytes,"
            " inline_content, created_at) VALUES ('a', 'u', 'b', 'Sample', 'text', 'text/plain', 4, 'body', now())")
        run("INSERT INTO utility_usage (created_at, caller, estimated, elapsed_ms, outcome)"
            " VALUES (now(), 'sample', false, 1, 'ok')")

    assert alembic_state.upgrade_on_startup(engine) == HEAD

    assert_same(owned(engine, OWNED), expected)
    with engine.begin() as conn:
        run = conn.exec_driver_sql
        assert run("SELECT version FROM working_memory_namespaces").scalar() == 7
        assert run("SELECT inline_content, archived_at, revision FROM playground_artifacts").all() == [
            ("body", None, None)]
        assert run("SELECT provider, anchor_usd, spent_usd, unpriced_turns FROM api_balances").all() == [
            ("xai", Decimal("12.5"), Decimal("1.25"), 2)]
        run("UPDATE api_balances SET anchor_usd = 0")
        # The next row carries on from the kept sequence, and old rows have no known cost.
        run("INSERT INTO utility_usage (created_at, caller, estimated, elapsed_ms, outcome)"
            " VALUES (now(), 'next', false, 1, 'ok')")
        assert run("SELECT id, caller, cost_usd FROM utility_usage ORDER BY id").all() == [
            (1, "sample", None), (2, "next", None)]


def test_an_install_from_before_the_ledger_gets_its_spend_and_old_balance(make_db):  # noqa: F811
    engine = make_db()
    load_previous_release(engine)
    with engine.begin() as conn:
        conn.exec_driver_sql("DROP TABLE api_balance_ledger, api_balances")
        _turn(conn, "before", _usage(9), at=ANCHOR_AT - timedelta(hours=1))
        _turn(conn, "priced", _usage(1.25))
        _turn(conn, "text-cost", _usage("0.5", cost_kind="billed"))
        _turn(conn, "rounds-to-even", _usage("0.000000005"))
        for number, cost in enumerate((None, -1, "NaN", True, "abc", "-0.000000001")):
            _turn(conn, f"unpriced-{number}", _usage(cost))
        _turn(conn, "not-billed", _usage(4, cost_kind="estimate"))
        _turn(conn, "other-provider", _usage(2, key="openai-responses"))
        _turn(conn, "subscription", _usage(3, key="anthropic-oauth"))
        _turn(conn, "running", _usage(5), ended=False)
        _setting(conn, ANCHOR)

    assert alembic_state.upgrade_on_startup(engine) == HEAD

    with engine.connect() as conn:
        run = conn.exec_driver_sql
        assert dict(map(tuple, run("SELECT turn_id, cost_usd FROM api_balance_ledger"))) == {
            "before": 9, "priced": Decimal("1.25"), "text-cost": Decimal("0.5"), "not-billed": None,
            "other-provider": 2, "rounds-to-even": 0, **{f"unpriced-{number}": None for number in range(6)}}
        assert run("SELECT DISTINCT provider, access_path_key, source FROM api_balance_ledger ORDER BY 1").all() == [
            ("anthropic_api", "anthropic-api", "chat"), ("openai_api", "openai-responses", "chat")]
        assert run("SELECT provider, anchor_usd, anchor_at, spent_usd, unpriced_turns FROM api_balances").all() == [
            ("anthropic_api", 157, ANCHOR_AT, Decimal("1.75"), 7)]
        assert run("SELECT count(*) FROM runtime_settings WHERE key = 'anthropic_api_balance_anchor'").scalar() == 0


@pytest.mark.parametrize("value", [{"amount_usd": "-5", "as_of": ANCHOR["as_of"]},
                                   {"amount_usd": "5", "as_of": "yesterday"}, "157"])
def test_an_unreadable_old_balance_is_dropped(make_db, value):  # noqa: F811
    engine = make_db()
    load_previous_release(engine)
    with engine.begin() as conn:
        _setting(conn, value)
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    with engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT count(*) FROM api_balances").scalar() == 0
        assert conn.exec_driver_sql(
            "SELECT count(*) FROM runtime_settings WHERE key = 'anthropic_api_balance_anchor'").scalar() == 0


def test_a_current_install_keeps_its_ledger_and_recounts_its_own_balance(make_db, expected):  # noqa: F811
    engine = make_db()
    alembic_state.upgrade_on_startup(engine)
    with engine.begin() as conn:
        _turn(conn, "never-ledgered", _usage(3))
        conn.exec_driver_sql(
            "INSERT INTO api_balances (provider, anchor_usd, anchor_at, spent_usd, unpriced_turns, updated_at)"
            " VALUES ('anthropic_api', 40, '2026-08-01T00:00Z', 999, 0, now())")
        conn.exec_driver_sql(
            "INSERT INTO api_balance_ledger (turn_id, provider, access_path_key, turn_created_at, cost_usd, updated_at)"
            " VALUES ('old', 'anthropic_api', 'anthropic-api', '2026-07-15T00:00Z', 7, now()),"
            " ('new', 'anthropic_api', 'anthropic-api', '2026-08-02T00:00Z', 2, now()),"
            " ('unpriced', 'anthropic_api', 'anthropic-api', '2026-08-02T00:00Z', NULL, now())")
        _setting(conn, ANCHOR)
    stamp(engine, "0037_small_stores")
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    assert_same(owned(engine, OWNED), expected)
    with engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT count(*) FROM api_balance_ledger").scalar() == 3
        assert conn.exec_driver_sql("SELECT anchor_usd, spent_usd, unpriced_turns FROM api_balances").all() == [(40, 2, 1)]


def test_the_playground_models_match_what_is_created(make_db):  # noqa: F811
    engine = make_db()
    alembic_state.upgrade_on_startup(engine)
    assert set(playground_models.tables) == set(PLAYGROUND)
    with engine.connect() as conn:
        for name, table in playground_models.tables.items():
            created = conn.exec_driver_sql(
                "SELECT attname, attnotnull FROM pg_attribute WHERE attnum > 0 AND NOT attisdropped"
                " AND attrelid = %s::regclass ORDER BY attnum", (name,)).all()
            assert dict(map(tuple, created)) == {c.name: not c.nullable for c in table.columns}, name
            indexes = set(conn.exec_driver_sql(
                "SELECT indexname FROM pg_indexes WHERE tablename = %s", (name,)).scalars())
            assert {index.name for index in table.indexes} <= indexes, name
