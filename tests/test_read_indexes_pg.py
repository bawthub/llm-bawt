"""TASK-3998: queries asked on every sweep read an index, not a whole history table.

Each query must repeat its partial index's predicate, or PostgreSQL silently
goes back to reading the table; the plans here catch that.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text as sa_text

from tests.bot_tag_fixtures import ensure_tag_tables
from tests.pg_isolation import require_test_db_config

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def engine():
    from llm_bawt.inter_bot_delivery import InterBotDeliveryStore
    from llm_bawt.ops.store import OpsStore
    from llm_bawt.runtime_settings import BotProfileStore
    from llm_bawt.service.delivery_failure_notice import ensure_failure_notice_schema
    from llm_bawt.service.scheduler import create_scheduler_tables
    from llm_bawt.service.turn_logs import TurnLogStore

    config = require_test_db_config()
    engine = InterBotDeliveryStore(config).engine
    TurnLogStore(config)
    OpsStore(config)
    BotProfileStore(config)
    create_scheduler_tables(engine)
    ensure_failure_notice_schema(engine)
    with engine.begin() as conn:
        ensure_tag_tables(conn)
    return engine


def _plan(engine, sql, params=None, *, off=("seqscan",)):
    with engine.connect() as conn:
        for setting in off:
            conn.exec_driver_sql(f"SET LOCAL enable_{setting} = off")
        return "\n".join(conn.execute(sa_text(f"EXPLAIN {sql}"), params or {}).scalars())


def _card_aliases_sql(engine):
    """The statement ``card_aliases`` sends, with its parameters."""
    from sqlalchemy import event

    from llm_bawt.service.task_session_route import card_aliases

    sent = []
    with engine.connect() as conn:
        event.listen(conn, "before_cursor_execute",
                     lambda _c, cursor, sql, params, _x, _m: sent.append(cursor.mogrify(sql, params).decode()))
        card_aliases(conn, "TASK-1")
    return sent[-1]


def test_sweep_queries_use_their_partial_indexes(engine):
    from llm_bawt.mcp_server.review_provenance import _REQUESTER_SQL
    from llm_bawt.service.delivery_failure_notice import _SETTLED_IDS, _PARAMS
    from llm_bawt.service.quota_fallback_reconcile import _PENDING_DIGESTS, _PENDING_FOLLOWUPS
    from llm_bawt.turn_task import _TASK_TOOL_SQL

    settled = _plan(engine, _SETTLED_IDS, {**_PARAMS, "limit": 5})
    assert "ix_inter_bot_delivery_failure_pending" in settled
    assert "ix_inter_bot_delivery_quota_fallback" in _plan(
        engine, _PENDING_DIGESTS, {"succeeded": ["ok"], "lim": 5},
        off=("seqscan", "nestloop", "mergejoin"))  # so each table is read by its own filter
    assert "ix_turn_logs_errors" in _plan(engine, _PENDING_FOLLOWUPS, {"code": "x", "lim": 5})
    assert "ix_inter_bot_delivery_target_turn" in _plan(
        engine, _REQUESTER_SQL, {"turn": "t", "bot": "b", "tasks": ["task-1"]})
    assert "ix_tool_call_records_task_tools" in _plan(
        engine, f"SELECT turn_id FROM tool_call_records WHERE {_TASK_TOOL_SQL}")
    assert "ix_job_runs_unfinished" in _plan(
        engine, "SELECT id FROM job_runs WHERE finished_at IS NULL AND started_at < now()")
    with engine.connect() as conn:
        conn.exec_driver_sql("SET LOCAL enable_seqscan = off")
        conn.exec_driver_sql("SET LOCAL enable_indexscan = off")  # an empty table prefers created order
        plan = "\n".join(row[0] for row in conn.exec_driver_sql(
            "EXPLAIN " + _card_aliases_sql(engine).replace("%", "%%")))
    assert "ix_inter_bot_delivery_task_aliases" in plan


def test_newest_turn_and_unfinished_ops_job_reads_are_indexed(engine):
    from llm_bawt.service.state_events import _FINGERPRINTS, OPS_JOBS
    from llm_bawt.task_chain.checker import _LAST_TURN

    assert "ix_turn_logs_bot_ended" in _plan(engine, _LAST_TURN.text, {"bot": "b"})
    newest = _plan(engine, "SELECT id FROM turn_logs WHERE bot_id = 'b' ORDER BY created_at DESC, id DESC LIMIT 1")
    assert "ix_turn_logs_bot_created" in newest and "Sort" not in newest
    assert "ix_ops_jobs_finished_at" in _plan(engine, _FINGERPRINTS[OPS_JOBS])
    assert "ix_ops_jobs_receipt_due" in _plan(
        engine, "SELECT id FROM ops_jobs WHERE receipt_callback_json IS NOT NULL"
                " AND receipt_callback_delivery_id IS NULL ORDER BY finished_at LIMIT 5")


def test_replaced_indexes_are_dropped_from_an_existing_database(engine):
    from sqlalchemy import create_engine

    from llm_bawt.system_events import SystemEventEmitter
    from llm_bawt.utils.schema import drop_indexes

    retired = {"idx_system_events_outbox": "system_events (published_at, id)",
               "ix_turn_logs_stream": "turn_logs (stream)"}
    with engine.begin() as conn:
        for name, on in retired.items():
            conn.execute(sa_text(f"CREATE INDEX IF NOT EXISTS {name} ON {on}"))
        conn.execute(sa_text("DROP INDEX IF EXISTS idx_system_events_unpublished"))
    upgraded = create_engine(engine.url)  # a restarted process: its schema guards start empty
    try:
        SystemEventEmitter(upgraded)
        with upgraded.begin() as conn:
            assert drop_indexes(conn, ["ix_turn_logs_stream", "no_such_index"]) == [
                "DROP INDEX IF EXISTS ix_turn_logs_stream"]
        with upgraded.connect() as conn:
            present = {name: conn.execute(sa_text("SELECT to_regclass(:n) IS NOT NULL"), {"n": name}).scalar_one()
                       for name in (*retired, "idx_system_events_unpublished")}
        assert present == {"idx_system_events_outbox": False, "ix_turn_logs_stream": False,
                           "idx_system_events_unpublished": True}
        assert "idx_system_events_unpublished" in _plan(
            upgraded, "SELECT id FROM system_events WHERE visibility = 'user_feed'"
                      " AND published_at IS NULL ORDER BY id LIMIT 50")
    finally:
        upgraded.dispose()
