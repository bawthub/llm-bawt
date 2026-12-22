"""TASK-3751: the tool-waste window is served by its indexes on PostgreSQL."""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine, event, text

from llm_bawt.service.tool_call_store import VACUUM_SCALE, ToolCallStore
from llm_bawt.service.turn_log_schema import bootstrap_turn_log_schema
from llm_bawt.service.usage import tool_waste
from llm_bawt.utils import db
from tests.pg_isolation import require_test_db_config

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture(scope="module")
def engine(private_app_pg):
    engine = create_engine(db.build_postgres_url(require_test_db_config()))
    try:
        with engine.begin() as conn:
            bootstrap_turn_log_schema(conn)
        ToolCallStore(engine).ensure_schema()
        yield engine
    finally:
        engine.dispose()


def test_report_queries_use_the_covering_and_partial_indexes(engine):
    ran = []
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL enable_seqscan = off"))
        conn.execute(text("SET LOCAL enable_bitmapscan = off"))

        def record(_conn, _cursor, statement, parameters, _context, _many):
            ran.append((statement, parameters))

        event.listen(conn, "before_cursor_execute", record)
        tool_waste.fetch(conn, days=7, protected=[])
        event.remove(conn, "before_cursor_execute", record)

        def plan(marker):
            [(statement, parameters)] = [q for q in ran if marker in q[0]]
            return "\n".join(r[0] for r in conn.exec_driver_sql("EXPLAIN " + statement, parameters))

        assert "Index Only Scan using ix_tool_call_records_waste" in plan("FROM tool_call_records")
        assert "ix_turn_logs_context_action" in plan("context_action")


def test_calls_table_is_vacuumed_often_enough_for_index_only_scans(engine):
    with engine.connect() as conn:
        options = conn.execute(text(
            "SELECT reloptions FROM pg_class WHERE oid = to_regclass('tool_call_records')")).scalar()
    assert VACUUM_SCALE in options
