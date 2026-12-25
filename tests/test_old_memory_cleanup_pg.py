"""TASK-2875: retired memory data goes with revision 0010."""

from __future__ import annotations

import pytest
from sqlalchemy import text

from tests.private_postgres import private_module_db, private_pg  # noqa: F401  (fixtures)
from tests.test_alembic_ops_store_pg import HEAD, make_db, new_process, stamp  # noqa: F401

pytest.importorskip("alembic")

from llm_bawt.memory import old_memory_cleanup
from llm_bawt.prompts.registry import PromptTemplate
from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]


def seed_old_memory(engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE memories (id text, bot_id text) PARTITION BY LIST (bot_id)"))
        conn.execute(text("CREATE TABLE memories_p_a PARTITION OF memories FOR VALUES IN ('a')"))
        conn.execute(text("CREATE TABLE memories_p_old (id text, bot_id text)"))  # detached leftover
        conn.execute(text("CREATE TABLE messages (bot_id text, id text, content text, timestamp float8, "
                          "session_id text, processed boolean DEFAULT false)"))
        conn.execute(text("CREATE TABLE forgotten_messages (bot_id text, id text, content text, timestamp float8, "
                          "session_id text, processed boolean DEFAULT false)"))
        conn.execute(text("CREATE TYPE jobtype AS ENUM ('MEMORY_EXTRACTION', 'HISTORY_SUMMARIZATION')"))
        conn.execute(text("CREATE TYPE jobstatus AS ENUM ('SUCCESS')"))
        scheduler = alembic_state._script().get_revision("0033_scheduler").module.TABLES
        for table in ("scheduled_jobs", "job_runs", "prompt_schedules"):
            conn.execute(text(scheduler[table]))
        conn.execute(text("ALTER TABLE prompt_schedules ADD COLUMN extract_memory boolean NOT NULL"))
        PromptTemplate.__table__.create(conn)
        # Every database at 0009 has these; later revisions only add columns to them.
        revision = alembic_state._script().get_revision
        conn.execute(text(revision("0026_profiles").module.TABLES["runtime_settings"]))
        conn.execute(text(revision("0005_playground").module.TABLES["playground_artifacts"]))
        conn.execute(text(revision("0006_utility_usage").module.RELATIONS["utility_usage"]))
        conn.execute(text(
            "INSERT INTO scheduled_jobs (id, job_type, bot_id, enabled, interval_minutes, config_json) VALUES "
            "('j1', 'MEMORY_EXTRACTION', '*', true, 60, NULL), "
            "('j2', 'HISTORY_SUMMARIZATION', '*', true, 60, '{\"min_importance\": 0.5, \"keep\": 1}')"))
        conn.execute(text("INSERT INTO job_runs (id, job_id, bot_id, status) VALUES "
                          "('r1', 'j1', '*', 'SUCCESS'), ('r2', 'j2', '*', 'SUCCESS')"))
        conn.execute(text("INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at) VALUES "
                          "('global', '*', 'memory_n_results', '5', now()), ('global', '*', 'other', '1', now())"))
        conn.execute(text(
            "INSERT INTO prompt_templates (key, scope_type, scope_id, format, body, created_at, updated_at)"
            " SELECT key, 'global', '*', 'text', '', now(), now()"
            " FROM unnest(ARRAY['memory.extraction.system', 'companion.digest']) AS key"))


def assert_clean(engine) -> None:
    with engine.connect() as conn:
        rels = {r[0] for r in conn.execute(text(
            "SELECT relname FROM pg_class WHERE relname LIKE 'memories%' AND relkind IN ('r','p')"))}
        assert rels == set()
        cols = {tuple(r) for r in conn.execute(text(
            "SELECT table_name, column_name FROM information_schema.columns WHERE table_schema='public'"))}
        for retired in (("messages", "processed"), ("forgotten_messages", "processed"),
                        ("prompt_schedules", "extract_memory")):
            assert retired not in cols
        assert conn.execute(text("SELECT id, config_json FROM scheduled_jobs")).all() == [("j2", '{"keep": 1}')]
        assert [r[0] for r in conn.execute(text("SELECT id FROM job_runs"))] == ["r2"]
        assert [r[0] for r in conn.execute(text("SELECT key FROM runtime_settings"))] == ["other"]
        assert [r[0] for r in conn.execute(text("SELECT key FROM prompt_templates"))] == ["companion.digest"]


def test_stamped_database_is_cleaned_by_0010(make_db):
    engine = make_db()
    seed_old_memory(engine)
    stamp(engine, "0009_drop_gate_custody_columns")
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    assert_clean(engine)
