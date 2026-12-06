"""TASK-2875: retired memory data goes on stamped (0010) and unstamped (runtime) databases."""

from __future__ import annotations

import pytest
from sqlalchemy import text

from tests.private_postgres import private_module_db, private_pg  # noqa: F401  (fixtures)
from tests.test_alembic_ops_store_pg import HEAD, make_db, new_process, stamp  # noqa: F401

pytest.importorskip("alembic")

from llm_bawt.memory import old_memory_cleanup
from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]


def seed_old_memory(engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE memories (id text, bot_id text) PARTITION BY LIST (bot_id)"))
        conn.execute(text("CREATE TABLE memories_p_a PARTITION OF memories FOR VALUES IN ('a')"))
        conn.execute(text("CREATE TABLE memories_p_old (id text, bot_id text)"))  # detached leftover
        conn.execute(text("CREATE TABLE messages (id text, processed boolean DEFAULT false)"))
        conn.execute(text("CREATE TABLE forgotten_messages (id text, processed boolean DEFAULT false)"))
        conn.execute(text("CREATE TABLE prompt_schedules (id text, extract_memory boolean NOT NULL)"))
        conn.execute(text("CREATE TABLE scheduled_jobs (id text, job_type text, config_json text)"))
        conn.execute(text("CREATE TABLE job_runs (id text, job_id text)"))
        conn.execute(text("CREATE TABLE runtime_settings (key text, value text)"))
        conn.execute(text("CREATE TABLE prompt_templates (key text)"))
        conn.execute(text(
            "INSERT INTO scheduled_jobs VALUES ('j1', 'MEMORY_EXTRACTION', NULL), "
            "('j2', 'HISTORY_SUMMARIZATION', '{\"min_importance\": 0.5, \"keep\": 1}')"))
        conn.execute(text("INSERT INTO job_runs VALUES ('r1', 'j1'), ('r2', 'j2')"))
        conn.execute(text("INSERT INTO runtime_settings VALUES ('memory_n_results', '5'), ('other', '1')"))
        conn.execute(text(
            "INSERT INTO prompt_templates VALUES ('memory.extraction.system'), ('companion.digest')"))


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
        conn.execute(text("INSERT INTO prompt_schedules (id) VALUES ('new')"))  # no NOT NULL leftover


def test_unstamped_database_is_cleaned_by_runtime_bootstrap(make_db):
    engine = make_db()
    seed_old_memory(engine)
    old_memory_cleanup._guard.reset_for_tests()
    old_memory_cleanup.ensure_old_memory_dropped(engine)
    assert_clean(engine)
    old_memory_cleanup._guard.reset_for_tests()
    old_memory_cleanup.ensure_old_memory_dropped(engine)  # idempotent
    assert_clean(engine)


def test_stamped_database_is_cleaned_by_0010(make_db):
    engine = make_db()
    seed_old_memory(engine)
    stamp(engine, "0009_drop_gate_custody_columns")
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    assert_clean(engine)
