"""TASK-3977: revision 0033 owns the scheduler tables, on new and existing installs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_bawt.service import scheduler
from llm_bawt.service.scheduled_prompts.management import schedule_identifier, wakeup_create_key
from llm_bawt.service.scheduler import JobStatus, JobType
from tests.full_store_fixture import load_previous_release
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.scheduler_tables import MODELS
from tests.test_alembic_ops_store_pg import HEAD, make_db  # noqa: F401
from tests.test_alembic_turn_logs_pg import assert_same, owned

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]

SCHEDULE = """
    INSERT INTO prompt_schedules (job_id, owner_user_id, name, description, prompt, timing_json, clear_context,
        augment_memory, missed_policy, misfire_grace_seconds, lifecycle, revision, created_at, updated_at{column})
    VALUES (%s, 'sam', %s, '', 'Water the plants', '{{}}', true, true, 'skip', 60, %s, 1, now(), now(){value})
"""


@pytest.fixture
def revision():
    return alembic_state._script().get_revision("0033_scheduler").module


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


def _rows(engine, sql: str) -> list:
    with engine.connect() as conn:
        return [tuple(row) for row in conn.exec_driver_sql(sql)]


def _schedule(conn, job_id: str, name: str, lifecycle: str = "active", *, targeted: bool = True) -> None:
    conn.exec_driver_sql("INSERT INTO scheduled_jobs (id, job_type, bot_id, enabled, interval_minutes, next_run_at)"
                         " VALUES (%s, 'SEND_PROMPT', 'helper', true, 60, '2026-01-01Z')", (job_id,))
    target = {"column": ", target_mode", "value": ", 'specific'"} if targeted else {"column": "", "value": ""}
    conn.exec_driver_sql(SCHEDULE.format(**target), (job_id, name, lifecycle))


def test_the_previous_release_ends_with_the_same_tables(existing, revision, expected):
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert_same(owned(existing, revision.TABLES), expected)


def test_the_row_models_match_what_is_created(fresh, revision):
    assert {model.__tablename__ for model in MODELS} == set(revision.TABLES)
    for model in MODELS:
        table = model.__tablename__
        created = _rows(fresh, "SELECT attname FROM pg_attribute WHERE attnum > 0 AND NOT attisdropped"
                               f" AND attrelid = '{table}'::regclass")
        assert {name for name, in created} == set(model.__table__.columns.keys())
        indexes = {name for name, in _rows(fresh, f"SELECT indexname FROM pg_indexes WHERE tablename = '{table}'")}
        assert {index.name for index in model.__table__.indexes} <= indexes


@pytest.mark.parametrize("name, members", [("jobtype", JobType), ("jobstatus", JobStatus)])
def test_every_job_type_and_status_can_be_stored(fresh, name, members):
    # Failing for a new member? Add its label in a new revision. A retired job type
    # keeps its label, for an install that goes back a release.
    labels = _rows(fresh, f"SELECT unnest(enum_range(NULL::{name}))::text")
    retired = set(scheduler.RETIRED_JOB_TYPES) if members is JobType else set()
    assert {label for label, in labels} == {member.name for member in members} | retired


def test_an_early_install_gets_everything_added_since_and_keeps_its_rows(existing, revision, expected):
    wakeup = schedule_identifier("sam", wakeup_create_key("helper", "n1"))
    with existing.begin() as conn:
        run = conn.exec_driver_sql
        for index in revision.INDEXES:
            run(f"DROP INDEX IF EXISTS {index}")
        for table, columns in revision.ADDED_COLUMNS.items():
            run(f"ALTER TABLE {table} " + ", ".join(f"DROP COLUMN {name}" for name in columns))
        run("DROP TYPE jobtype CASCADE")  # takes the column with it
        run("CREATE TYPE jobtype AS ENUM ('MEMORY_DECAY', 'SEND_PROMPT')")
        run("DELETE FROM scheduled_jobs")
        run("ALTER TABLE scheduled_jobs ADD COLUMN job_type jobtype NOT NULL")
        _schedule(conn, wakeup, "wakeup:helper:n1:check the oven", targeted=False)
        _schedule(conn, "handmade", "wakeup:helper:n1:not a real one", targeted=False)
        _schedule(conn, "short", "wakeup:helper", targeted=False)
        _schedule(conn, "paused", "Water the plants", "paused", targeted=False)
        run("INSERT INTO scheduled_jobs (id, job_type, bot_id, enabled, interval_minutes, next_run_at)"
            " VALUES ('upkeep', 'SEND_PROMPT', '*', false, 60, '2026-01-01Z')")

    assert alembic_state.upgrade_on_startup(existing) == HEAD

    assert_same(owned(existing, revision.TABLES), expected)
    assert _rows(existing, "SELECT job_id, creator_bot_id, target_mode FROM prompt_schedules"
                           " WHERE creator_bot_id IS NOT NULL") == [(wakeup, "helper", "specific")]
    assert _rows(existing, "SELECT id FROM scheduled_jobs WHERE next_run_at IS NULL") == [("paused",)]
    assert len(_rows(existing, "SELECT 1 FROM prompt_schedules")) == 4
    labels = {label for label, in _rows(existing, "SELECT unnest(enum_range(NULL::jobtype))::text")}
    assert labels == {member.name for member in JobType} | {"MEMORY_DECAY", *scheduler.RETIRED_JOB_TYPES}


def test_a_newer_row_that_copies_a_wake_up_name_gets_no_creator(existing):
    forged = schedule_identifier("sam", wakeup_create_key("helper", "n2"))
    with existing.begin() as conn:
        _schedule(conn, forged, "wakeup:helper:n2:forged")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert _rows(existing, "SELECT creator_bot_id FROM prompt_schedules") == [(None,)]


def test_the_previous_release_can_read_every_job_this_one_keeps(existing):
    """It fails on every job when it meets a type it doesn't know, so an install that goes back has none."""
    known = {label for label, in _rows(existing, "SELECT unnest(enum_range(NULL::jobtype))::text")}
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    scheduler.init_default_jobs(existing, SimpleNamespace(
        SCHEDULER_ENABLED=True, HISTORY_SUMMARIZATION_INTERVAL_MINUTES=30, THREADS_AUTO_ARCHIVE_DAYS=30))
    kept = {job_type for job_type, in _rows(existing, "SELECT job_type::text FROM scheduled_jobs")}
    assert "HISTORY_SUMMARIZATION" in kept and kept <= known


@pytest.mark.parametrize("enabled,chosen,ends", [
    (True, None, "true"), (True, "false", "false"), (False, None, None),
])
def test_the_idle_reset_job_goes_and_its_choice_carries_over(existing, enabled, chosen, ends):
    """TASK-5143: starting fresh moves to the next message, on only where the sweep was."""
    with existing.begin() as conn:
        run = conn.exec_driver_sql
        run("DELETE FROM scheduled_jobs")
        run("DELETE FROM runtime_settings WHERE key LIKE 'agent_auto_new%%' OR key LIKE 'agent_context_%%'")
        run("INSERT INTO scheduled_jobs (id, job_type, bot_id, enabled, interval_minutes)"
            " VALUES ('sweep', 'IDLE_CONTEXT_RESET', '*', %s, 5)", (enabled,))
        run("INSERT INTO job_runs (id, job_id, bot_id, status, started_at)"
            " VALUES ('r1', 'sweep', '*', 'SUCCESS', now())")
        run("INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)"
            " VALUES ('global', '*', 'agent_context_critical_percent', '90', now())")
        if chosen:
            run("INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)"
                " VALUES ('global', '*', 'agent_auto_new_cache_expired', %s, now())", (chosen,))
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert _rows(existing, "SELECT id FROM scheduled_jobs") == _rows(existing, "SELECT id FROM job_runs") == []
    assert _rows(existing, "SELECT key, value_json FROM runtime_settings WHERE key LIKE 'agent_auto_new%%'"
                           " OR key LIKE 'agent_context_%%'") == (
        [("agent_auto_new_cache_expired", ends)] if ends else [])


@pytest.mark.parametrize("chosen", [None, "true"])
def test_a_bot_the_sweep_left_alone_stays_left_alone(existing, chosen):
    with existing.begin() as conn:
        run = conn.exec_driver_sql
        run("DELETE FROM scheduled_jobs")
        run("DELETE FROM runtime_settings WHERE key LIKE 'agent_auto_new%%'")
        run("INSERT INTO bot_profiles (slug, name, description, system_prompt, requires_memory, voice_optimized,"
            " uses_tools, uses_search, uses_home_assistant, created_at, updated_at)"
            " SELECT slug, slug, '', '', false, false, false, false, false, now(), now()"
            " FROM unnest(ARRAY['helper', 'sample']) slug")
        for job, config in (("sweep", '{"protected_bot_ids": ["Helper", "gone", 7]}'), ("broken", "not json")):
            run("INSERT INTO scheduled_jobs (id, job_type, bot_id, enabled, interval_minutes, config_json)"
                " VALUES (%s, 'IDLE_CONTEXT_RESET', '*', true, 5, %s)", (job, config))
        if chosen:
            run("INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)"
                " VALUES ('global', '*', 'agent_auto_new_cache_expired', %s, now())", (chosen,))
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    kept = [] if chosen else [("bot", "helper", "false")]
    assert _rows(existing, "SELECT scope_type, scope_id, value_json FROM runtime_settings"
                           " WHERE key = 'agent_auto_new_cache_expired' ORDER BY scope_type") == [
        *kept, ("global", "*", "true")]


def test_the_dreams_job_of_an_earlier_build_goes_with_its_runs(existing):
    with existing.begin() as conn:
        conn.exec_driver_sql("ALTER TYPE jobtype ADD VALUE IF NOT EXISTS 'DREAMS'")
    with existing.begin() as conn:
        for job_id, job_type in (("dreams", "DREAMS"), ("upkeep", "MEDIA_GC")):
            conn.exec_driver_sql("INSERT INTO scheduled_jobs (id, job_type, bot_id, enabled, interval_minutes)"
                                 f" VALUES ('{job_id}', '{job_type}', '*', true, 15)")
            conn.exec_driver_sql("INSERT INTO job_runs (id, job_id, bot_id, status, started_at)"
                                 f" VALUES ('{job_id}-run', '{job_id}', '*', 'SUCCESS', now())")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert _rows(existing, "SELECT id FROM scheduled_jobs") == [("upkeep",)]
    assert _rows(existing, "SELECT id FROM job_runs") == [("upkeep-run",)]


def _profile_job(engine) -> None:
    """The job as v0.1.224 leaves it, beside one that stays."""
    with engine.begin() as conn:
        for job_id, job_type in (("profiles", "PROFILE_MAINTENANCE"), ("upkeep", "MEDIA_GC")):
            conn.exec_driver_sql("INSERT INTO scheduled_jobs (id, job_type, bot_id, enabled, interval_minutes)"
                                 f" VALUES ('{job_id}', '{job_type}', '*', true, 60)")
            conn.exec_driver_sql("INSERT INTO job_runs (id, job_id, bot_id, status, started_at)"
                                 f" VALUES ('{job_id}-run', '{job_id}', '*', 'SUCCESS', now())")


def test_the_profile_job_goes_with_its_runs_prompt_and_setting(existing):
    _profile_job(existing)
    with existing.begin() as conn:
        conn.exec_driver_sql("INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at) VALUES"
                             " ('global', '*', 'profile_maintenance_interval_minutes', '60', now()),"
                             " ('global', '*', 'profile_maintenance_model', '\"kept\"', now())")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert _rows(existing, "SELECT id FROM scheduled_jobs") == [("upkeep",)]
    assert _rows(existing, "SELECT id FROM job_runs") == [("upkeep-run",)]
    assert _rows(existing, "SELECT key FROM runtime_settings WHERE key LIKE 'profile_maint%%'") == [
        ("profile_maintenance_model",)]
    assert _rows(existing, "SELECT key FROM prompt_templates WHERE key = 'profile.curation'") == []


def test_a_profile_job_an_older_release_brought_back_goes_at_the_next_start(fresh):
    """The migration doesn't run again, and one unknown job type makes every job unreadable."""
    _profile_job(fresh)
    scheduler.init_default_jobs(fresh, SimpleNamespace(
        SCHEDULER_ENABLED=True, HISTORY_SUMMARIZATION_INTERVAL_MINUTES=30, THREADS_AUTO_ARCHIVE_DAYS=30))
    kept = {job_type for job_type, in _rows(fresh, "SELECT job_type::text FROM scheduled_jobs")}
    assert "PROFILE_MAINTENANCE" not in kept and {"MEDIA_GC", "HISTORY_SUMMARIZATION"} <= kept
    assert _rows(fresh, "SELECT id FROM job_runs") == [("upkeep-run",)]


def test_the_version_check_goes_off_unless_someone_set_it_up(existing):
    with existing.begin() as conn:
        for job_id, config in (("unset", '{"user_id": "system", "agent_bot_id": null}'), ("bare", ""),
                               ("setup", '{"user_id": "system", "agent_bot_id": "helper"}')):
            conn.exec_driver_sql(
                "INSERT INTO scheduled_jobs (id, job_type, bot_id, enabled, interval_minutes, config_json)"
                f" VALUES ('{job_id}', 'HARNESS_VERSION_CHECK', '{job_id}', true, 1440, '{config}')")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert _rows(existing, "SELECT id, enabled FROM scheduled_jobs ORDER BY id") == [
        ("bare", False), ("setup", True), ("unset", False)]
