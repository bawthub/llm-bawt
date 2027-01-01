"""Full store-owned catalog proof on a disposable, independently named database.

The acceptance fixture supplies a networkless pgvector cluster and Unix socket;
this module NEVER connects to operational PostgreSQL or starts the application.
"""

from __future__ import annotations

import hashlib
import json
import os
import runpy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlmodel import SQLModel

from tests.full_store_fixture import full_store_db, load_previous_release  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration

# Every shared table the migrations make.
TABLES = set("""
    access_paths agent_content_lineage agent_content_turns agent_content_write_decisions
    api_balance_ledger api_balances approval_approver_fanout bawthub_auth_secrets bot_admin_calls bot_dreams bot_portraits bot_profile_changes bot_profile_tags
    bot_profiles bot_renames bot_secret_reveals bot_slug_aliases bot_tag_catalog bot_workspaces bridge_run_accepts bug_report_drafts bug_reports bugs chat_pending_questions commit_authoring_turns companion_memory_deleted companion_memory_pauses companion_memory_updates companion_moment_cursors
    companion_moments companion_person_digests computer_access computer_access_requests deleted_workspaces delivery_events entity_profile_attributes
    entity_profiles forgotten_messages gate_escalations gate_members gpu_handoff_plans
    gpu_handoff_resolved_video_jobs gpu_handoff_state gpu_handoff_video_jobs gpu_video_calibrations
    guidance_proposals guidance_run_receipts history_read_cursors
    home_audio_jobs home_audio_lane house_retirements inter_bot_deliveries job_runs key_add_requests
    llm_response_records mcp_server_grants mcp_servers media_assets media_generations media_models memory_ownership_activations messages
    message_route_eligibility message_routes recall_evidence_ledgers remote_installs remote_outbox
    model_endpoints models new_session_event_outbox notify_log ops_bell_outbox ops_catalog_proposals ops_helper_pcs ops_host_access ops_jobs ops_operation_revisions
    ops_operations ops_release_events ops_release_runs ops_resume_notices playground_artifacts
    playground_retired_blobs playground_saves playground_versions prompt_occurrences prompt_schedules
    prompt_template_versions prompt_templates quiesce_run_sightings response_audio runtime_settings scheduled_jobs
    schema_contracts schema_revision session_resumption_receipts sessions skill_assignments skill_sources system_events system_gates
    talk_reply_subscriptions task_chain_breaks task_chain_checks task_chain_events tool_approval_decisions tool_approval_policies
    topic_reports topic_stories topic_watches
    tool_approval_policy_revisions tool_approval_requests tool_call_records
    tool_call_result_payloads turn_changed_files turn_diff_payloads turn_egress_requests turn_logs
    user_stop_hold_owners utility_usage vault_import_ledger worker_lifecycle_records working_memory_changes working_memory_items
    working_memory_namespaces working_memory_task_purge_audit working_memory_task_suppressions
""".split())


def test_pristine_full_store_catalog(full_store_db, tmp_path):
    from llm_bawt.schema_bootstrap import bootstrap_full_store

    config, engine = full_store_db
    manifest = bootstrap_full_store(config, engine)

    catalog_tool = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/schema_catalog.py"))
    lines, metadata = catalog_tool["capture_test"](config.POSTGRES_DATABASE)
    catalog = catalog_tool["parse_catalog"](lines)
    relations = {key for kind, key in catalog if kind == "relation" and catalog[(kind, key)]["kind"] in ("r", "p")}
    names = {key.split(".")[-1] for key in relations}
    assert names == TABLES, f"new: {sorted(names - TABLES)} gone: {sorted(TABLES - names)}"
    assert not any("schema_full_fixture" in key for _, key in catalog)
    # A column added to a row model needs a revision; nothing creates it at runtime.
    missing = {
        f"{table.name}.{column.name}" for table in SQLModel.metadata.sorted_tables
        if table.name in relations
        for column in table.columns if ("column", f"{table.name}.{column.name}") not in catalog
    }
    assert missing == set()
    assert catalog_tool["compare"](catalog, catalog) == []
    metadata["bootstrap_manifest"] = manifest
    output_dir = Path(os.environ.get("TASK1149_EVIDENCE_DIR", str(tmp_path)))
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog_tool["write_snapshot"](output_dir / "pristine-full-store.jsonl", lines, metadata)
    # TASK-1624 removed the agent_bridge.store step (22 -> 21).
    assert len(json.loads((output_dir / "pristine-full-store.jsonl.meta.json").read_text())["bootstrap_manifest"]) == 6 # TASK-3977: the migrations run first; TASK-2879: the two probe stores are gone


def test_upgrade_synthetic_legacy_converges(full_store_db, tmp_path, monkeypatch):
    """Rehearse physical DDL on this test's private DB, never on the saved live DB."""
    config, engine = full_store_db
    external_dir = os.environ.get("TASK1149_EVIDENCE_DIR")
    monkeypatch.setenv("TASK1149_EVIDENCE_DIR", str(tmp_path))
    test_pristine_full_store_catalog(full_store_db, tmp_path)
    evidence_dir = Path(external_dir) if external_dir else tmp_path
    evidence_dir.mkdir(parents=True, exist_ok=True)
    tool = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/schema_catalog.py"))
    reference_lines = (tmp_path / "pristine-full-store.jsonl").read_text().splitlines()
    reference = tool["parse_catalog"](reference_lines)
    if external_dir:
        tool["write_snapshot"](evidence_dir / "synthetic-reference.jsonl", reference_lines,
                               {"identity": config.POSTGRES_DATABASE, "mode": "synthetic-reference"})
    assert engine.url.database == config.POSTGRES_DATABASE
    assert config.POSTGRES_DATABASE.endswith("_test")

    # Recreate ONLY the observed shared-schema legacy signatures (not live data,
    # runtime partitions, or a divergent extension version).
    with engine.begin() as conn:
        assert conn.execute(text("SELECT current_database()")).scalar_one() == config.POSTGRES_DATABASE
        for flag in ("tts_mode", "include_summaries", "include_in_global_search"):
            conn.exec_driver_sql(f"ALTER TABLE public.bot_profiles ALTER COLUMN {flag} DROP NOT NULL")
        conn.exec_driver_sql("ALTER TABLE public.chat_pending_questions ALTER COLUMN origin_harness DROP NOT NULL")
        for column, width in (("tool_use_id", 128), ("parent_tool_use_id", 128),
                              ("approval_request_id", 128), ("approval_status", 24)):
            conn.exec_driver_sql(f"ALTER TABLE public.tool_call_records ALTER COLUMN {column} TYPE varchar({width})")
        for index in ("ix_bot_profiles_endpoint_id", "ix_bot_profiles_prompt_override_id",
                      "ix_entity_profiles_email", "ix_tool_call_records_tool_use_id", "ix_turn_logs_ended_at"):
            conn.exec_driver_sql(f"DROP INDEX public.{index}")
        conn.exec_driver_sql("DROP INDEX public.ix_inter_bot_delivery_dispatch")
        conn.exec_driver_sql("""CREATE INDEX ix_inter_bot_delivery_dispatch
            ON public.inter_bot_deliveries (target_bot_id, ordinal)
            WHERE status IN ('QUEUED', 'DISPATCHING')""")

    def capture(name):
        lines, metadata = tool["capture_test"](config.POSTGRES_DATABASE)
        tool["write_snapshot"](evidence_dir / f"{name}.jsonl", lines, metadata)
        return tool["parse_catalog"](lines)

    before = capture("synthetic-legacy-before")
    drift = tool["compare"](reference, before)
    assert len(drift) > 0
    assert {row["kind"] for row in drift} <= {"column", "constraint", "index", "sequence", "owner_acl", "dependency"}

    from tests.schema_shared_upgrade import upgrade_shared_schema

    from llm_bawt.runtime_settings import BotProfile

    # The pristine store has no catalog endpoint to bind, and every harness
    # requires one, so the legacy NULL row is planted with the endpoint
    # trigger paused for this one insert. Re-enabling needs its own transaction:
    # the insert leaves deferred trigger events that block ALTER TABLE.
    with engine.begin() as conn:
        conn.exec_driver_sql("ALTER TABLE public.bot_profiles DISABLE TRIGGER bot_profiles_model_endpoint_check")
    try:
        with engine.begin() as conn:
            conn.execute(BotProfile.__table__.insert().values(
                slug="synthetic-null-preflight", name="Synthetic", description="",
                system_prompt="Synthetic", harness="chat", tts_mode=None,
                created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
            ))
    finally:
        with engine.begin() as conn:
            conn.exec_driver_sql("ALTER TABLE public.bot_profiles ENABLE TRIGGER bot_profiles_model_endpoint_check")
    with pytest.raises(RuntimeError, match="tts_mode contains NULL"):
        upgrade_shared_schema(engine, expected_db=config.POSTGRES_DATABASE)
    assert tool["compare"](before, capture("rejected-null-before")) == []
    with engine.begin() as conn:
        conn.exec_driver_sql("DELETE FROM public.bot_profiles WHERE slug='synthetic-null-preflight'")

    upgrade_shared_schema(engine, expected_db=config.POSTGRES_DATABASE)
    after = capture("synthetic-legacy-after")
    remaining = tool["compare"](reference, after)
    assert remaining == [], remaining[:20]
    upgrade_source = Path(__file__).resolve().parents[1] / "tests/schema_shared_upgrade.py"
    (evidence_dir / "upgrade-diff.json").write_text(json.dumps({
        "before": len(drift), "after": len(remaining), "database": config.POSTGRES_DATABASE,
        "source": str(upgrade_source.relative_to(Path(__file__).resolve().parents[1])),
        "upgrade_sha256": hashlib.sha256(upgrade_source.read_bytes()).hexdigest(),
        "before_sha256": hashlib.sha256((evidence_dir / "synthetic-legacy-before.jsonl").read_bytes()).hexdigest(),
        "after_sha256": hashlib.sha256((evidence_dir / "synthetic-legacy-after.jsonl").read_bytes()).hexdigest(),
    }, sort_keys=True) + "\n")


def test_restart_bootstraps_succeed_while_a_dump_holds_every_table(full_store_db):
    """TASK-3738: pg_dump holds ACCESS SHARE on every table for its whole run.

    A restart re-runs each store's bootstrap. On a current schema none may need
    ACCESS EXCLUSIVE, or that store stays down until the dump ends.
    """
    from llm_bawt.schema_bootstrap import _steps
    from llm_bawt.utils import schema
    from llm_bawt.utils.db import get_shared_engine

    config, plain_engine = full_store_db
    engine = get_shared_engine(config)  # the service engine, with its lock_timeout
    for _, action in _steps(config, engine):
        action()
    for guard in list(schema._guards):
        guard.reset_for_tests()

    blocked = {}
    with plain_engine.connect() as dump, dump.begin():
        tables = dump.execute(text(
            "SELECT format('%I.%I', schemaname, tablename) FROM pg_tables WHERE schemaname = 'public'"
        )).scalars().all()
        assert "public.media_assets" in tables
        dump.exec_driver_sql(f"LOCK TABLE {', '.join(tables)} IN ACCESS SHARE MODE")
        for label, action in _steps(config, engine):
            try:
                action()
            except Exception as exc:
                blocked[label] = str(exc)[:300]
    assert blocked == {}


def test_the_first_upgrade_of_an_existing_install_succeeds_while_a_dump_runs(full_store_db):
    """TASK-3977: every revision replays there, and none may wait for the dump."""
    from llm_bawt.utils import alembic_state
    from llm_bawt.utils.db import get_shared_engine

    config, plain_engine = full_store_db
    engine = get_shared_engine(config)  # the service engine, with its lock_timeout
    alembic_state.upgrade_on_startup(engine)
    with engine.begin() as conn:  # current tables, no recorded revision
        conn.exec_driver_sql(f"DROP TABLE {alembic_state.VERSION_TABLE}")
    alembic_state._reset_cache_for_tests()
    with plain_engine.connect() as dump, dump.begin():
        tables = dump.execute(text(
            "SELECT format('%I.%I', schemaname, tablename) FROM pg_tables WHERE schemaname = 'public'"
        )).scalars().all()
        dump.exec_driver_sql(f"LOCK TABLE {', '.join(tables)} IN ACCESS SHARE MODE")
        assert alembic_state.upgrade_on_startup(engine)


@pytest.mark.parametrize("start", ["upgrade", "guard"])
def test_a_start_waits_for_another_process_setting_up_the_database(full_store_db, monkeypatch, start):
    """TASK-4058: on a slow disk that takes longer than the session's timeouts."""
    from llm_bawt.utils import alembic_state, db
    from llm_bawt.utils.schema import SchemaBootstrapGuard, wait_for_schema_lock

    _config, plain_engine = full_store_db
    alembic_state.upgrade_on_startup(plain_engine)
    monkeypatch.setattr(db, "DEFAULT_LOCK_TIMEOUT", "200ms")
    monkeypatch.setattr(db, "DEFAULT_STATEMENT_TIMEOUT", "400ms")
    engine = create_engine(plain_engine.url)
    db.set_utc_on_connect(engine)
    seen: list[tuple[str, str]] = []

    def record(conn) -> None:
        seen.append(tuple(conn.execute(text(
            "SELECT current_setting('lock_timeout'), current_setting('statement_timeout')")).one()))

    def run() -> object:
        if start == "upgrade":
            # The engine's own timeouts stay on for the migrations themselves.
            return alembic_state.upgrade_on_startup(engine)
        return SchemaBootstrapGuard().run(engine, "slow-disk", record)

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            with plain_engine.connect() as holder, holder.begin():
                wait_for_schema_lock(holder)
                waiting = pool.submit(run)
                with pytest.raises(TimeoutError):  # neither failed nor finished
                    waiting.result(timeout=1.5)
            assert waiting.result(timeout=30)
        if start == "guard":
            assert seen == [("200ms", "400ms")]
    finally:
        engine.dispose()


def test_guarded_drop_constraint_still_drops_a_present_one(full_store_db):
    """TASK-3738: only a DROP that would change nothing is skipped."""
    from sqlalchemy.exc import ProgrammingError

    from llm_bawt.utils.schema import SchemaBootstrapGuard

    _, engine = full_store_db
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE dropprobe (id INT CONSTRAINT dropprobe_id_key UNIQUE)")
    drop = text("ALTER TABLE dropprobe DROP CONSTRAINT IF EXISTS dropprobe_id_key")
    guard = SchemaBootstrapGuard()
    assert guard.run(engine, "first", lambda conn: conn.execute(drop))
    with engine.connect() as conn:
        assert conn.execute(text(
            "SELECT count(*) FROM pg_constraint WHERE conname = 'dropprobe_id_key'")).scalar_one() == 0
    assert guard.run(engine, "again", lambda conn: conn.execute(drop))
    with pytest.raises(ProgrammingError, match="does not exist"):
        guard.run(engine, "missing", lambda conn: conn.execute(text(
            "ALTER TABLE no_such_table DROP CONSTRAINT IF EXISTS some_key")))


def test_fresh_and_existing_installs_end_with_the_same_schema(full_store_db):
    """TASK-3977: an install v0.1.222 built ends up like a new one after its update."""
    from llm_bawt.schema_bootstrap import bootstrap_full_store
    from llm_bawt.utils import alembic_state, schema

    config, engine = full_store_db
    tool = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/schema_catalog.py"))

    def catalog(*steps):
        with engine.begin() as conn:
            conn.exec_driver_sql("DROP SCHEMA public CASCADE")
            conn.exec_driver_sql("CREATE SCHEMA public")
        for guard in list(schema._guards):
            guard.reset_for_tests()
        alembic_state._reset_cache_for_tests()
        for step in steps:
            step()
        return tool["parse_catalog"](tool["capture_test"](config.POSTGRES_DATABASE)[0])

    def start():
        bootstrap_full_store(config, engine)  # its first step is the upgrade

    fresh = catalog(start)
    existing = catalog(lambda: load_previous_release(engine), start)
    drift = {f"{row['key']} {row['state']}": str(row)[:600] for row in tool["compare"](fresh, existing)}
    # TASK-3997 keeps these two unused columns for one more release. Delete these
    # lines with the revision that drops them.
    for column in ("ops_jobs.worker_slot_at", "ops_operations.execution_mode"):
        assert drift.pop(f"{column} operational_only")
    assert not drift, "\n".join(drift.values())
