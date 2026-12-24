"""Full store-owned catalog proof on a disposable, independently named database.

The acceptance fixture supplies a networkless pgvector cluster and Unix socket;
this module NEVER connects to operational PostgreSQL or starts the application.
"""

from __future__ import annotations

import hashlib
import json
import os
import runpy
from datetime import datetime, timezone
from pathlib import Path

import pytest
from sqlalchemy import text

from tests.full_store_fixture import full_store_db  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration


def test_pristine_full_store_catalog(full_store_db, tmp_path):
    from llm_bawt.schema_bootstrap import bootstrap_full_store

    config, engine = full_store_db
    manifest = bootstrap_full_store(config, engine)

    catalog_tool = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/schema_catalog.py"))
    lines, metadata = catalog_tool["capture_test"](config.POSTGRES_DATABASE)
    catalog = catalog_tool["parse_catalog"](lines)
    relations = {key for kind, key in catalog if kind == "relation" and catalog[(kind, key)]["kind"] in ("r", "p")}
    # 53 = 49 + TASK-1233's system_gates and gate_members (TurnLogStore bootstraps them)
    # + TASK-1329's bot_tag_catalog and bot_profile_tags (BotProfileStore bootstraps them)
    # + TASK-1461's api_balance_ledger and api_balances (TurnLogStore bootstraps them)
    # + TASK-1521's bot_profile_changes audit (BotProfileStore bootstraps it)
    # + TASK-1661's approval_approver_fanout (InterBotDeliveryStore bootstraps it)
    # + TASK-1749's gate_escalations audit (TurnLogStore bootstraps it)
    # + TASK-1745's system_events ledger (OpsStore bootstraps it).
    # + TASK-1918's accepted-session display receipts (TurnLogStore bootstrap).
    # + TASK-1900's bot_slug_aliases (BotProfileStore bootstraps it).
    # + TASK-2110's llm_response_records (LlmResponseStore bootstraps it).
    # + TASK-1538's utility_usage (TurnLogStore bootstraps it).
    # + TASK-2169's worker_lifecycle_records (WorkerLifecycleStore bootstraps it).
    # + TASK-2275's memory_ownership_activations (memory backend bootstraps it).
    # + TASK-1183's ops_bell_outbox (OpsStore bootstraps it).
    # + TASK-502's turn_egress_requests (EgressCaptureStore via TurnLogStore).
    # + TASK-2396's house_retirements (BotProfileStore bootstraps it).
    # + TASK-2383's turn exposure, lineage and write-admission receipts.
    # - TASK-1624's retired agent_runs, agent_events and agent_session_state.
    # + TASK-2480's delivery_events (InterBotDeliveryStore bootstraps it).
    # + TASK-2725's companion_digests and companion_moments (memory backend bootstraps them).
    # - TASK-2879's retired google_home_probe_captures, _links and _tokens.
    # - TASK-2875's retired memories parent table.
    # + TASK-2935's companion_moment_cursors (memory backend bootstraps it).
    assert len(relations) == 69, sorted(relations)
    assert "memory_ownership_activations" in {key.split(".")[-1] for key in relations}
    assert {"system_events", "system_gates", "gate_members", "gate_escalations", "bot_tag_catalog", "bot_profile_tags",
            "api_balance_ledger", "api_balances", "llm_response_records", "worker_lifecycle_records", "utility_usage",
            "bot_profile_changes", "bot_slug_aliases", "approval_approver_fanout", "session_resumption_receipts", "turn_egress_requests",
            "house_retirements", "delivery_events",
            "agent_content_turns", "agent_content_lineage", "agent_content_write_decisions"} <= {key.split(".")[-1] for key in relations}
    assert not any("schema_full_fixture" in key for _, key in catalog)
    assert catalog_tool["compare"](catalog, catalog) == []
    metadata["bootstrap_manifest"] = manifest
    output_dir = Path(os.environ.get("TASK1149_EVIDENCE_DIR", str(tmp_path)))
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog_tool["write_snapshot"](output_dir / "pristine-full-store.jsonl", lines, metadata)
    # utility_usage is nested in the existing TurnLogStore step, not a new step.
    # TASK-1624 removed the agent_bridge.store step (22 -> 21).
    assert len(json.loads((output_dir / "pristine-full-store.jsonl.meta.json").read_text())["bootstrap_manifest"]) == 19  # TASK-2879: the two probe stores are gone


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

    from scripts.schema_shared_upgrade import upgrade_shared_schema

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
    upgrade_source = Path(__file__).resolve().parents[1] / "scripts/schema_shared_upgrade.py"
    (evidence_dir / "upgrade-diff.json").write_text(json.dumps({
        "before": len(drift), "after": len(remaining), "database": config.POSTGRES_DATABASE,
        "source": str(upgrade_source.relative_to(Path(__file__).resolve().parents[1])),
        "upgrade_sha256": hashlib.sha256(upgrade_source.read_bytes()).hexdigest(),
        "before_sha256": hashlib.sha256((evidence_dir / "synthetic-legacy-before.jsonl").read_bytes()).hexdigest(),
        "after_sha256": hashlib.sha256((evidence_dir / "synthetic-legacy-after.jsonl").read_bytes()).hexdigest(),
    }, sort_keys=True) + "\n")


def test_llm_response_timing_columns_upgrade_in_place(full_store_db):
    """TASK-2114: an existing llm_response_records table gains nullable timing columns."""
    from llm_bawt.schema_bootstrap import bootstrap_full_store
    from llm_bawt.service.llm_response_store import LlmResponseStore

    config, engine = full_store_db
    bootstrap_full_store(config, engine)
    with engine.begin() as conn:
        conn.exec_driver_sql("ALTER TABLE public.llm_response_records DROP COLUMN wait_ms, DROP COLUMN stream_ms")
    LlmResponseStore._schema_guard.reset_for_tests(engine)
    LlmResponseStore(engine).ensure_schema()
    LlmResponseStore(engine).ensure_schema()  # idempotent
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT column_name, is_nullable, data_type FROM information_schema.columns "
            "WHERE table_name = 'llm_response_records' AND column_name IN ('wait_ms', 'stream_ms')"
        )).all()
    assert sorted(rows) == [("stream_ms", "YES", "integer"), ("wait_ms", "YES", "integer")]


def test_restart_bootstraps_succeed_while_a_dump_holds_every_table(full_store_db):
    """TASK-3738: pg_dump holds ACCESS SHARE on every table for its whole run.

    A restart re-runs each store's bootstrap. On a current schema none may need
    ACCESS EXCLUSIVE, or that store stays down until the dump ends.
    """
    from llm_bawt.memory.model_catalog_migration import ensure_model_catalog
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
            if label.endswith(":migrate_model_catalog"):
                # The explicit migration always runs its DDL; a service start
                # goes through this check instead.
                def action():
                    return ensure_model_catalog(engine)
            try:
                action()
            except Exception as exc:
                blocked[label] = str(exc)[:300]
    assert blocked == {}


def test_the_first_upgrade_of_an_existing_install_succeeds_while_a_dump_runs(full_store_db):
    """TASK-3977: every revision replays there, and none may wait for the dump."""
    from llm_bawt.schema_bootstrap import bootstrap_full_store
    from llm_bawt.utils import alembic_state
    from llm_bawt.utils.db import get_shared_engine

    config, plain_engine = full_store_db
    engine = get_shared_engine(config)  # the service engine, with its lock_timeout
    bootstrap_full_store(config, engine)
    alembic_state._reset_cache_for_tests()
    with plain_engine.connect() as dump, dump.begin():
        tables = dump.execute(text(
            "SELECT format('%I.%I', schemaname, tablename) FROM pg_tables WHERE schemaname = 'public'"
        )).scalars().all()
        dump.exec_driver_sql(f"LOCK TABLE {', '.join(tables)} IN ACCESS SHARE MODE")
        assert alembic_state.upgrade_on_startup(engine)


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
    """TASK-3977: the app marks and upgrades every database at startup. On a fresh
    one that runs before the stores build their tables, on an existing one after."""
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
        assert alembic_state.upgrade_on_startup(engine)

    def stores():
        bootstrap_full_store(config, engine)

    fresh = catalog(start, stores)
    existing = catalog(stores, start)
    assert tool["compare"](fresh, existing) == []
