"""Scheduling review regressions. SQLite memory only; no bots, models or services."""
import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import (Column, DateTime, JSON, MetaData, String,
                        Table, create_engine, event, insert, select, text)
from sqlalchemy.pool import StaticPool

from llm_bawt.inter_bot_delivery import DeliveryRecord, InterBotDeliveryStore
from llm_bawt.prompt_purge import PromptPurgeGuard
from llm_bawt.service.routes import inter_bot_deliveries as routes


@pytest.fixture
def engine():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    with engine.connect() as conn:
        conn.execute(text("PRAGMA foreign_keys=ON"))
    yield engine
    engine.dispose()


def delivery_row(delivery_id, metadata):
    now = datetime.now(timezone.utc)
    return dict(id=delivery_id, sender_bot_id="scheduler:owner-hash", target_bot_id="test",
                author_entity_type="user", author_entity_id="owner", message="Private prompt",
                user_message_id="message-" + delivery_id, turn_id="turn-" + delivery_id,
                metadata_json=metadata, status="QUEUED", attempt_count=0, max_attempts=5,
                created_at=now, updated_at=now, available_at=now)


@pytest.fixture
def delivery_api(engine, monkeypatch):
    metadata = MetaData()
    table = Table("inter_bot_deliveries", metadata,
                  Column("ordinal", String, primary_key=True),
                  *(Column(key, JSON if key == "metadata_json" else
                           DateTime if key.endswith("_at") else String)
                    for key in delivery_row("", {})))
    metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(insert(table), [
            dict(delivery_row("ordinary", {}), ordinal="1"),
            dict(delivery_row("private", {"prompt_schedule": {
                "schedule_id": "private-job", "occurrence_id": "private-run",
                "scheduled_for": "2026-09-15T00:00:00Z"}}), ordinal="2"),
            dict(delivery_row("malformed-private", {"prompt_schedule": {}}), ordinal="3"),
        ])
    store = InterBotDeliveryStore.__new__(InterBotDeliveryStore)
    store.engine = engine
    # Use typed rows here; raw SQLite timestamp strings aren't production datetimes.
    def get(delivery_id, **_kw):
        with engine.connect() as conn:
            row = conn.execute(select(table).where(table.c.id == delivery_id)).mappings().first()
            return DeliveryRecord.from_mapping(row) if row else None
    store.get = get
    store.cancel = Mock(return_value=None)
    dispatcher = SimpleNamespace(store=store, _emit=AsyncMock())
    monkeypatch.setattr(routes, "_dispatcher", lambda: dispatcher)
    # Preserve the real SQL list/filter but adapt only SQLite timestamp values.
    original = store.list
    store.list = lambda **kw: [get(row.id) for row in original(**kw)]
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        yield client, store, dispatcher


@pytest.mark.parametrize("owner", ["owner", "another-ui-owner"])
@pytest.mark.parametrize("delivery_id", ["private", "malformed-private"])
def test_generic_delivery_read_and_cancel_never_expose_prompt_receipts(delivery_api, owner, delivery_id):
    client, store, dispatcher = delivery_api
    assert client.get(f"/v1/inter-bot-deliveries/{delivery_id}?user={owner}").status_code == 404
    assert client.post(f"/v1/inter-bot-deliveries/{delivery_id}/cancel?user={owner}").status_code == 404
    store.cancel.assert_not_called()
    dispatcher._emit.assert_not_called()
    # Internal scheduling reads are unaffected.
    assert store.get(delivery_id).status == "QUEUED"


def test_generic_delivery_list_filters_before_limit(delivery_api):
    client, store, _ = delivery_api
    response = client.get("/v1/inter-bot-deliveries?limit=1&target_bot_id=test&status=queued")
    assert response.status_code == 200
    assert response.json()["total"] == 1
    assert [row["delivery_id"] for row in response.json()["deliveries"]] == ["ordinary"]
    assert len(store.list(limit=10)) == 3
    assert client.get("/v1/inter-bot-deliveries/ordinary").status_code == 200


def test_ordinary_delivery_cancel_remains_available(delivery_api):
    from dataclasses import replace
    client, store, dispatcher = delivery_api
    store.cancel.return_value = replace(store.get("ordinary"), status="CANCELLED")
    assert client.post("/v1/inter-bot-deliveries/ordinary/cancel").status_code == 200
    store.cancel.assert_called_once_with("ordinary")
    dispatcher._emit.assert_awaited_once()


def test_mcp_cancel_cannot_bypass_generic_route(delivery_api, monkeypatch):
    # Import the registration root first (the tool module re-exports through it).
    from llm_bawt.mcp_server import server  # noqa: F401
    from llm_bawt.mcp_server import inter_bot_tools
    client, store, _ = delivery_api
    class LocalClient:
        def __init__(self, **_):
            pass

        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def post(self, url, **kwargs):
            return client.post(url.split(inter_bot_tools._APP_BASE_URL)[1])
    monkeypatch.setattr(inter_bot_tools.httpx, "AsyncClient", LocalClient)
    result = asyncio.run(inter_bot_tools.cancel_delivery("private"))
    assert result["status_code"] == 404
    store.cancel.assert_not_called()


def schedule_tables(engine):
    from llm_bawt.service.scheduler import create_scheduler_tables
    from llm_bawt.service.prompt_schedule_store import PromptScheduleStore
    from llm_bawt.service.prompt_timing import PromptTiming
    create_scheduler_tables(engine)
    store = PromptScheduleStore(engine)
    now = datetime.now(timezone.utc)
    job = store.create(owner="owner", bot_id="test", name="Test", prompt="Test",
                       timing=PromptTiming(kind="once", once_at=now + timedelta(seconds=1)), now=now)
    run = store.reserve_due(now + timedelta(seconds=1))[0]
    return job, run


@pytest.mark.parametrize("state", ["pending", "queued", "running", "unknown"])
def test_purge_refuses_active_or_unknown_occurrences(engine, state):
    job, run = schedule_tables(engine)
    with engine.begin() as conn:
        conn.execute(text("UPDATE prompt_occurrences SET state=:state WHERE run_id=:run"),
                     {"state": state, "run": run})
    with pytest.raises(ValueError, match="active or unknown"):
        with engine.begin() as conn:
            guard = PromptPurgeGuard(conn)
            guard.guard({"test"})
            guard.delete_jobs("test")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM scheduled_jobs WHERE id=:id"), {"id": job}).scalar_one() == 1


@pytest.mark.parametrize("state", ["succeeded", "failed", "skipped", "cancelled"])
def test_purge_deletes_terminal_companions_before_fk_parents(engine, state):
    schedule_tables(engine)
    with engine.begin() as conn:
        conn.execute(text("UPDATE prompt_occurrences SET state=:state"), {"state": state})
        guard = PromptPurgeGuard(conn)
        guard.guard({"test"})
        counts = guard.delete_jobs("test")
        assert counts == {"prompt_occurrences": 1, "prompt_schedules": 1, "job_runs": 1, "scheduled_jobs": 1}


@pytest.mark.parametrize("status,accepted", [("QUEUED", None), ("DISPATCHING", None),
                                             ("STEERING", "accepted"), ("FAILED", "accepted"),
                                             ("CANCELLED", "accepted"), ("UNKNOWN", None)])
def test_purge_guards_unlinked_prompt_deliveries(engine, status, accepted):
    with engine.begin() as conn:
        conn.execute(text("""CREATE TABLE inter_bot_deliveries (target_bot_id TEXT,
            metadata_json TEXT, status TEXT, transport_accepted_at TEXT)"""))
        conn.execute(text("""INSERT INTO inter_bot_deliveries VALUES
            ('test', :meta, :status, :accepted)"""),
            {"meta": json.dumps({"prompt_schedule": {"schedule_id": "job", "occurrence_id": "run"}}),
             "status": status, "accepted": accepted})
        with pytest.raises(ValueError, match="deliveries are active or unknown"):
            PromptPurgeGuard(conn).guard({"test"})
        PromptPurgeGuard(conn).guard({"another-bot"})


def test_purge_checks_delivery_receipts_after_schedule_target_changes(engine):
    job, run = schedule_tables(engine)
    with engine.begin() as conn:
        conn.execute(text("UPDATE prompt_occurrences SET state='succeeded', delivery_id='delivery'"))
        conn.execute(text("""CREATE TABLE inter_bot_deliveries (id TEXT, target_bot_id TEXT,
            metadata_json TEXT, status TEXT, transport_accepted_at TEXT)"""))
        conn.execute(text("""INSERT INTO inter_bot_deliveries VALUES
            ('delivery', 'old-target', :meta, 'QUEUED', NULL)"""),
            {"meta": json.dumps({"prompt_schedule": {"schedule_id": job, "occurrence_id": run}})})
        with pytest.raises(ValueError, match="deliveries are active or unknown"):
            PromptPurgeGuard(conn).guard({"test"})


def test_purge_child_deletes_roll_back_with_caller_transaction(engine):
    schedule_tables(engine)
    with engine.begin() as conn:
        conn.execute(text("UPDATE prompt_occurrences SET state='cancelled'"))
    with pytest.raises(RuntimeError, match="interrupted purge"):
        with engine.begin() as conn:
            guard = PromptPurgeGuard(conn)
            guard.guard({"test"})
            guard.delete_jobs("test")
            raise RuntimeError("interrupted purge")
    with engine.connect() as conn:
        for table in ("prompt_occurrences", "prompt_schedules", "job_runs", "scheduled_jobs"):
            assert conn.execute(text(f"SELECT count(*) FROM {table}")).scalar_one() == 1


@pytest.fixture
def purge_runtime(engine, monkeypatch):
    """Run actual purge entrypoints on SQLite with only PG syntax adapted."""
    import sqlalchemy
    from llm_bawt import runtime_settings
    schedule_tables(engine)
    with engine.begin() as conn:
        for table, columns in {
            "messages": "bot_id TEXT",
            "forgotten_messages": "bot_id TEXT",
            "bot_profiles": "slug TEXT, include_in_global_search BOOLEAN DEFAULT 1",
            "bot_profile_tags": "bot_slug TEXT, tag_slug TEXT",
            "runtime_settings": "scope_type TEXT, scope_id TEXT",
            "entity_profiles": "entity_type TEXT, entity_id TEXT",
            "entity_profile_attributes": "entity_type TEXT, entity_id TEXT, owner_bot_id TEXT",
            "prompt_template_versions": "scope_type TEXT, scope_id TEXT",
            "prompt_templates": "scope_type TEXT, scope_id TEXT",
            "tool_call_records": "bot_id TEXT", "turn_logs": "bot_id TEXT",
        }.items():
            conn.execute(text(f"CREATE TABLE {table} ({columns})"))
        conn.execute(text("INSERT INTO messages VALUES ('test')"))
        conn.execute(text("INSERT INTO turn_logs VALUES ('test')"))
    def translate(conn, cursor, sql, parameters, context, many):
        if "FROM information_schema.tables" in sql:
            sql = "SELECT name FROM sqlite_master WHERE type='table'"
        elif sql.lstrip().startswith("LOCK TABLE"):
            sql = "SELECT 1"  # SQLite has no table locks; the PG fence is proven in test_bot_tags_pg
        return sql.replace("entity_type::text", "entity_type").replace("btrim(", "trim("), parameters
    event.listen(engine, "before_cursor_execute", translate, retval=True)
    monkeypatch.setattr(sqlalchemy, "create_engine", lambda *a, **kw: SimpleNamespace(
        connect=engine.connect, dispose=lambda: None))
    monkeypatch.setattr(runtime_settings, "has_database_credentials", lambda config: True)
    from llm_bawt.utils import db
    monkeypatch.setattr(db, "get_shared_engine", lambda config: engine)
    return runtime_settings, SimpleNamespace(), engine


@pytest.mark.parametrize("cleanup", [False, True])
def test_runtime_purge_entrypoints_guard_before_any_mutation(purge_runtime, cleanup):
    runtime, config, engine = purge_runtime
    statements = []
    event.listen(engine, "before_cursor_execute", lambda conn, cursor, sql, *args: statements.append(sql))
    with pytest.raises(ValueError, match="active or unknown"):
        if cleanup:
            runtime.purge_orphaned_shared_rows(config)
        else:
            runtime.purge_bot_data(config, "test")
    assert not any(sql.lstrip().upper().startswith(("DELETE", "DROP")) for sql in statements)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM messages")).scalar_one() == 1
        assert conn.execute(text("SELECT count(*) FROM turn_logs")).scalar_one() == 1


@pytest.mark.parametrize("cleanup", [False, True])
def test_runtime_purge_entrypoints_honor_prompt_fk_order(purge_runtime, cleanup):
    runtime, config, engine = purge_runtime
    with engine.begin() as conn:
        conn.execute(text("UPDATE prompt_occurrences SET state='cancelled'"))
    result = (runtime.purge_orphaned_shared_rows(config) if cleanup else
              runtime.purge_bot_data(config, "test"))
    assert result["deleted_rows"]["prompt_occurrences"] == 1
    assert result["deleted_rows"]["prompt_schedules"] == 1
    assert result["deleted_rows"]["job_runs"] == 1
    assert result["deleted_rows"]["scheduled_jobs"] == 1


def test_orphan_cleanup_dry_run_does_not_mutate_active_prompts(purge_runtime):
    runtime, config, engine = purge_runtime
    result = runtime.purge_orphaned_shared_rows(config, dry_run=True)
    assert result["orphaned_bot_ids"] == ["test"]
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM prompt_occurrences")).scalar_one() == 1


def test_purge_optional_tables_and_other_bot_preserved(engine):
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE scheduled_jobs (id TEXT PRIMARY KEY, bot_id TEXT)"))
        conn.execute(text("CREATE TABLE job_runs (id TEXT PRIMARY KEY, job_id TEXT REFERENCES scheduled_jobs(id))"))
        conn.execute(text("INSERT INTO scheduled_jobs VALUES ('a','test'),('b','other')"))
        conn.execute(text("INSERT INTO job_runs VALUES ('ra','a'),('rb','b')"))
        guard = PromptPurgeGuard(conn)
        guard.guard({"test"})
        assert guard.delete_jobs("test") == {"job_runs": 1, "scheduled_jobs": 1}
        assert conn.execute(text("SELECT id FROM scheduled_jobs")).scalar_one() == "b"
