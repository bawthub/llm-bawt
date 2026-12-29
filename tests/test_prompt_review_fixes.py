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

from tests.bot_purge_rows import purge_rows
from llm_bawt.delivery.store import DeliveryRecord, InterBotDeliveryStore
from llm_bawt.bot_purge_execute import delete_scoped_rows
from llm_bawt.prompts.purge import PromptPurgeGuard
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
                metadata_json=metadata, status="QUEUED",
                payload_json={"messages": [{"role": "user", "content": "Private prompt"}]}, attempt_count=0, max_attempts=5,
                created_at=now, updated_at=now, available_at=now)


@pytest.fixture
def delivery_api(engine, monkeypatch):
    metadata = MetaData()
    table = Table("inter_bot_deliveries", metadata,
                  Column("ordinal", String, primary_key=True),
                  *(Column(key, JSON if key.endswith("_json") else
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
            dict(delivery_row("wake-up", {"prompt_schedule": {
                "schedule_id": "job", "occurrence_id": "run", "owner_user_id": "owner"}}), ordinal="4"),
            dict(delivery_row("reminder", {"prompt_schedule": {
                "schedule_id": "job", "occurrence_id": "run", "owner_user_id": "owner",
                "for_user": True}}), ordinal="5"),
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
    assert len(store.list(limit=10)) == 5
    assert client.get("/v1/inter-bot-deliveries/ordinary").status_code == 200


def test_ordinary_delivery_cancel_remains_available(delivery_api):
    from dataclasses import replace
    client, store, dispatcher = delivery_api
    store.cancel.return_value = replace(store.get("ordinary"), status="CANCELLED")
    assert client.post("/v1/inter-bot-deliveries/ordinary/cancel").status_code == 200
    store.cancel.assert_called_once_with("ordinary", notify=True)
    dispatcher._emit.assert_awaited_once()


@pytest.mark.parametrize(("delivery_id", "user", "cancels"), [
    ("wake-up", "owner", True), ("wake-up", "someone-else", False), ("reminder", "owner", False)])
def test_the_owner_cancels_a_wake_up_shown_waiting_in_the_chat(delivery_api, delivery_id, user, cancels):
    """TASK-4824: every message drawn in the queue has a working Cancel."""
    from dataclasses import replace
    client, store, _ = delivery_api
    store.cancel.return_value = replace(store.get(delivery_id), status="CANCELLED")
    response = client.post(f"/v1/inter-bot-deliveries/{delivery_id}/cancel?user_id={user}")
    assert response.status_code == (200 if cancels else 404)
    assert store.cancel.called is cancels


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
    from tests.scheduler_tables import create_schedule, create_scheduler_tables
    from llm_bawt.service.scheduled_prompts.store import PromptScheduleStore
    from llm_bawt.utils.prompt_timing import PromptTiming
    create_scheduler_tables(engine)
    now = datetime.now(timezone.utc)
    job = create_schedule(engine, timing=PromptTiming(kind="once", once_at=now + timedelta(seconds=1)), now=now)
    run = PromptScheduleStore(engine).reserve_due(now + timedelta(seconds=1))[0]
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
            delete_scoped_rows(conn, "test", guard.tables)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM scheduled_jobs WHERE id=:id"), {"id": job}).scalar_one() == 1


@pytest.mark.parametrize("state", ["succeeded", "failed", "skipped", "cancelled"])
def test_purge_deletes_terminal_companions_before_fk_parents(engine, state):
    schedule_tables(engine)
    with engine.begin() as conn:
        conn.execute(text("UPDATE prompt_occurrences SET state=:state"), {"state": state})
        guard = PromptPurgeGuard(conn)
        guard.guard({"test"})
        counts = delete_scoped_rows(conn, "test", guard.tables)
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


@pytest.mark.parametrize("linked", [True, False])
def test_purge_allows_an_accepted_failure_only_once_its_run_is_settled(engine, linked):
    job, run = schedule_tables(engine)
    with engine.begin() as conn:
        conn.execute(text("UPDATE prompt_occurrences SET state='failed', delivery_id=:id"),
                     {"id": "delivery" if linked else None})
        conn.execute(text("""CREATE TABLE inter_bot_deliveries (id TEXT, target_bot_id TEXT,
            metadata_json TEXT, status TEXT, transport_accepted_at TEXT)"""))
        conn.execute(text("""INSERT INTO inter_bot_deliveries VALUES
            ('delivery', 'test', :meta, 'FAILED', 'accepted')"""),
            {"meta": json.dumps({"prompt_schedule": {"schedule_id": job, "occurrence_id": run}})})
        if linked:
            PromptPurgeGuard(conn).guard({"test"})
        else:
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
            delete_scoped_rows(conn, "test", guard.tables)
            raise RuntimeError("interrupted purge")
    with engine.connect() as conn:
        for table in ("prompt_occurrences", "prompt_schedules", "job_runs", "scheduled_jobs"):
            assert conn.execute(text(f"SELECT count(*) FROM {table}")).scalar_one() == 1


@pytest.fixture
def purge_engine(engine):
    """The schedule tables beside a message and a turn of the same bot."""
    schedule_tables(engine)
    with engine.begin() as conn:
        for table in ("messages", "turn_logs"):
            conn.execute(text(f"CREATE TABLE {table} (id TEXT, bot_id TEXT)"))
            conn.execute(text(f"INSERT INTO {table} VALUES ('a', 'test')"))
    return engine


def test_purge_guards_before_any_mutation(purge_engine):
    statements = []
    event.listen(purge_engine, "before_cursor_execute", lambda conn, cursor, sql, *args: statements.append(sql))
    with pytest.raises(ValueError, match="active or unknown"):
        purge_rows(purge_engine, "test")
    assert not any(sql.lstrip().upper().startswith(("DELETE", "DROP")) for sql in statements)


def test_purge_honors_prompt_fk_order(purge_engine):
    with purge_engine.begin() as conn:
        conn.execute(text("UPDATE prompt_occurrences SET state='cancelled'"))
    assert purge_rows(purge_engine, "test") == {
        "messages": 1, "turn_logs": 1,
        "prompt_occurrences": 1, "prompt_schedules": 1, "job_runs": 1, "scheduled_jobs": 1}


def test_purge_optional_tables_and_other_bot_preserved(engine):
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE scheduled_jobs (id TEXT PRIMARY KEY, bot_id TEXT)"))
        conn.execute(text("CREATE TABLE job_runs (id TEXT PRIMARY KEY, job_id TEXT REFERENCES scheduled_jobs(id))"))
        conn.execute(text("INSERT INTO scheduled_jobs VALUES ('a','test'),('b','other')"))
        conn.execute(text("INSERT INTO job_runs VALUES ('ra','a'),('rb','b')"))
        guard = PromptPurgeGuard(conn)
        guard.guard({"test"})
        assert delete_scoped_rows(conn, "test", guard.tables) == {"job_runs": 1, "scheduled_jobs": 1}
        assert conn.execute(text("SELECT id FROM scheduled_jobs")).scalar_one() == "b"
