"""Hermetic scheduler configuration API and execution-policy regression tests."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine, select

from llm_bawt.service.job_parameters import JobParameterRegistry
from llm_bawt.service.routes import jobs as routes
from llm_bawt.service.scheduler import JobRun, JobScheduler, JobType, ScheduledJob

DEFAULTS = {"user_id": "system", "retention_days": 14, "dry_run": False}


@pytest.fixture
def api(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    ScheduledJob.__table__.create(engine)
    JobRun.__table__.create(engine)
    with Session(engine) as session:
        session.add(ScheduledJob(id="sweep", job_type=JobType.TOOL_RESULT_GC, bot_id="*",
                                 enabled=False, interval_minutes=5))
        session.add(ScheduledJob(id="legacy", job_type=JobType.MEDIA_GC, bot_id="fixture",
                                 config_json='{"legacy_key":42}'))
        session.add(ScheduledJob(id="prompt", job_type=JobType.SEND_PROMPT, bot_id="fixture"))
        session.commit()
    monkeypatch.setattr(routes, "_get_scheduler_engine", lambda: engine)
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        yield client, engine
    engine.dispose()


def _store(engine, **changes):
    """Write ``changes`` to the sweep's row and return it detached."""
    with Session(engine) as session:
        row = session.get(ScheduledJob, "sweep")
        for key, value in changes.items():
            setattr(row, key, value)
        session.add(row)
        session.commit()
        session.refresh(row)
        session.expunge(row)
    return row


def _listed(client):
    return client.get("/v1/jobs?job_type=tool_result_gc").json()["jobs"][0]


def test_listing_effective_defaults_and_unmigrated_compatibility(api):
    client, _ = api
    rows = {row["id"]: row for row in client.get("/v1/jobs").json()["jobs"]}
    assert "prompt" not in rows
    assert rows["sweep"]["parameters"] == DEFAULTS
    assert rows["sweep"]["parameter_schema"]["properties"]["retention_days"]["minimum"] == 0
    assert "grace_days" in rows["legacy"]["parameter_schema"]["properties"]
    assert rows["legacy"]["parameters"] is None
    assert rows["legacy"]["configuration_error"]  # Unknown stored key needs repair.


def test_patch_persists_and_resumes_without_immediate_execution(api):
    client, engine = api
    before = datetime.now(timezone.utc).replace(tzinfo=None)
    response = client.patch("/v1/jobs/sweep", json={
        "enabled": True, "interval_minutes": 9, "parameters": {"retention_days": 30, "dry_run": True},
    })
    assert response.status_code == 200, response.text
    row = _store(engine)
    assert row.enabled and row.interval_minutes == 9
    assert row.next_run_at >= before + timedelta(minutes=9)
    assert json.loads(row.config_json) == {"retention_days": 30, "dry_run": True}
    assert client.patch("/v1/jobs/sweep", json={"parameters": {"retention_days": 12}}).status_code == 200
    edited = _store(engine)
    assert edited.next_run_at == row.next_run_at
    assert json.loads(edited.config_json) == {"retention_days": 12, "dry_run": True}


@pytest.mark.parametrize("payload", [
    {"interval_minutes": 0}, {"interval_minutes": 525601}, {"interval_minutes": True},
    {"interval_minutes": "5"}, {"interval_minutes": None}, {"enabled": "true"},
    {"enabled": None}, {"parameters": None}, {"unexpected": 1},
    {"parameters": {"retention_days": -1}}, {"parameters": {"retention_days": True}},
    {"parameters": {"retention_days": 1.5}}, {"parameters": {"retention_days": "14"}},
    {"parameters": {"dry_run": "false"}}, {"parameters": {"unknown": 1}},
])
def test_invalid_updates_are_atomic(api, payload):
    client, engine = api
    response = client.patch("/v1/jobs/sweep", json=payload)
    assert response.status_code == 422, response.text
    row = _store(engine)
    assert row.config_json is None and not row.enabled and row.interval_minutes == 5


def test_legacy_cadence_changes_preserve_opaque_config(api):
    client, engine = api
    assert client.patch("/v1/jobs/legacy", json={"enabled": False, "interval_minutes": 90}).status_code == 200
    assert client.patch("/v1/jobs/legacy", json={"parameters": {}}).status_code == 422
    with Session(engine) as session:
        row = session.get(ScheduledJob, "legacy")
        assert row.config_json == '{"legacy_key":42}'
        assert row.interval_minutes == 90 and not row.enabled
    assert client.patch("/v1/jobs/prompt", json={"enabled": True}).status_code == 404
    assert client.patch("/v1/jobs/missing", json={"enabled": True}).status_code == 404


def test_invalid_stored_value_visible_and_repairable(api):
    client, engine = api
    _store(engine, config_json='{"retention_days":-5}')
    row = _listed(client)
    assert row["configuration_error"] and row["parameters"] is None
    assert client.patch("/v1/jobs/sweep", json={"enabled": True}).status_code == 422
    assert client.patch("/v1/jobs/sweep", json={"enabled": False}).status_code == 200
    assert client.patch("/v1/jobs/sweep", json={"parameters": {"retention_days": 20}}).status_code == 200
    assert _listed(client)["configuration_error"] is None


@pytest.mark.parametrize("stored", [
    {"unknown_key": "preserve", "retention_days": 35}, {"retention_days": -5, "dry_run": True},
])
def test_pause_and_cadence_do_not_repair_or_replace_invalid_parameters(api, stored):
    client, engine = api
    original = json.dumps(stored)
    _store(engine, enabled=True, config_json=original)
    listed = _listed(client)
    assert listed["parameters"] is None and listed["configuration_error"]
    assert listed["stored_parameters"] == {k: v for k, v in stored.items() if k != "unknown_key"}
    for patch in ({"enabled": False}, {"interval_minutes": 45}):
        assert client.patch("/v1/jobs/sweep", json=patch).status_code == 200
        row = _store(engine)
        assert not row.enabled and row.config_json == original
    if "unknown_key" not in stored:
        assert client.patch("/v1/jobs/sweep", json={"parameters": {"retention_days": 15}}).status_code == 200
        assert json.loads(_store(engine).config_json) == {**stored, "retention_days": 15}


def test_registry_rejects_nonobjects_and_leaves_unregistered_configs_unparsed():
    with pytest.raises(ValueError):
        JobParameterRegistry.resolve("tool_result_gc", "[]")
    assert JobParameterRegistry.describe("send_prompt", "not-json")["configuration_error"] is None


def test_invalid_configuration_is_recorded_without_executing(api, monkeypatch):
    _, engine = api
    job = _store(engine, enabled=True, config_json='{"retention_days":-1}')
    processor = SimpleNamespace(process_task=AsyncMock(side_effect=AssertionError("must not execute")))
    scheduler = JobScheduler(engine, processor)
    monkeypatch.setattr(scheduler, "_has_new_activity_for_job", Mock(return_value=(True, None)))
    asyncio.run(scheduler._execute_single_job(job))
    processor.process_task.assert_not_awaited()
    with Session(engine) as session:
        failed = session.exec(select(JobRun)).one()
        assert failed.status.value == "failed" and "retention_days" in failed.error_message
