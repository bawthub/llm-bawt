"""What a person has coming up on the homepage (TASK-4086)."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine

from agent_bridge.ui_stream import unified_stream_keys
from llm_bawt import redis_clients
from llm_bawt.service import coming_up
from llm_bawt.service.scheduled_prompts.management import PromptManagement
from llm_bawt.service.scheduled_prompts.models import PromptOccurrence, PromptSchedule
from llm_bawt.service.routes import prompt_schedules as routes
from llm_bawt.service.scheduler import JobRun
from tests.scheduler_tables import create_schedule, create_scheduler_tables

NOW = datetime.now(UTC).replace(microsecond=0)
REAL_PUBLISH = redis_clients.publish_ui_event
API, SAM = "/v1/prompt-schedules", {"user": "sam"}


@pytest.fixture
def sent(monkeypatch):
    events = []
    monkeypatch.setattr(redis_clients, "publish_ui_event", lambda bot, user, event: events.append((user, event)) or True)
    monkeypatch.setattr(coming_up, "_last_sent", {})
    return events


@pytest.fixture
def engine(sent):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    create_scheduler_tables(engine)
    with engine.begin() as conn:  # reports are PostgreSQL only: test_topic_report_routes_pg.py
        conn.execute(text("CREATE TABLE topic_watches (id, bot_id, user_id, topic, state, cadence, local_time, timezone, due_at, updated_at)"))
        conn.execute(text("CREATE TABLE topic_reports (id, watch_id, topic, status, slot, updated_at, opened_at)"))
    yield engine
    engine.dispose()


@pytest.fixture
def client(engine, monkeypatch):
    monkeypatch.setattr(routes, "management", lambda: PromptManagement(engine))
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        yield client


def remind(engine, name="Call the dentist", *, hours=1, owner="sam", creator="helper", for_user=True, **timing):
    timing = timing or {"kind": "once", "once_at": NOW + timedelta(hours=hours)}
    return create_schedule(engine, timing=timing, now=NOW, owner=owner, bot_id="helper", name=name,
                           creator_bot_id=creator, for_user=for_user)


def ran(engine, job, state, *, ago=timedelta(hours=1), kind="scheduled", done=False):
    with Session(engine) as session, session.begin():
        run = JobRun(job_id=job, bot_id="helper", started_at=NOW - ago)
        session.add(run)
        session.flush()
        session.add(PromptOccurrence(run_id=run.id, job_id=job, occurrence_key=run.id, kind=kind, state=state,
                                     scheduled_for=NOW - ago, schedule_revision=1, snapshot_json={}, created_at=NOW - ago))
        if done:
            session.get(PromptSchedule, job).lifecycle = "completed"
        return run.id


def shown(engine, user="sam"):
    return [(item["kind"], item["title"]) for item in coming_up.read(engine, user, NOW)["items"]]


def test_only_what_the_person_asked_for_soonest_first(engine):
    remind(engine, "Later", hours=5)
    remind(engine, "Made by hand", hours=2, creator=None, for_user=False)
    remind(engine, "A bot's own wake-up", for_user=False)
    remind(engine, "Someone else's", owner="alex")
    remind(engine, "Plan the week", kind="cron", cron_expression="0 18 * * 0", timezone="America/Denver")
    items = coming_up.read(engine, "sam", NOW)["items"]
    assert {item["title"] for item in items} == {"Later", "Made by hand", "Plan the week"}
    assert [item["at"] for item in items] == sorted(item["at"] for item in items)
    weekly = next(item for item in items if item["title"] == "Plan the week")
    assert (weekly["kind"], weekly["cron"], weekly["bot_id"]) == ("repeat", "0 18 * * 0", "helper")


def test_a_reminder_that_will_ring_is_marked(engine):
    create_schedule(engine, timing={"kind": "once", "once_at": NOW + timedelta(hours=1)}, now=NOW, owner="sam",
                    bot_id="helper", name="Call me", creator_bot_id="helper", for_user=True, ring=True)
    remind(engine, "Message me", hours=2)
    assert [(item["title"], item["ring"]) for item in coming_up.read(engine, "sam", NOW)["items"]] == [
        ("Call me", True), ("Message me", False)]


@pytest.mark.parametrize("state,reason", [("failed", "failed"), ("skipped", "late"), ("unknown", "unknown")])
def test_a_reminder_that_did_not_go_off_says_why_first(engine, state, reason):
    remind(engine, "Later")
    job = remind(engine, "Missed")
    ran(engine, job, state, done=True)
    items = coming_up.read(engine, "sam", NOW)["items"]
    assert [(item["kind"], item.get("reason")) for item in items] == [("missed", reason), ("once", None)]


def test_a_missed_notice_ends_after_a_later_run_or_a_week(engine):
    job = remind(engine, "Stretch", kind="interval", interval_seconds=3600, anchor_at=NOW + timedelta(hours=1))
    ran(engine, job, "failed", ago=timedelta(hours=3))
    ran(engine, job, "succeeded", ago=timedelta(hours=1), kind="manual")  # a test run settles nothing
    assert ("missed", "Stretch") in shown(engine)
    ran(engine, job, "succeeded", ago=timedelta(hours=2))
    assert shown(engine) == [("repeat", "Stretch")]
    ran(engine, remind(engine, "Old"), "failed", ago=timedelta(days=8), done=True)
    assert shown(engine) == [("repeat", "Stretch")]


def test_cancel_and_dismiss_can_both_be_undone(engine, client):
    job = remind(engine, "Call")
    assert client.delete(f"{API}/{job}", params=SAM).status_code == 200
    assert client.get(f"{API}/coming-up", params=SAM).json()["items"] == []
    assert client.post(f"{API}/{job}/restore", params=SAM).json()["lifecycle"] == "active"
    assert shown(engine) == [("once", "Call")]

    missed = remind(engine, "Missed")
    url = f"{API}/{missed}/runs/{ran(engine, missed, 'failed', done=True)}/dismiss"
    assert client.post(url, params={"user": "alex"}, json={}).status_code == 404
    assert client.post(url, params=SAM, json={}).status_code == 200
    assert shown(engine) == [("once", "Call")]
    client.post(url, params=SAM, json={"dismissed": False})
    assert shown(engine)[0] == ("missed", "Missed")


def test_a_finished_or_past_reminder_cannot_be_restored(engine, client):
    done = remind(engine, "Done")
    ran(engine, done, "succeeded", done=True)
    assert client.post(f"{API}/{done}/restore", params=SAM).status_code == 409
    past = remind(engine, "Past")
    client.delete(f"{API}/{past}", params=SAM)
    with Session(engine) as session, session.begin():
        row = session.get(PromptSchedule, past)
        row.timing_json = {**row.timing_json, "once_at": (NOW - timedelta(hours=1)).isoformat()}
    assert client.post(f"{API}/{past}/restore", params=SAM).status_code == 409


def test_examples_stop_once_the_person_ever_had_a_reminder(engine, client):
    remind(engine, "A bot's own wake-up", for_user=False)
    assert coming_up.read(engine, "sam", NOW)["reminded"] is False
    client.delete(f"{API}/{remind(engine)}", params=SAM)
    assert coming_up.read(engine, "sam", NOW)["reminded"] is True


def test_open_pages_get_the_whole_list_once_per_change(engine, client, sent):
    job = remind(engine, "Call")
    coming_up.publish_all(engine)
    coming_up.publish_all(engine)
    [(user, event)] = sent
    assert (user, event["_type"], event["user_id"]) == ("sam", "coming_up_changed", "sam")
    assert [item["title"] for item in event["items"]] == ["Call"]
    client.delete(f"{API}/{job}", params=SAM)
    assert sent[-1][1]["items"] == [] and len(sent) == 2


def test_an_unsent_change_is_sent_again(engine, monkeypatch):
    tries = []
    monkeypatch.setattr(redis_clients, "publish_ui_event", lambda *args: tries.append(args))
    remind(engine)
    coming_up.publish_all(engine)
    coming_up.publish_all(engine)
    assert len(tries) == 2


def test_the_list_goes_out_on_a_stream_open_pages_read(engine, monkeypatch):
    written = []
    monkeypatch.setattr(redis_clients, "app_redis", lambda _config: SimpleNamespace(
        xadd=lambda key, *_, **__: written.append(key), close=lambda: None))
    monkeypatch.setattr(coming_up, "_last_sent", {})
    monkeypatch.setattr(redis_clients, "publish_ui_event", REAL_PUBLISH)
    remind(engine)
    coming_up.publish_all(engine)
    assert len(written) == 1
    assert written[0] in unified_stream_keys(
        ["helper"], "sam", include_global=True, include_system=True, include_user_rows=True)
