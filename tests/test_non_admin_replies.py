"""TASK-4321: what the job, routing and integration replies leave out for a non-admin.

Each route is asked as a signed-in person, an admin, and a bot or internal caller.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet
from fastapi import APIRouter, FastAPI, Request
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine

from llm_bawt.api_auth.middleware import WEB_SERVER
from llm_bawt.bot_tags import TagSnapshot
from llm_bawt.integrations.connections import IntegrationConnections, IntegrationStore
from llm_bawt.integrations.credential_integrations import CredentialIntegrations
from llm_bawt.providers import crypto
from llm_bawt.providers.base import ConnectionRecord
from llm_bawt.service.routes import event_stream, integrations, jobs, message_routing, nextcloud_setup, providers
from llm_bawt.service.routes.service_auth import WEB_ADMIN_HEADER, WEB_USER_HEADER
from llm_bawt.service.scheduler import JobRun, JobStatus, JobType, ScheduledJob
from tests.support.stores import settings_store

CALLERS = {
    "member": {WEB_USER_HEADER: "bob"},
    "admin": {WEB_USER_HEADER: "alice", WEB_ADMIN_HEADER: "1"},
    "bot": {},
}
everyone = pytest.mark.parametrize("caller", CALLERS)
OWNER = "alice@example.com"


def client(*routers: APIRouter) -> TestClient:
    app = FastAPI()

    @app.middleware("http")
    async def web_server(request: Request, call_next):
        if request.headers.get(WEB_USER_HEADER):
            request.state.api_principal = WEB_SERVER
        return await call_next(request)

    for router in routers:
        app.include_router(router)
    return TestClient(app)


# ── Jobs ──

TAGS = TagSnapshot.from_rows([
    {"slug": "helper", "include_in_global_search": True, "tags": []},
    {"slug": "secretive", "include_in_global_search": True, "tags": ["private"]},
    {"slug": "legacy", "include_in_global_search": False, "tags": []},
])


@pytest.fixture
def job_api(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    ScheduledJob.__table__.create(engine)
    JobRun.__table__.create(engine)
    with Session(engine) as session:
        for bot in ("*", "system", "helper", "secretive", "legacy", "deleted"):
            session.add(ScheduledJob(
                id=f"job-{bot}", job_type=JobType.GUIDANCE_RUN, bot_id=bot, interval_minutes=60,
                config_json=json.dumps({"user_id": "alice", "max_evidence": 50})))
            session.add(JobRun(
                id=f"run-{bot}", job_id=f"job-{bot}", bot_id=bot, status=JobStatus.FAILED,
                error_message="alice's run failed", result_json=json.dumps({"user_id": "alice"})))
        session.add(ScheduledJob(
            id="job-broken", job_type=JobType.IDLE_CONTEXT_RESET, bot_id="*", interval_minutes=60,
            config_json=json.dumps({"protected_bot_ids": "secretive"})))
        # A job for every bot runs once per bot, so its runs name them.
        session.add(JobRun(id="run-shared", job_id="job-*", bot_id="secretive", status=JobStatus.SUCCESS))
        session.commit()
    tags = SimpleNamespace(value=TAGS)
    monkeypatch.setattr(jobs, "_get_scheduler_engine", lambda: engine)
    monkeypatch.setattr(jobs, "BotTags", lambda _engine: SimpleNamespace(snapshot=lambda: tags.value))
    yield SimpleNamespace(client=client(jobs.router), tags=tags)
    engine.dispose()


@everyone
def test_jobs(job_api, caller):
    reply = job_api.client.get("/v1/jobs", headers=CALLERS[caller])
    listed = {job["id"]: job for job in reply.json()["jobs"]}
    assert reply.json()["total_count"] == len(listed)
    helper = listed["job-helper"]
    broken = listed["job-broken"]
    if caller == "member":
        assert set(listed) == {"job-*", "job-system", "job-helper", "job-broken"}
        assert helper["parameters"] == {"max_evidence": 50}
        assert set(helper["parameter_schema"]["properties"]) == {"max_evidence"}
        assert helper["last_status"] == "failed" and helper["last_error"] is None
        assert broken["configuration_error"] == "Ask an admin to check this job's settings."
        assert broken["stored_parameters"] is None
        for hidden in ("alice", "secretive", "legacy"):
            assert hidden not in reply.text
    else:
        assert len(listed) == 7
        assert helper["parameters"] == {"user_id": "alice", "max_evidence": 50}
        assert helper["last_error"] == "alice's run failed"
        assert broken["stored_parameters"] == {"protected_bot_ids": "secretive"}


@everyone
def test_job_runs(job_api, caller):
    def ask(**query):
        return job_api.client.get("/v1/jobs/runs", params=query, headers=CALLERS[caller]).json()

    reply = ask(include_result=True)
    runs = {run["id"]: run for run in reply["runs"]}
    assert reply["total_count"] == len(runs)
    if caller == "member":
        assert set(runs) == {"run-*", "run-system", "run-helper"}
        assert "alice" not in json.dumps(reply)
        assert runs["run-helper"]["status"] == "failed"
        assert ask(bot_id="secretive")["runs"] == [] == ask(job_id="job-secretive")["runs"]
    else:
        assert len(runs) == 7
        assert runs["run-helper"]["error_message"] == "alice's run failed"
        assert runs["run-helper"]["result"] == {"user_id": "alice"}
        assert len(ask(bot_id="secretive")["runs"]) == 2


def test_unreadable_tags_hide_every_bots_jobs(job_api):
    job_api.tags.value = TagSnapshot.unavailable()
    for path, key in (("/v1/jobs", "jobs"), ("/v1/jobs/runs", "runs")):
        rows = job_api.client.get(path, headers=CALLERS["member"]).json()[key]
        assert {row["bot_id"] for row in rows} == {"*", "system"}
        assert len(job_api.client.get(path, headers=CALLERS["bot"]).json()[key]) == 7


# ── Message routing ──

@everyone
@pytest.mark.parametrize("path", ["config", "candidates"])
def test_routing_names_private_bots_only_to_admins_and_bots(monkeypatch, caller, path):
    rows = [{"bot_id": "helper", "exclusion_reasons": []},
            {"bot_id": "resting", "exclusion_reasons": ["inactive bot", "not opted in"]},
            {"bot_id": "secretive", "exclusion_reasons": ["private bot", "not opted in"]}]
    monkeypatch.setattr(message_routing, "_router", lambda: SimpleNamespace(
        candidates=lambda _request: {"candidates": list(rows)}))
    reply = client(message_routing.router).get(
        f"/v1/message-routing/{path}", params={"user_id": "bob"}, headers=CALLERS[caller])
    assert reply.json()["candidates"] == (rows[:2] if caller == "member" else rows)


# ── Integrations ──

@pytest.fixture
def connected(monkeypatch):
    fernet = Fernet(Fernet.generate_key())
    monkeypatch.setattr(crypto, "_get_fernet", lambda: fernet)
    store = object.__new__(IntegrationStore)
    store._store = settings_store()
    store.save(ConnectionRecord(provider="google-keep", status="connected", account=OWNER,
                                meta={"email": OWNER, "scopes": []}))
    store.save(ConnectionRecord(provider="client:google-keep", secret={"client_secret": "x"},
                                meta={"client_id": "sample-client", "redirect_uri": "https://alice.example.com/cb"}))
    store.save(ConnectionRecord(provider="workspace:google-keep", secret={"private_key": "x"},
                                meta={"subject": OWNER, "client_email": "robot@example.com"}))
    credentials = CredentialIntegrations(None, store=store)
    credentials.configure("sonarr", {"url": "https://sonarr.alice.example.com", "api_key": "x"})
    nextcloud = {"account": {"id": "alice", "display_name": "Alice"}, "bindings": [{"bot_id": "secretive"}]}
    setup = SimpleNamespace(
        status=lambda: nextcloud, rooms=lambda: {"rooms": ["Family"]}, bots=lambda: {"bots": ["secretive"]},
        descriptor=lambda: {"id": "nextcloud-talk", "configured": True, "connection": {
            "status": "connected", "connected": True, "account": "alice", "meta": {}}})
    monkeypatch.setattr(integrations, "get_service", lambda: SimpleNamespace(config=None))
    monkeypatch.setattr(integrations, "IntegrationConnections", lambda _: IntegrationConnections(None, store=store))
    monkeypatch.setattr(integrations, "CredentialIntegrations", lambda _: credentials)
    monkeypatch.setattr(nextcloud_setup, "manager", lambda: setup)

    async def speakers(_config, _http):
        return {"home": "https://ha.alice.example.com", "speakers": [{"name": "Alice's bedroom"}]}

    monkeypatch.setattr(integrations.home_audio, "list_speakers", speakers)
    return client(nextcloud_setup.router, integrations.router)


@everyone
def test_integrations_name_the_account_only_to_admins_and_bots(connected, caller):
    reply = connected.get("/v1/integrations", headers=CALLERS[caller])
    listed = {item["id"]: item for item in reply.json()["integrations"]}
    keep, sonarr, talk = listed["google-keep"], listed["sonarr"], listed["nextcloud-talk"]
    # Everyone sees what is connected.
    assert keep["connection"]["connected"] and talk["connection"]["connected"] and sonarr["configured"]
    assert keep["workspace"]["configured"] and keep["client"]["has_client_secret"]
    if caller == "member":
        for hidden in ("alice", "robot@example.com", "sample-client"):
            assert hidden not in reply.text
    else:
        assert keep["connection"]["account"] == OWNER
        assert keep["workspace"]["subject"] == OWNER
        assert keep["client"]["client_id"] == "sample-client"
        assert talk["connection"]["account"] == "alice"
        assert {"https://sonarr.alice.example.com"} <= {field.get("value") for field in sonarr["fields"]}


@pytest.fixture
def providers_api(monkeypatch):
    def adapter(provider: str, method: str, **extra):
        health = {"state": "ok", "detail": f"{provider} at https://box.alice.example.com"
                  if method == providers.AUTH_ENDPOINT else "expires soon"}
        return SimpleNamespace(
            id=provider, label=provider, auth_methods=(method,), health=lambda: health,
            descriptor=lambda: {"id": provider, "health": health, **extra, "connection": ConnectionRecord(
                provider=provider, status="connected", account=OWNER,
                meta={"base_url": "https://box.alice.example.com"}).public()})

    adapters = {"cloud": adapter("cloud", "api_key"),
                "local": adapter("local", providers.AUTH_ENDPOINT, endpoint_default="https://box.alice.example.com")}
    monkeypatch.setattr(providers, "get_service", lambda: SimpleNamespace(config=None))
    monkeypatch.setattr(providers, "all_adapters", lambda _config: list(adapters.values()))
    monkeypatch.setattr(providers, "stored_adapters", lambda _config: (list(adapters.values()), True))
    monkeypatch.setattr(providers, "get_adapter", lambda _config, provider: adapters.get(provider))
    return client(providers.router)


@everyone
def test_providers_name_the_account_and_server_only_to_admins_and_bots(providers_api, caller):
    listed = providers_api.get("/v1/providers", headers=CALLERS[caller])
    one = providers_api.get("/v1/providers/local", headers=CALLERS[caller])
    health = providers_api.get("/v1/providers/health", headers=CALLERS[caller])
    cloud, local = listed.json()["providers"]
    # Everyone sees what is connected and whether it works.
    assert cloud["connection"]["connected"] and local["connection"]["connected"] and one.json() == local
    assert cloud["health"]["detail"] == "expires soon"
    assert [row["state"] for row in health.json()["providers"]] == ["ok", "ok"]
    if caller == "member":
        assert "alice" not in listed.text + one.text + health.text
    else:
        assert cloud["connection"]["account"] == OWNER
        assert local["endpoint_default"] == local["connection"]["meta"]["base_url"] == "https://box.alice.example.com"
        assert "box.alice" in health.json()["providers"][1]["detail"]


@everyone
def test_github_installations_are_an_admins(providers_api, caller):
    reply = providers_api.get("/v1/providers/github/installations", headers=CALLERS[caller])
    # No GitHub adapter here, so an allowed caller gets as far as "not available".
    assert reply.status_code == (403 if caller == "member" else 404)


@everyone
@pytest.mark.parametrize("path", [
    "nextcloud-talk/status", "nextcloud-talk/rooms", "nextcloud-talk/bots", "home-assistant/speakers"])
def test_what_is_behind_a_connection_is_an_admins(connected, caller, path):
    reply = connected.get(f"/v1/integrations/{path}", headers=CALLERS[caller])
    assert reply.status_code == (403 if caller == "member" else 200)
    if caller == "member":
        assert reply.json()["detail"]["code"] == "admin_required"
        assert "alice" not in reply.text.lower()


# ── Live health ──

HEALTH_EVENT = {"_type": "health_changed", "status": "ok",
                "health": {"reason": "Offline: http://gpu.example:11434"}, "non_admin_health": {"reason": "Offline"}}


def health_frames(monkeypatch, events: list[dict], query: str, caller: str) -> list[dict]:
    class Reader:
        async def claim(self, *_args, **_kwargs) -> None: ...

        async def events(self, **_kwargs):
            for event in events:
                yield dict(event)

    class Subscriber:
        def __init__(self, _url: str) -> None: ...
        async def connect(self) -> None: ...
        async def close(self) -> None: ...

        def ui_stream(self, *_args, **_kwargs) -> Reader:
            return Reader()

    monkeypatch.setattr(event_stream, "RedisSubscriber", Subscriber)
    monkeypatch.setattr(event_stream, "get_service", lambda: SimpleNamespace(
        _redis_subscriber=SimpleNamespace(_redis_url="redis://unused")))
    text = client(event_stream.router).get(f"/v1/ws?consumer_id=w&{query}", headers=CALLERS[caller]).text
    frames = [json.loads(chunk.split("data: ", 1)[1]) for chunk in text.split("\n\n") if chunk.startswith("event: event")]
    assert not any("non_admin_health" in frame for frame in frames)
    return frames


@everyone
def test_a_live_health_change_carries_the_verdict_its_viewer_may_read(monkeypatch, caller):
    [frame] = health_frames(monkeypatch, [HEALTH_EVENT], "user_id=bob", caller)
    assert frame["health"] == HEALTH_EVENT["non_admin_health" if caller == "member" else "health"]


def test_live_health_without_a_non_admin_copy_or_a_named_user_stays_limited(monkeypatch):
    old = {key: value for key, value in HEALTH_EVENT.items() if key != "non_admin_health"}
    [frame] = health_frames(monkeypatch, [old], "user_id=bob", "member")
    assert frame["status"] == "ok" and "health" not in frame
    [frame] = health_frames(monkeypatch, [HEALTH_EVENT], "config_only=true", "bot")
    assert frame["health"] == HEALTH_EVENT["non_admin_health"]
