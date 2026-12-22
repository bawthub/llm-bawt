"""TASK-3812: work with no user belongs to the install's owner, without DEFAULT_USER."""

from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from cryptography.fernet import Fernet
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine, select

from llm_bawt import default_user
from llm_bawt.inter_bot_delivery_ledger import delivery_audience
from llm_bawt.inter_bot_delivery_record import DeliveryRecord
from llm_bawt.inter_bot_delivery_user import resolve_delivery_user
from llm_bawt.mcp_server import server as _server  # noqa: F401  (registers the tools; import first)
from llm_bawt.mcp_server import inter_bot_tools, self_model_tools
from llm_bawt.mcp_server.task_association import (
    reset_current_task_turn_capability,
    set_current_task_turn_capability,
)
from llm_bawt.service import bridge_down_alert, scheduler
from llm_bawt.service.inter_bot_delivery_events import delivery_event
from llm_bawt.service.routes import agent_context, sessions
from llm_bawt.service.scheduler import JobScheduler, JobType, ScheduledJob
from llm_bawt.task_turn_context import mint_task_turn_context

UNSET = SimpleNamespace(DEFAULT_USER=None)


@pytest.fixture
def owner(monkeypatch):
    """The stored owner; DEFAULT_USER is unset. Set ``.id`` to change it."""
    state = SimpleNamespace(id="casey", reads=0)

    def read():
        state.reads += 1
        if isinstance(state.id, Exception):
            raise state.id
        return state.id

    monkeypatch.delenv("LLM_BAWT_DEFAULT_USER", raising=False)
    monkeypatch.setattr(default_user, "_process_config", lambda: UNSET)
    monkeypatch.setattr(default_user, "_read_owner", read)
    monkeypatch.setattr(default_user, "_owner", ("", 0.0))
    return state


@pytest.fixture
def sam_turn(monkeypatch):
    monkeypatch.setenv("LLM_BAWT_SECRET_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr("llm_bawt.service.providers.crypto._fernet", None)
    token = set_current_task_turn_capability(mint_task_turn_context(
        session_id=str(uuid.uuid4()), turn_id=f"turn-{uuid.uuid4().hex}", trigger_message_id=str(uuid.uuid4()),
        bot_id="helper", user_id="sam"))
    yield
    reset_current_task_turn_capability(token)


# ---- lookup ----

def test_a_configured_user_wins_and_the_owner_fills_in(owner):
    assert default_user.default_user_id(SimpleNamespace(DEFAULT_USER=" sam ")) == "sam"
    assert owner.reads == 0
    assert default_user.default_user_id(UNSET) == default_user.default_user_id() == "casey"
    assert owner.reads == 1  # cached


def test_an_owner_created_after_startup_is_picked_up(owner, monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(default_user.time, "monotonic", lambda: clock.now)
    owner.id = ""
    assert default_user.install_owner_id() == ""
    owner.id = "casey"
    clock.now += default_user._UNKNOWN_TTL_S
    assert default_user.install_owner_id() == "casey"
    owner.id = RuntimeError("database restarting")
    clock.now += default_user._KNOWN_TTL_S
    assert default_user.install_owner_id() == "casey"  # last known


def test_the_owner_is_read_from_the_global_setting(monkeypatch):
    store = MagicMock()
    store.return_value.get_value.return_value = " casey "
    monkeypatch.setattr("llm_bawt.runtime_settings.RuntimeSettingsStore", store)
    assert default_user._read_owner() == "casey"
    store.return_value.get_value.assert_called_once_with("global", "*", "install_owner_user_id")


# ---- relays ----

def test_a_delivery_keeps_its_turn_user_before_the_owner(owner):
    assert resolve_delivery_user(UNSET, None, "sam") == "sam"
    assert resolve_delivery_user(UNSET) == "casey"
    owner.id = ""
    default_user._owner = ("", 0.0)
    with pytest.raises(ValueError, match="owner account"):
        resolve_delivery_user(UNSET)


def _relay(user):
    return DeliveryRecord.from_mapping({
        "id": "d1", "sender_bot_id": "alpha", "target_bot_id": "beta", "author_entity_type": "bot",
        "author_entity_id": "alpha", "message": "m", "status": "QUEUED", "metadata_json": "{}",
        "user_message_id": "u1", "turn_id": "t1", "attempt_count": 0, "max_attempts": 5,
        "created_at": None, "updated_at": None, "available_at": None,
        "payload_json": json.dumps({"user": user} if user else {}),
    })


@pytest.mark.parametrize(("configured", "expected"), [(None, "casey"), ("", "casey"), ("sam", "sam")])
def test_live_relay_and_saved_receipt_reach_the_same_person(configured, expected):
    record = _relay("casey")
    live = delivery_event(record, default_user=configured)
    saved = delivery_audience(record, default_user=configured)
    assert (live["user_id"], live["bot_id"]) == (saved.user_id, saved.bot_id) == (expected, "alpha")


# ---- profile maintenance ----

@pytest.fixture
def engine():
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    ScheduledJob.__table__.create(engine)
    return engine


def _boot(engine, monkeypatch):
    """init_default_jobs up to and including the profile job."""
    class Settings:
        def __init__(self, **_kwargs):
            pass

        def resolve(self, key, fallback=None):
            return fallback

    class Stop(Exception):
        pass

    def stop(*_args):
        raise Stop

    monkeypatch.setattr(scheduler, "RuntimeSettingsResolver", Settings)
    monkeypatch.setattr(scheduler, "_ensure_wildcard_job", stop)
    config = SimpleNamespace(DEFAULT_USER=None, SCHEDULER_ENABLED=True, PROFILE_MAINTENANCE_INTERVAL_MINUTES=60)
    try:
        scheduler.init_default_jobs(engine, config)
    except Stop:
        pass
    with Session(engine) as session:
        return session.exec(select(ScheduledJob).where(
            ScheduledJob.job_type == JobType.PROFILE_MAINTENANCE)).one()


def test_a_new_install_seeds_the_owner(owner, engine, monkeypatch):
    assert json.loads(_boot(engine, monkeypatch).config_json) == {"entity_id": "casey", "entity_type": "user"}


def test_a_row_seeded_before_the_owner_existed_is_corrected(owner, engine, monkeypatch):
    owner.id = ""
    assert json.loads(_boot(engine, monkeypatch).config_json)["entity_id"] == "user"
    owner.id = "casey"
    default_user._owner = ("", 0.0)
    assert json.loads(_boot(engine, monkeypatch).config_json) == {"entity_id": "casey", "entity_type": "user"}


@pytest.mark.parametrize("stored", [
    {"entity_id": "sam", "entity_type": "user"},
    {"entity_id": "user", "entity_type": "bot"},
])
def test_a_chosen_entity_is_left_alone(owner, engine, monkeypatch, stored):
    with Session(engine) as session:
        session.add(ScheduledJob(job_type=JobType.PROFILE_MAINTENANCE, bot_id="*", config_json=json.dumps(stored)))
        session.commit()
    assert json.loads(_boot(engine, monkeypatch).config_json) == stored


def test_the_job_covers_the_owner_even_before_a_restart(owner, engine):
    job = ScheduledJob(job_type=JobType.PROFILE_MAINTENANCE, bot_id="*",
                       config_json=json.dumps({"entity_id": "user", "entity_type": "user"}))
    jobs = JobScheduler(engine=engine, task_processor=MagicMock())
    jobs._profile_needs_rebuild = MagicMock(return_value=(True, None))
    assert jobs._has_new_activity_for_job(job) == (True, None)
    jobs._profile_needs_rebuild.assert_called_once_with("casey", "user")
    assert jobs._create_task_for_job(job).payload["entity_id"] == "casey"

    owner.id = ""
    default_user._owner = ("", 0.0)
    assert jobs._has_new_activity_for_job(job) == (False, "This install has no owner account yet")


# ---- bot tools ----

@pytest.fixture
def requests(monkeypatch):
    """Every HTTP call the tools make to the app, as (path, user)."""
    seen = []
    real = httpx.AsyncClient

    def handle(request):
        body = json.loads(request.content) if request.content else {}
        seen.append((request.url.path, body.get("user") or request.url.params.get("user")))
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **_kw: real(transport=httpx.MockTransport(handle)))
    return seen


def test_context_tools_and_self_model_act_for_the_turn_user(owner, sam_turn, requests):
    asyncio.run(inter_bot_tools.agent_context_health(bot_id="helper"))
    asyncio.run(inter_bot_tools.agent_context_reset(bot_id="helper", session_policy="clean"))
    asyncio.run(inter_bot_tools.agent_context_reset(
        bot_id="helper", user_id="riley", session_policy="clean"))
    asyncio.run(self_model_tools._get_active_session("helper"))
    assert requests == [("/v1/agent-context/health", "sam"), ("/v1/agent-context/reset", "sam"),
                        ("/v1/agent-context/reset", "riley"), ("/v1/sessions/active", "sam")]


def test_context_tools_and_self_model_fall_back_to_the_owner(owner, requests):
    asyncio.run(inter_bot_tools.agent_context_health(bot_id="helper"))
    asyncio.run(self_model_tools._get_active_session("helper"))
    assert [user for _path, user in requests] == ["casey", "casey"]


def test_routes_without_a_user_resolve_the_owner(owner, monkeypatch):
    service = SimpleNamespace(config=UNSET)
    monkeypatch.setattr(sessions, "get_service", lambda: service)
    assert sessions._resolve_user(None) == "casey"
    assert sessions._resolve_user("sam") == "sam"

    monkeypatch.setattr(agent_context, "get_service", lambda: service)
    monkeypatch.setattr(agent_context, "bot_model_ref", lambda _config, _bot: None)
    monkeypatch.setattr(agent_context, "BotManager", lambda _config: SimpleNamespace(
        get_bot=lambda _slug: MagicMock(agent_backend="codex")))
    assert "casey" in agent_context._resolve("helper", None)


# ---- bridge-down alert ----

def test_the_bridge_down_alert_names_the_owner(owner, monkeypatch):
    push = AsyncMock(return_value={"result": "sent"})
    monkeypatch.setattr("llm_bawt.house_fallback.push_system_notice", push)

    class Once:
        def __init__(self, _probe, send):
            self.send = send

        async def step(self):
            await self.send("down", "m", "k")
            raise asyncio.CancelledError

    monkeypatch.setattr(bridge_down_alert, "BridgeDownAlert", Once)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(bridge_down_alert.run_bridge_down_alert(UNSET))
    assert push.await_args.kwargs["user_id"] == "casey"
