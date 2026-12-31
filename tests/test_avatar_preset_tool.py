"""avatar_preset contracts (TASK-3460). No live BawtHub."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.bot_access import BotAccessError
from llm_bawt.mcp_server import avatar_preset_tools, bot_access_identity
from llm_bawt.service.routes import task_events


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def hub(monkeypatch):
    state = SimpleNamespace(caller=SimpleNamespace(bot_id="sample", user_id="fixture-user"),
                            requests=[], status=200, body={"presets": [], "active": None})

    def trusted_caller():
        if isinstance(state.caller, Exception):
            raise state.caller
        return state.caller

    def handler(request: httpx.Request) -> httpx.Response:
        state.requests.append(request)
        return httpx.Response(state.status, json=state.body)

    monkeypatch.setattr(bot_access_identity, "trusted_caller", trusted_caller)
    monkeypatch.setattr(avatar_preset_tools, "_http", lambda: httpx.AsyncClient(
        base_url="http://hub.example.test", transport=httpx.MockTransport(handler)))
    return state


@pytest.mark.anyio
async def test_omitting_preset_lists_the_callers_presets(hub):
    assert await avatar_preset_tools.avatar_preset(bot_id="Sample") == hub.body
    [request] = hub.requests
    assert request.method == "GET" and request.url.path == "/internal/avatar-preset"
    assert dict(request.url.params) == {"user": "fixture-user", "bot": "sample"}


@pytest.mark.anyio
@pytest.mark.parametrize("asked, sent", [
    ({"preset": "  Sweater "}, {"preset": "Sweater"}),
    ({"avatar": " moss fox "}, {"avatar": "moss fox"}),
    ({"avatar": "MossFox", "preset": "Dress"}, {"avatar": "MossFox", "preset": "Dress"}),
    ({"avatar": "MossFox", "set_default": True}, {"avatar": "MossFox", "setDefault": True}),
])
async def test_names_change_the_avatar_or_preset(hub, asked, sent):
    result = await avatar_preset_tools.avatar_preset(bot_id="sample", **asked)
    [request] = hub.requests
    assert request.method == "POST" and dict(request.url.params) == {"user": "fixture-user", "bot": "sample"}
    assert json.loads(request.content) == sent
    # Saved is all it knows; whether the avatar is on screen comes from ui_navigate.
    assert "ui_navigate path=/avatar" in result["message"]


@pytest.mark.anyio
async def test_a_change_that_isnt_the_default_is_reported_as_just_for_now(hub):
    hub.body = {"avatar": "MossFox", "just_for_now": True, "presets": []}
    message = (await avatar_preset_tools.avatar_preset(bot_id="sample", avatar="MossFox"))["message"]
    assert "just for now" in message and not message.startswith("Saved")


@pytest.mark.anyio
async def test_hub_errors_pass_through(hub):
    hub.status, hub.body = 404, {"error": "No preset named Cape. Presets: Sweater, Dress"}
    assert await avatar_preset_tools.avatar_preset(bot_id="sample", preset="Cape") == hub.body


@pytest.mark.anyio
@pytest.mark.parametrize("caller, refusal", [
    (None, "refused:caller_unverified"),
    (BotAccessError("caller_unavailable"), "refused:caller_unverified"),
    (SimpleNamespace(bot_id="sample", user_id=None), "refused:caller_unverified"),
    (SimpleNamespace(bot_id="other", user_id="fixture-user"), "refused:caller_mismatch"),
])
async def test_unverified_callers_are_refused(hub, caller, refusal):
    hub.caller = caller
    assert await avatar_preset_tools.avatar_preset(bot_id="sample", preset="Sweater") == {"error": refusal}
    assert hub.requests == []


EVENT = {
    "_type": "avatar_preset_changed", "user_id": "user-a", "at": 1765650000000,
    "modelPath": "/models/sample.vrm", "by": "sample",
    "preset": {"id": "p1", "name": "Sweater", "meshVisibility": {"Coat": False},
               "morphOverrides": {"Body::Smile": 0.5, "Body::Wide": 1}, "materialOverrides": None},
}


def _client(subscriber):
    app = FastAPI()
    app.include_router(task_events.router)
    return TestClient(app)


def test_event_goes_only_to_the_owning_users_stream(monkeypatch):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="7-0"))
    monkeypatch.setattr(task_events, "get_service", lambda: SimpleNamespace(_redis_subscriber=subscriber))
    response = _client(subscriber).post("/v1/events/avatar-preset-changed", json=EVENT)
    assert (response.status_code, response.json()) == (202, {"stream_id": "7-0"})
    user, event = subscriber.publish_user_rows_event.await_args.args
    assert user == "user-a" and event["preset"]["name"] == "Sweater" and event["modelPath"] == "/models/sample.vrm"


@pytest.mark.parametrize("body", [
    {**EVENT, "user_id": ""},
    {**EVENT, "preset": {**EVENT["preset"], "meshVisibility": {"Coat": "no"}}},
    {**EVENT, "_type": "look_at_changed"},
    {k: v for k, v in EVENT.items() if k != "preset"},
])
def test_malformed_events_are_refused(monkeypatch, body):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="7-0"))
    monkeypatch.setattr(task_events, "get_service", lambda: SimpleNamespace(_redis_subscriber=subscriber))
    assert _client(subscriber).post("/v1/events/avatar-preset-changed", json=body).status_code == 422
    subscriber.publish_user_rows_event.assert_not_awaited()
