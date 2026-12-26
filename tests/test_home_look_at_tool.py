"""home_look_at contracts (TASK-3335). No live BawtHub."""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from llm_bawt.bot_access import BotAccessError
from llm_bawt.mcp_server import bot_access_identity, look_at_tools
from llm_bawt.mcp_server.look_at_tools import LookAtItemInput


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def hub(monkeypatch):
    state = SimpleNamespace(caller=SimpleNamespace(bot_id="coord", user_id="fixture-user"),
                            coordinator=True, requests=[], status=200, body={"items": [], "dismissed": []})

    def trusted_caller():
        if isinstance(state.caller, Exception):
            raise state.caller
        return state.caller

    def handler(request: httpx.Request) -> httpx.Response:
        state.requests.append(request)
        return httpx.Response(state.status, json=state.body)

    monkeypatch.setattr(bot_access_identity, "trusted_caller", trusted_caller)
    monkeypatch.setattr(look_at_tools, "_holds_coordinate", lambda bot: state.coordinator)
    monkeypatch.setattr(look_at_tools, "_http", lambda: httpx.AsyncClient(
        base_url="http://hub.example.test", transport=httpx.MockTransport(handler)))
    return state


@pytest.mark.anyio
async def test_omitting_items_reads_the_callers_list(hub):
    assert await look_at_tools.home_look_at(bot_id="coord") == hub.body
    [request] = hub.requests
    assert request.method == "GET" and request.url.path == "/internal/look-at"
    assert dict(request.url.params) == {"user": "fixture-user"}


@pytest.mark.anyio
async def test_items_replace_the_list_as_the_caller(hub):
    items = [LookAtItemInput(text="New list", ask="Does it read well?", link="/tasks/tasks/TASK-1"),
             LookAtItemInput(text="Plain")]
    await look_at_tools.home_look_at(bot_id="Coord", items=items)
    [request] = hub.requests
    assert request.method == "PUT" and dict(request.url.params) == {"user": "fixture-user"}
    assert json.loads(request.content) == {"by": "coord", "items": [
        {"text": "New list", "ask": "Does it read well?", "link": "/tasks/tasks/TASK-1"},
        {"text": "Plain", "ask": None, "link": None}]}


@pytest.mark.anyio
async def test_an_empty_list_clears(hub):
    await look_at_tools.home_look_at(bot_id="coord", items=[])
    assert json.loads(hub.requests[0].content)["items"] == []


@pytest.mark.anyio
@pytest.mark.parametrize("caller, refusal", [
    (None, "refused:caller_unverified"),
    (BotAccessError("caller_unavailable"), "refused:caller_unverified"),
    (SimpleNamespace(bot_id="coord", user_id=None), "refused:caller_unverified"),
    (SimpleNamespace(bot_id="other", user_id="fixture-user"), "refused:caller_mismatch"),
])
async def test_unverified_callers_are_refused(hub, caller, refusal):
    hub.caller = caller
    assert await look_at_tools.home_look_at(bot_id="coord", items=[]) == {"error": refusal}
    assert hub.requests == []


@pytest.mark.anyio
async def test_only_coordinators_may_use_it(hub):
    hub.coordinator = False
    assert await look_at_tools.home_look_at(bot_id="coord") == {"error": "refused:not_coordinator"}
    assert hub.requests == []


@pytest.mark.anyio
async def test_bawthub_refusal_is_reported(hub):
    hub.status, hub.body = 400, {"error": "at most 4 items"}
    assert await look_at_tools.home_look_at(bot_id="coord", items=[]) == {"error": "at most 4 items"}
