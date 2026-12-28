"""TASK-4515: ``call_settings`` asks the window running the call and returns what it read back."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import fakeredis.aioredis
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt import ui_navigation as nav
from llm_bawt.bot_access import BotAccessError
from llm_bawt.calls import settings
from llm_bawt.mcp_server import call_tools
from llm_bawt.service.routes import ui_navigation as route

USER = "sample-user"
ANSWER = {"setting": "volume", "value": "120%", "was": "100%", "changed": True}


def _ask(monkeypatch, *items):
    """The tool's side, with a window that sends ``items``; also what the window was sent."""
    monkeypatch.setattr(settings, "CLAIM_SECONDS", 0.2)
    monkeypatch.setattr(settings, "ANSWER_SECONDS", 0.2)

    async def run():
        client = fakeredis.aioredis.FakeRedis(decode_responses=True)
        event = settings.new_event(bot_id="ada", user_id=USER, setting="volume", value="up")
        asking = asyncio.create_task(settings.ask(client, event))
        while not (rows := await client.xrange(f"events:ada:{USER}")):
            await asyncio.sleep(0.01)

        async def send(text):
            return await nav.record_ack(client, request_id=event["request_id"], bot_id="ada", user_id=USER, outcome=text)

        for item in items:
            assert await send(item)
        answer = await asking
        assert not await send(nav.CLAIMED), "a window that wakes later must not change anything"
        assert not await client.exists(nav.request_key(event["request_id"]), nav.ack_key(event["request_id"]))
        return answer, json.loads(rows[-1][1]["payload"])

    return asyncio.run(run())


def test_the_window_gets_the_words_as_said_and_its_answer_comes_back(monkeypatch):
    answer, event = _ask(monkeypatch, nav.CLAIMED, json.dumps(ANSWER))
    assert answer == ANSWER
    assert (event["_type"], event["bot_id"], event["setting"], event["value"]) == ("call_setting", "ada", "volume", "up")


def test_silence_changed_nothing_but_an_unanswered_claim_might_have(monkeypatch):
    assert _ask(monkeypatch)[0] == settings.NO_WINDOW
    assert _ask(monkeypatch, nav.CLAIMED)[0] == settings.UNCONFIRMED


@pytest.fixture
def tool(monkeypatch):
    state = SimpleNamespace(live=True, sent=[], caller=SimpleNamespace(bot_id="ada", user_id=USER))

    def signed():
        if isinstance(state.caller, Exception):
            raise state.caller
        return state.caller

    async def on_call(user_id, bot_id):
        return state.live and (user_id, bot_id) == (USER, "ada")

    async def ask(event):
        state.sent.append(event)
        return ANSWER

    monkeypatch.setattr(call_tools, "signed_caller", signed)
    monkeypatch.setattr(call_tools, "on_call", on_call)
    monkeypatch.setattr(call_tools, "_ask_window", ask)
    state.call = lambda **args: asyncio.run(call_tools.call_settings(**args))
    return state


@pytest.mark.parametrize("args,sent", [
    ({}, (None, None)), ({"setting": " volume "}, ("volume", None)), ({"setting": "volume", "value": 70}, ("volume", "70")),
    ({"setting": "speech_speed", "value": 1.15}, ("speech_speed", "1.15")), ({"setting": "speech_speed", "value": 1.0}, ("speech_speed", "1")),
    ({"setting": "review_seconds", "value": 0}, ("review_seconds", "0")),
])
def test_only_the_signed_callers_own_call_is_asked(tool, args, sent):
    assert tool.call(**args) == ANSWER
    event, = tool.sent
    assert (event["bot_id"], event["user_id"]) == ("ada", USER) and (event["setting"], event["value"]) == sent


def test_nothing_is_sent_without_a_call_a_setting_or_a_signed_caller(tool):
    assert "which setting" in tool.call(value="up")["error"]
    assert "at most" in tool.call(setting="x" * 300)["error"]
    tool.live = False
    assert "No live call" in tool.call(setting="volume", value="up")["error"]
    tool.caller = BotAccessError("caller_unverified")
    assert tool.call() == {"error": "caller_unverified"}
    assert tool.sent == []


def test_the_route_takes_a_claim_or_an_answer_never_both_or_too_much(monkeypatch):
    got = []

    async def record(client, **ack):
        got.append(ack)
        return ack["request_id"] != "0" * 32

    async def close():
        pass

    monkeypatch.setattr(route, "_resolve_user", lambda user: USER)
    monkeypatch.setattr(route, "get_service", lambda: SimpleNamespace(config=SimpleNamespace(REDIS_URL="redis://sample")))
    monkeypatch.setattr(route, "connect_async", lambda url: SimpleNamespace(aclose=close))
    monkeypatch.setattr(route.nav, "record_ack", record)
    app = FastAPI()
    app.include_router(route.router)
    http = TestClient(app)

    def post(body, request_id="a" * 32):
        return http.post(f"/v1/ui/call-setting/{request_id}/answer", json={"bot_id": "Ada", **body}).status_code

    assert post({"claimed": True}) == post({"answer": ANSWER}) == 200
    assert [ack["outcome"] for ack in got] == [nav.CLAIMED, json.dumps(ANSWER)]
    assert got[0]["bot_id"] == "ada" and got[0]["user_id"] == USER
    assert post({}) == post({"claimed": True, "answer": ANSWER}) == 422
    assert post({"answer": {"x": "y" * settings.MAX_ANSWER_CHARS}}) == 413
    assert post({"claimed": True}, "0" * 32) == post({"claimed": True}, "nope") == 404


# --- call_action (TASK-4660) ---

@pytest.fixture
def act(tool, monkeypatch):
    tool.wrote = True
    monkeypatch.setattr(call_tools, "_user_wrote", lambda bot, user: tool.wrote and (bot, user) == ("ada", USER))
    tool.act = lambda *args, **kw: asyncio.run(call_tools.call_action(*args, **kw))
    return tool


@pytest.mark.parametrize("wrote", [True, False])
def test_an_action_goes_to_the_calls_window_with_who_asked(act, wrote):
    act.wrote = wrote
    assert act.act("hang_up") == ANSWER
    event, = act.sent
    assert {k: event[k] for k in ("_type", "bot_id", "user_id", "action", "text", "user_wrote")} == {
        "_type": "call_action", "bot_id": "ada", "user_id": USER, "action": "hang_up", "text": None, "user_wrote": wrote}


def test_no_action_without_a_call_its_words_or_a_signed_caller(act):
    assert "needs text" in act.act("write_message", " ")["error"]
    assert "at most" in act.act("write_message", "x" * 5000)["error"]
    act.live = False
    assert "No live call" in act.act("hang_up")["error"]
    act.caller = BotAccessError("caller_unverified")
    assert act.act("hang_up") == {"error": "caller_unverified"}
    assert act.sent == []
