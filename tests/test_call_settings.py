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
from llm_bawt.delivery.user_request import UserRequest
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


def test_asking_to_switch_narrator_is_an_explicit_selection_not_the_read(tool, monkeypatch):
    async def ask(event):
        tool.sent.append(event)
        if event["value"] == "narrator":
            return {"setting": "voice_mode", "value": "Narrator", "was": "OpenAI Narrator", "changed": True}
        return {"setting": "voice_mode", "value": "OpenAI Narrator", "changed": False}

    monkeypatch.setattr(call_tools, "_ask_window", ask)
    read = tool.call(setting="voice_mode")
    assert not read["changed"] and "Only read; nothing changed" in read["note"]
    selected = tool.call(setting="voice_mode", value="narrator")
    assert selected["changed"] and selected["value"] == "Narrator"
    assert [event["value"] for event in tool.sent] == [None, "narrator"]


def test_nothing_is_sent_without_a_call_a_setting_or_a_signed_caller(tool):
    assert "which setting" in tool.call(value="up")["error"]
    assert "at most" in tool.call(setting="x" * 300)["error"]
    tool.live = False
    refused = tool.call(setting="voice", value="British man")
    assert "No live call" in refused["error"] and "find_voice" in refused["next"]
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
    assert post({"answer": {"picture": "y" * settings.MAX_PICTURE_CHARS}}) == 200
    assert post({"answer": {"picture": "y" * (settings.MAX_PICTURE_CHARS + 1)}}) == 413
    assert post({"claimed": True}, "0" * 32) == post({"claimed": True}, "nope") == 404


# --- call_action (TASK-4660) ---

SPOKEN = UserRequest("d1", "m1", typed=False), "m1"
TYPED = UserRequest("d1", "m1", typed=True), "m1"
PRIVATE = None, "m1"
NOBODY = None, None


@pytest.fixture
def act(tool, monkeypatch):
    tool.asked, tool.box, tool.box_asked = SPOKEN, False, []

    async def voice_server(method, path, *, seconds, body=None):
        assert (method, path) == ("POST", "calls/hang-up")
        tool.box_asked.append(body)
        if isinstance(tool.box, Exception):
            raise tool.box
        return {"asked": tool.box}

    monkeypatch.setattr(call_tools, "_voice_server", voice_server)
    monkeypatch.setattr(call_tools, "current_turn_trigger_message_id", lambda bot, user: "m1")
    monkeypatch.setattr(call_tools, "turn_messages", lambda engine, bot, trigger: [trigger, "m2"])
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda config: None)
    monkeypatch.setattr(call_tools, "_asked", lambda bot, user: tool.asked if (bot, user) == ("ada", USER) else (None, None))
    tool.act = lambda *args, **kw: asyncio.run(call_tools.call_action(*args, **kw))
    return tool


@pytest.mark.parametrize("asked,wrote", [(SPOKEN, True), (TYPED, True), (PRIVATE, False), (NOBODY, False)])
def test_an_action_goes_to_the_calls_window_with_who_asked(act, asked, wrote):
    act.asked = asked
    assert act.act("hang_up") == ANSWER
    event, = act.sent
    assert {k: event[k] for k in ("_type", "bot_id", "user_id", "action", "text", "user_wrote", "message_id")} == {
        "_type": "call_action", "bot_id": "ada", "user_id": USER, "action": "hang_up", "text": None, "user_wrote": wrote,
        "message_id": None}


@pytest.mark.parametrize("asked,wrote", [(SPOKEN, True), (NOBODY, False)])
def test_a_speaker_box_ends_its_own_call_and_no_window_is_asked(act, asked, wrote):
    act.box, act.asked = True, asked
    answer = act.act("hang_up")
    assert "goodbye" in answer["done"]
    assert act.box_asked == [{"user": USER, "bot": "ada", "message_ids": ["m1", "m2"], "user_wrote": wrote}]
    assert act.sent == []
    assert act.act("stop_playback") == ANSWER and len(act.box_asked) == 1


def test_an_unreachable_box_is_never_reported_as_hung_up(act):
    act.box = RuntimeError("down")
    assert "Don't say it was done" in act.act("hang_up")["error"]
    assert act.sent == []


def test_no_action_without_a_call_its_words_or_a_signed_caller(act):
    assert "needs text" in act.act("write_message", " ")["error"]
    assert "at most" in act.act("write_message", "x" * 5000)["error"]
    act.live = False
    assert "No live call" in act.act("hang_up")["error"]
    act.caller = BotAccessError("caller_unverified")
    assert act.act("hang_up") == {"error": "caller_unverified"}
    assert act.sent == []


@pytest.mark.parametrize("live,asked,message_id", [
    (False, SPOKEN, "m1"), (False, TYPED, "m1"), (False, PRIVATE, "m1"),
    (True, TYPED, "m1"), (True, SPOKEN, None), (True, PRIVATE, None), (True, NOBODY, None),
])
def test_an_action_asked_for_in_chat_goes_to_the_window_they_wrote_from(act, live, asked, message_id):
    act.live, act.asked = live, asked
    assert act.act("pin_chat") == ANSWER
    assert act.sent[0]["message_id"] == message_id


def test_in_chat_nothing_happens_unless_the_user_asked(act):
    act.live, act.asked = False, NOBODY
    assert "did not ask" in act.act("pin_chat")["error"]
    assert act.sent == []


def test_a_closed_chat_window_says_so_and_offers_the_link(monkeypatch):
    monkeypatch.setattr(settings, "new_event", lambda bot_id, user_id, **_: settings.action_event(
        bot_id=bot_id, user_id=user_id, action="pin_chat", text=None, user_wrote=True, message_id="m1"))
    assert _ask(monkeypatch)[0] == settings.NO_CHAT_WINDOW


def test_a_claimed_action_without_an_answer_is_not_called_a_setting(monkeypatch):
    monkeypatch.setattr(settings, "new_event", lambda bot_id, user_id, **_: settings.action_event(
        bot_id=bot_id, user_id=user_id, action="pin_chat", text=None, user_wrote=True, message_id="m1"))
    assert _ask(monkeypatch, nav.CLAIMED)[0] == settings.UNCONFIRMED_ACTION
