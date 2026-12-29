"""TASK-4246: what a live voice says in a private session goes when the session ends."""
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt import redis_clients
from llm_bawt.bawthub_auth import TOKEN_ENV, TOKEN_FILE_ENV
from llm_bawt.calls import live_voice
from llm_bawt.service.routes import live_voice as route
from llm_bawt.sessions import persistence as sp
from tests.test_private_streams import EVENTS, MARKER, dump, redis  # noqa: F401  (pytest fixture)

TOKEN = "fixture-service-token-0123456789"
WHO = {"bot_id": "bot", "user_id": "user", "session_id": "priv-1"}


@pytest.fixture
def call(redis, monkeypatch):  # noqa: F811
    from llm_bawt.sessions import private_streams
    from llm_bawt.service.routes import sessions

    async def owned(*_):
        return None

    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.delenv(TOKEN_FILE_ENV, raising=False)
    monkeypatch.setattr(redis_clients, "app_redis", private_streams.app_redis)
    monkeypatch.setattr(sessions, "_owned_session_or_404", owned)
    monkeypatch.setattr(route, "require_known_bot", lambda *_: None)
    monkeypatch.setattr(route, "get_service", lambda: SimpleNamespace(
        config=None, get_memory_client=lambda *_: object()))
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda _: SimpleNamespace(
        get_bot=lambda _: SimpleNamespace(name="Rowan", system_prompt="", description="")))
    monkeypatch.setattr("llm_bawt.runtime_settings.RuntimeSettingsResolver", lambda *_, **__: SimpleNamespace(
        resolve=lambda key: "wait" if key == live_voice.ANSWERS_KEY else "gpt-live-1.2"))
    monkeypatch.setattr(live_voice, "prompt_text", lambda *_: "")
    app = FastAPI()
    app.include_router(route.router)
    with TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"}) as client:
        yield client


def say(call, number, text=MARKER):
    line = {**WHO, "id": f"lv-{number:032x}", "role": "user", "content": text, "timestamp": 1.0}
    assert call.post("/v1/internal/live-voice/lines", json=line).status_code == 200


def test_a_private_line_shows_in_its_session_until_that_ends(call, redis):  # noqa: F811
    assert call.post("/v1/internal/live-voice/start", json=WHO).status_code == 200
    say(call, 1)
    [(_, entry)] = redis.xrange(EVENTS)
    event = json.loads(entry["payload"])
    assert (event["private"], event["session_id"], event["message"]["content"]) == (True, "priv-1", MARKER)
    assert [m.content for m in sp.PRIVATE_HISTORY.messages("priv-1")] == [MARKER]
    sp.end_private_session("priv-1", "bot")
    assert MARKER not in dump(redis)
    say(call, 2)  # said as it ended
    assert MARKER not in dump(redis)
    assert not sp.PRIVATE_HISTORY.messages("priv-1")


def test_a_line_saved_as_the_session_ends_is_removed(call, redis, monkeypatch):  # noqa: F811
    call.post("/v1/internal/live-voice/start", json=WHO)
    publish = redis_clients.publish_ui_event

    def end_first(*args):
        sp.end_private_session("priv-1", "bot")
        return publish(*args)

    monkeypatch.setattr("llm_bawt.sessions.session_events.publish_ui_event", end_first)
    say(call, 1)
    assert MARKER not in dump(redis)


def test_narrators_line_is_not_the_bots_in_a_private_session_either(call, redis):  # noqa: F811
    call.post("/v1/internal/live-voice/start", json=WHO)
    line = {**WHO, "id": f"lv-own-{1:028x}", "role": "assistant", "content": MARKER, "timestamp": 1.0}
    assert call.post("/v1/internal/live-voice/lines", json=line).status_code == 200
    [kept] = sp.PRIVATE_HISTORY.messages("priv-1")
    assert (kept.author_entity_type, kept.author_entity_id) == ("system", "narrator")
