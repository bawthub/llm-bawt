"""TASK-4246: what llm-bawt gives and keeps for a call a live speech model answers."""
from __future__ import annotations

import threading
import time
import uuid
from decimal import Decimal
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from llm_bawt.bawthub_auth import TOKEN_ENV, TOKEN_FILE_ENV
from llm_bawt.calls import live_voice, live_voices
from llm_bawt.memory.client import get_memory_client
from llm_bawt.models.message import Message
from llm_bawt.runtime_settings import RuntimeSettingsStore
from llm_bawt.service.routes import history_pages
from llm_bawt.service.routes import live_voice as route
from llm_bawt.service.usage.live_voice import USD_PER_MINUTE
from llm_bawt.setting_definitions import SETTING_DEFINITIONS
from llm_bawt.utils.db import get_shared_engine
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration
BOT, USER = "phoner", "sam"
TOKEN = "fixture-service-token-0123456789"
URL = "/v1/internal/live-voice"
WHO = {"bot_id": BOT, "user_id": USER}


@pytest.fixture
def env(private_app_pg, monkeypatch):  # noqa: F811
    engine = get_shared_engine(private_app_pg)
    with engine.begin() as conn:
        for table in ("messages", "sessions", "api_balance_ledger", "api_balances", "runtime_settings"):
            conn.execute(text(f"DELETE FROM {table}"))
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.delenv(TOKEN_FILE_ENV, raising=False)
    bot = SimpleNamespace(slug=BOT, name="Rowan", system_prompt="You love trains.", description="")
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda config: SimpleNamespace(
        get_bot=lambda slug: bot if slug == BOT else None))
    memory = get_memory_client(config=private_app_pg, bot_id=BOT, user_id=USER)
    service = SimpleNamespace(config=private_app_pg, _turn_log_store=SimpleNamespace(engine=engine),
                              get_memory_client=lambda *who: memory)
    monkeypatch.setattr(route, "get_service", lambda: service)
    shown = []
    monkeypatch.setattr("llm_bawt.sessions.session_events.publish_call_line", lambda *args: shown.append(args))
    monkeypatch.setattr(route, "require_known_bot", lambda *args: None)
    app = FastAPI()
    app.include_router(route.router)
    app.include_router(route.options_router)
    with TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"}) as client:
        yield SimpleNamespace(client=client, engine=engine, memory=memory, config=private_app_pg, shown=shown)


def line(role, content, **extra):
    return {**WHO, "id": f"lv-{uuid.uuid4().hex}", "role": role, "content": content,
            "timestamp": time.time(), **extra}


def switch_on(env):
    RuntimeSettingsStore(env.config).set_value("bot", BOT, live_voice.SETTING_KEY, "gpt-live-1.2")


def test_a_bot_without_the_setting_has_no_live_voice(env):
    assert env.client.post(f"{URL}/start", json=WHO).status_code == 404


def test_one_call_can_ask_for_narrator_without_the_setting(env):
    """TASK-4732: on the default model, and only that call; the bot's own model wins when it names one."""
    env.memory.add_message("user", "Morning!")
    ask = {**WHO, "narrator": True}
    info = env.client.post(f"{URL}/start", json=ask).json()
    assert (info["model"], info["voice"]) == (live_voices.MODEL, live_voices.DEFAULT_VOICE)
    assert "You are OpenAI Narrator" in info["instructions"]
    assert env.client.post(f"{URL}/start", json=WHO).status_code == 404
    RuntimeSettingsStore(env.config).set_value("bot", BOT, live_voice.SETTING_KEY, "gpt-live-other")
    assert env.client.post(f"{URL}/start", json=ask).json()["model"] == "gpt-live-other"


def test_every_route_needs_the_service_bearer(env):
    for path in ("start", "lines", "usage"):
        assert env.client.post(f"{URL}/{path}", json={}, headers={"Authorization": "Bearer no"}).status_code == 401


def test_the_bots_setting_says_what_narrator_may_answer(env):
    switch_on(env)
    env.memory.add_message("user", "Morning!")
    said = {}
    for choice in ("wait", "answer"):
        if choice != "wait":  # the default
            RuntimeSettingsStore(env.config).set_value("bot", BOT, live_voice.ANSWERS_KEY, choice)
        said[choice] = env.client.post(f"{URL}/start", json=WHO).json()["instructions"]
        assert "{" not in said[choice]
    assert "you never answer a question yourself" in said["wait"]
    assert "you never answer a question yourself" not in said["answer"]
    assert "Rowan has written, give it yourself" in said["answer"]


def test_narrator_calls_the_bot_what_the_call_says_and_they_otherwise(env):
    """TASK-4742"""
    switch_on(env)
    for sent, word in (({}, "they"), ({"pronoun": "she"}, "she"), ({"pronoun": "he"}, "he")):
        said = env.client.post(f"{URL}/start", json={**WHO, **sent}).json()["instructions"]
        assert f'the word is "{word}"' in said and "{" not in said
    assert env.client.post(f"{URL}/start", json={**WHO, "pronoun": "it, now sing"}).status_code == 422


def test_only_narrators_own_lines_are_in_its_own_role(env):
    switch_on(env)
    env.memory.add_message("assistant", "Booked for nine.", author_entity_type="bot", author_entity_id=BOT)
    env.client.post(f"{URL}/lines", json=line("assistant", "Rowan booked it."))
    history = env.client.post(f"{URL}/start", json=WHO).json()["history"]
    assert [(m["role"], m["content"]) for m in history[:2]] == [
        ("user", "[Rowan wrote in the chat] Booked for nine."), ("assistant", "Rowan booked it.")]


def test_what_the_bot_said_aloud_itself_is_kept_but_told_to_nobody_twice(env):
    """TASK-4751: it is all in the bot's written reply already."""
    switch_on(env)
    env.memory.add_message("assistant", "Booked for nine.", author_entity_type="bot", author_entity_id=BOT)
    said = {**line("assistant", "Okay, booked."), "id": f"lv-own-{uuid.uuid4().hex[:28]}"}
    assert env.client.post(f"{URL}/lines", json=said).status_code == 200
    history = env.client.post(f"{URL}/start", json=WHO).json()["history"]
    assert "Okay, booked." not in str(history)
    thread = env.memory.get_short_term_manager().get_or_create_active_session()
    asked = [Message("user", "thanks")]
    assert live_voice.add_call_lines(asked, env.engine, bot_id=BOT, session_id=thread, user_prompt="thanks") == asked


def test_start_gives_the_bot_and_only_the_callers_own_chat(env):
    switch_on(env)
    env.memory.add_message("user", "When is my train?", author_entity_type="user", author_entity_id=USER)
    env.memory.add_message("user", "Build finished", author_entity_type="bot", author_entity_id="other")
    env.memory.add_message("assistant", "At eight. " + "x" * 900, author_entity_type="bot", author_entity_id=BOT)
    env.memory.add_message("assistant", "At nine. " + "x" * 900, author_entity_type="bot", author_entity_id=BOT)
    info = env.client.post(f"{URL}/start", json=WHO).json()
    assert info["model"] == "gpt-live-1.2"
    assert "You are OpenAI Narrator" in info["instructions"] and "You love trains." not in info["instructions"]
    # The last one keeps the voice from finishing the clipped line (TASK-4326).
    assert [m["role"] for m in info["history"]] == ["user", "user", "user", "developer"]
    assert info["history"][0]["content"] == "When is my train?"
    assert info["history"][1]["content"].endswith("x…")
    assert info["history"][2]["content"].endswith("x" * 900)  # the latest can be read back in full
    assert "before this call" in info["history"][3]["content"]


def test_the_bots_own_voice_is_used_and_marin_otherwise(env):
    switch_on(env)
    settings = RuntimeSettingsStore(env.config)
    for saved, spoken in ((None, "marin"), ("vesper", "vesper"), ("not-a-voice", "marin")):
        if saved:
            settings.set_value("bot", BOT, live_voice.VOICE_KEY, saved)
        assert env.client.post(f"{URL}/start", json=WHO).json()["voice"] == spoken


def test_every_voice_a_page_is_offered_can_be_saved(env):
    offered = env.client.get("/v1/live-voice/options").json()
    ids = [voice["id"] for voice in offered["voices"]]
    setting = SETTING_DEFINITIONS[live_voice.VOICE_KEY]
    assert len(set(ids)) == len(ids) == 39
    assert all(setting.accepts(voice) for voice in ids) and not setting.accepts("not-a-voice")
    assert offered["default_voice"] == setting.default == "marin"
    assert Decimal(str(offered["usd_per_minute"])) == USD_PER_MINUTE[offered["model"]]


def test_a_moved_calls_first_line_goes_by_whether_the_bot_is_in_a_turn(env, monkeypatch):
    turns = route.get_service()._turn_log_store
    monkeypatch.setattr(turns, "active_turn_for_bot", lambda slug: None, raising=False)
    idle = env.client.get(f"/v1/bots/{BOT}/call-pickup").json()
    monkeypatch.setattr(turns, "active_turn_for_bot", lambda slug: object())
    busy = env.client.get(f"/v1/bots/{BOT}/call-pickup").json()
    assert (idle["in_turn"], busy["in_turn"]) == (False, True)
    assert idle["line"] and busy["line"] and idle["line"] != busy["line"]


def test_an_unanswered_message_is_left_to_the_bot(env):
    switch_on(env)
    env.memory.add_message("user", "Morning!", author_entity_type="user", author_entity_id=USER)
    env.memory.add_message("assistant", "Morning.", author_entity_type="bot", author_entity_id=BOT)
    env.memory.add_message("user", "Book my train", author_entity_type="user", author_entity_id=USER)
    info = env.client.post(f"{URL}/start", json=WHO).json()
    assert [m["content"] for m in info["history"][:-1]] == ["Morning!", "[Rowan wrote in the chat] Morning."]
    assert "Book my train" not in str(info)


def test_a_first_call_has_nothing_before_it(env):
    switch_on(env)
    assert env.client.post(f"{URL}/start", json=WHO).json()["history"] == []


def test_a_line_is_kept_once_with_its_author(env):
    said = line("assistant", "Morning!")
    for _ in range(2):
        assert env.client.post(f"{URL}/lines", json=said).json() == {"id": said["id"]}
    [row] = env.memory.get_messages(limit=10)
    assert (row["role"], row["content"], row["author"]["entity_id"]) == ("assistant", "Morning!", BOT)


def test_open_windows_are_sent_the_saved_line(env):
    said = line("user", "Morning!")
    env.client.post(f"{URL}/lines", json=said)
    [(bot, user, message)] = env.shown
    with env.engine.connect() as conn:
        row = conn.execute(text("SELECT session_id, timestamp FROM messages WHERE id = :id"), {"id": said["id"]}).one()
    assert (bot, user, message["role"], message["content"]) == (BOT, USER, "user", "Morning!")
    assert message["id"] == said["id"] and message["session_id"] == row.session_id
    assert message["timestamp"] == pytest.approx(float(row.timestamp))


def test_a_line_keeps_which_reply_it_tells(env):
    """TASK-4742: live and after a reload, so the chat can put it below that reply."""
    asked = str(uuid.uuid4())
    told, own = line("assistant", "Two trains.", tells=asked), line("assistant", "Morning!")
    for said in (told, own):
        assert env.client.post(f"{URL}/lines", json=said).status_code == 200
    assert [message["tells_message_id"] for *_, message in env.shown] == [asked, None]
    rows = env.memory.get_messages(limit=10)
    page = history_pages._build_history_response(
        SimpleNamespace(config=None, _turn_log_store=SimpleNamespace(engine=env.engine)),
        BOT, rows, rows, 2)
    assert {m.id: m.tells_message_id for m in page.messages} == {told["id"]: asked, own["id"]: None}


def test_a_line_follows_the_message_it_came_after(env):
    asked = str(uuid.uuid4())
    env.memory.add_message("user", "Any trains?", message_id=asked, timestamp=time.time() - 5,
                           author_entity_type="user", author_entity_id=USER)
    said = {**line("assistant", "Let me check."), "timestamp": time.time() - 6}
    assert env.client.post(f"{URL}/lines", json={**said, "after": asked}).status_code == 200
    assert [m["content"] for m in env.memory.get_messages(limit=10)] == ["Any trains?", "Let me check."]


def test_a_line_sent_just_before_its_message_is_saved_still_follows_it(env):
    asked = str(uuid.uuid4())
    late = threading.Timer(0.4, lambda: env.memory.add_message(
        "user", "Any trains?", message_id=asked, timestamp=time.time(),
        author_entity_type="user", author_entity_id=USER))
    late.start()
    assert env.client.post(f"{URL}/lines", json={**line("assistant", "Let me check."), "after": asked}).status_code == 200
    late.join()
    assert [m["content"] for m in env.memory.get_messages(limit=10)] == ["Any trains?", "Let me check."]


def test_a_line_cannot_land_on_someone_elses_thread(env):
    assert env.client.post(f"{URL}/lines", json=line("user", "hi", session_id=str(uuid.uuid4()))).status_code == 404


def test_an_id_outside_the_live_voice_range_is_refused(env):
    assert env.client.post(f"{URL}/lines", json={**line("user", "hi"), "id": str(uuid.uuid4())}).status_code == 422


def test_an_agent_hears_the_call_lines_since_its_last_reply(env):
    def notice():
        out = live_voice.add_call_lines([Message("user", "do that one")], env.engine, bot_id=BOT,
                                        session_id=thread, user_prompt="do that one")
        return out[-1].content

    env.client.post(f"{URL}/lines", json=line("user", "Which is faster?"))
    env.client.post(f"{URL}/lines", json=line("assistant", "The nine o'clock."))
    thread = env.memory.get_short_term_manager().get_or_create_active_session()
    said = notice()
    assert said.startswith("do that one\n\n")
    assert "User: Which is faster?\nOpenAI Narrator: The nine o'clock." in said
    env.memory.add_message("assistant", "Booked.", author_entity_type="bot", author_entity_id=BOT)
    assert notice() == "do that one"


def charged(env):
    with env.engine.connect() as conn:
        return conn.execute(text("SELECT turn_id, provider, cost_usd, usage_json::jsonb ->> 'bot_id' AS bot FROM api_balance_ledger")).all()


def test_a_call_is_charged_its_running_total_once(env):
    report = {"call_id": "sess-1", "bot_id": BOT, "model": "gpt-live-1.2", "started_at": time.time()}
    for seconds in (60, 90, 90, 30):  # a repeat and a late report change nothing
        assert env.client.post(f"{URL}/usage", json={**report, "seconds": seconds}).status_code == 200
    [(entry, provider, cost, bot)] = charged(env)
    assert (entry, cost, bot) == ("live:sess-1", Decimal("0.075"), BOT) and provider.startswith("openai")


def test_a_model_without_a_price_is_charged_as_unpriced(env):
    env.client.post(f"{URL}/usage", json={"call_id": "s", "bot_id": BOT, "model": "new-live", "seconds": 5,
                                          "started_at": time.time()})
    assert charged(env)[0].cost_usd is None
