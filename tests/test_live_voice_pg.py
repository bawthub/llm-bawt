"""TASK-4246: what llm-bawt gives and keeps for a call a live speech model answers."""
from __future__ import annotations

import asyncio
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
from llm_bawt.delivery import live_call_hold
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
    for path in ("start", "lines", "usage", "hold"):
        assert env.client.post(f"{URL}/{path}", json={}, headers={"Authorization": "Bearer no"}).status_code == 401


def test_a_call_holds_its_bot_and_wakes_the_queue_when_it_lets_go(env, monkeypatch):
    """TASK-4807"""
    woken = []
    monkeypatch.setattr(route, "get_service", lambda: SimpleNamespace(dispatcher=SimpleNamespace(wake=woken.append)))
    ask = {"bot_id": f" {BOT.upper()} ", "call_id": "call-1"}
    assert env.client.post(f"{URL}/hold", json={**ask, "seconds": 60}).json() == {"held": True}
    assert live_call_hold.held(BOT) and woken == []
    assert env.client.post(f"{URL}/hold", json={**ask, "seconds": 0}).json() == {"held": False}
    assert not live_call_hold.held(BOT) and woken == [BOT]
    assert env.client.post(f"{URL}/hold", json={**ask, "seconds": 9999}).status_code == 422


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
    assert (row["role"], row["content"]) == ("assistant", "Morning!")
    assert (row["author"]["entity_type"], row["author"]["entity_id"]) == ("system", "openai-narrator")
    assert {message["author"]["display_name"] for *_, message in env.shown} == {"OpenAI Narrator"}


def test_the_short_version_is_narrators_and_never_the_bots(env):
    """TASK-4751: the bot's voice says it, but the app wrote it."""
    said = {**line("assistant", "Both are fixed."), "id": f"lv-own-{uuid.uuid4().hex[:28]}"}
    assert env.client.post(f"{URL}/lines", json=said).status_code == 200
    [row] = env.memory.get_messages(limit=10)
    assert (row["author"]["entity_type"], row["author"]["entity_id"]) == ("system", "narrator")
    [(_, _, message)] = env.shown
    assert message["author"]["entity_id"] == "narrator" and message["author"]["display_name"] == "Narrator"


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


PALETTE = "pg_" + "A" * 26


@pytest.fixture
def seen(env, monkeypatch):
    """The model's answer and the window's, both set by the test; and what each was asked."""
    from llm_bawt import ui_navigation as nav
    from llm_bawt.calls import screen

    state = SimpleNamespace(answer="open 1", answers={}, together=None, outcome=nav.NAVIGATED, asked=[], moved=[])

    async def pages():
        return [{"path": "/settings/models", "label": "Models"}]

    async def answer(_service, _bot, prompt, message, *, seconds):
        state.asked.append(message)
        if state.together:  # each answer comes only once both were asked
            await asyncio.wait_for(state.together.wait(), seconds)
        return state.answers.get(prompt, state.answer)

    async def with_redis(ask):
        return await ask(None)

    async def window(_client, event):
        state.moved.append(event)
        return state.outcome, None

    monkeypatch.setattr(screen, "app_pages", pages)
    monkeypatch.setattr(route, "answer_once", answer)
    monkeypatch.setattr(screen, "_with_redis", with_redis)
    monkeypatch.setattr(nav, "publish_and_wait", window)
    return state


def show(env, words, number="0"):
    """What the call says to ``words``, or None when they are the bot's to answer."""
    choice = env.client.post(f"{URL}/screen/decide", json={**WHO, "text": words}).json()["choice"]
    if choice is None:
        return None
    done = env.client.post(f"{URL}/screen/act", json={**WHO, "text": words, "id": number * 27, "choice": choice})
    assert done.status_code == 200, done.text
    return done.json()["say"]


def test_the_call_opens_what_the_chat_has_and_keeps_both_lines(env, seen):
    """TASK-4746"""
    env.memory.add_message("assistant", f"[Palette](/bots/playground?open={PALETTE})", author_entity_type="bot",
                           author_entity_id=BOT)
    asked = {**WHO, "text": "Show me the mockup"}
    choice = env.client.post(f"{URL}/screen/decide", json=asked).json()["choice"]
    assert not seen.moved and not env.shown and len(env.memory.get_messages(limit=9)) == 1  # choosing changes nothing
    act = {**asked, "id": "0" * 27, "choice": choice}
    for _ in range(2):  # a repeat keeps nothing twice
        assert env.client.post(f"{URL}/screen/act", json=act).json() == {"say": "It's open."}
    assert "1. Palette" in seen.asked[0] and seen.moved[0]["path"] == f"/bots/playground?open={PALETTE}"
    rows = env.memory.get_messages(limit=9)[1:]
    assert [(r["role"], r["content"], r["author"]["entity_id"]) for r in rows] == [
        ("user", "Show me the mockup", USER), ("assistant", "It's open.", "narrator")]
    assert rows[1]["author"]["entity_type"] == "system" and rows[1]["author"]["display_name"] == "Narrator"
    assert [m.get("author", {}).get("entity_id") for *_, m in env.shown[:2]] == [None, "narrator"]
    assert all(r["id"].startswith("lv-app-") for r in rows)


def test_other_words_and_a_model_that_cannot_say_are_the_bots(env, seen):
    assert show(env, "Did the tests pass?") is None and not seen.asked
    seen.answer = None
    assert show(env, "Show me the mockup") is None
    assert not seen.moved and not env.memory.get_messages(limit=9)


def test_a_device_that_cannot_be_moved_gets_the_link_in_the_chat(env, seen):
    from llm_bawt import ui_navigation as nav

    seen.outcome = nav.NO_CLIENT
    said = show(env, "open the models page")
    [_, row] = env.memory.get_messages(limit=9)
    assert "link is in the chat" in said and row["content"] == f"{said} [Models](/settings/models)"


def test_screen_routes_need_the_service_bearer(env):
    for path in ("decide", "act"):
        assert env.client.post(f"{URL}/screen/{path}", json={}, headers={"Authorization": "Bearer no"}).status_code == 401


def test_a_move_held_up_too_long_is_never_made(env, seen, monkeypatch):
    """By then the caller may have asked for something else."""
    monkeypatch.setattr(route, "ACT_WITHIN_SECONDS", -1)
    act = {**WHO, "text": "open it", "id": "0" * 27, "choice": {"do": "open", "path": "/tasks", "label": "Tasks"}}
    assert env.client.post(f"{URL}/screen/act", json=act).status_code == 503 and not seen.moved


def test_a_busy_agent_hears_next_turn_what_was_opened_meanwhile(env, seen):
    def notice():
        said = live_voice.add_call_lines([Message("user", "make it blue")], env.engine, bot_id=BOT,
                                         session_id=thread, user_prompt="make it blue")
        return said[-1].content

    thread = env.memory.get_short_term_manager().get_or_create_active_session()
    ask = {"author_entity_type": "user", "author_entity_id": USER}
    env.memory.add_message("user", "Fix the header", timestamp=time.time() - 20, **ask)
    show(env, "open the models page")
    steered = env.memory.add_message("user", "and the footer", timestamp=time.time() + 1, **ask)
    with env.engine.begin() as conn:  # sent into the running turn
        conn.execute(text("UPDATE messages SET interrupt_source_message_id = 'm1' WHERE id = :id"), {"id": steered})
    env.memory.add_message("assistant", "Fixed.", timestamp=time.time() + 2, author_entity_type="bot", author_entity_id=BOT)
    env.memory.add_message("user", "make it blue", timestamp=time.time() + 3, **ask)
    heard = notice()
    assert "User: open the models page\nNarrator: It's open." in heard and "OpenAI Narrator" not in heard
    env.memory.add_message("assistant", "Blue now.", timestamp=time.time() + 4, author_entity_type="bot", author_entity_id=BOT)
    assert notice() == "make it blue"


def at_work(env, monkeypatch, *, user=USER, trigger=None):
    """The bot in a turn that answers the chat's last message: one step over, one failed, one running."""
    from llm_bawt.service.turn_logs import TurnLogStore
    from llm_bawt.sessions.tool_call_store import ToolCallStore

    asked = trigger or env.memory.add_message("user", "Fix the export", author_entity_type="user", author_entity_id=USER)
    turns, turn_id = TurnLogStore(env.config), f"turn-{uuid.uuid4().hex}"
    with env.engine.begin() as conn:
        conn.execute(text("INSERT INTO turn_logs (id, created_at, path, stream, status, bot_id, user_id, trigger_message_id, "
                          "user_prompt, response_text) VALUES (:id, now(), '/', true, 'streaming', :bot, :user, :asked, "
                          "'Fix the export', 'Looking at TASK-12 first.')"),
                     {"id": turn_id, "bot": BOT, "user": user, "asked": asked})
    turn = turns.get_turn(turn_id)
    monkeypatch.setattr(route.get_service()._turn_log_store, "active_turn_for_bot", lambda bot: turn, raising=False)
    store, now = ToolCallStore(env.engine), time.time()
    for number, (tool, args, parent) in enumerate([
        ("Read", {"path": "a"}, None), ("Bash", {"command": "login --password hunter2"}, None),
        ("Grep", {"query": "helper"}, "c1"), ("mcp__app__run_tests", {"title": "Test the export"}, None)]):
        store.save_start(turn_id=turn.id, bot_id=BOT, user_id=USER, call_id=f"c{number}", tool_name=tool, arguments=args,
                         iteration=1, started_at=now - 100 + number, parent_tool_use_id=parent)
    with env.engine.begin() as conn:
        conn.execute(text("UPDATE tool_call_records SET ended_at = :now, is_error = (call_id = 'c1'), result_text = 'raw output'"
                          " WHERE turn_id = :turn AND call_id IN ('c0', 'c1')"), {"now": now, "turn": turn.id})
    return turn


def test_what_are_you_doing_is_answered_from_the_running_turns_steps(env, seen, monkeypatch):
    """TASK-4747"""
    at_work(env, monkeypatch)
    seen.answer = "Testing the export fix."
    assert show(env, "What are you doing?") == "Testing the export fix."
    [asked] = seen.asked
    steps = asked.partition("<steps>\n")[2].partition("\n</steps>")[0].splitlines()
    assert [line.partition(":")[0] for line in steps] == ["- over", "- failed", "- running, over a minute now"]
    assert steps[2].endswith("run tests; title=Test the export")
    for hidden in ("hunter2", "raw output", "helper", "TASK-12"):
        assert hidden not in asked
    rows = env.memory.get_messages(limit=9)[1:]
    assert [(r["role"], r["content"], r["author"]["entity_id"]) for r in rows] == [
        ("user", "What are you doing?", USER), ("assistant", "Testing the export fix.", "narrator")]
    assert not seen.moved


def test_what_the_call_answers_while_the_bot_writes_stays_with_that_reply(env, seen, monkeypatch):
    """TASK-4833: as words sent into the turn do, so it isn't shown above the reply."""
    turn, seen.answer, written = at_work(env, monkeypatch), "Testing the export fix.", [7, 90]

    async def turn_text_offset(*who):
        assert who == (BOT, USER, turn.id)
        return written.pop(0)

    monkeypatch.setattr(route.get_service(), "_redis_subscriber", SimpleNamespace(turn_text_offset=turn_text_offset),
                        raising=False)
    for _ in range(2):  # a repeat, when there is more of the reply, doesn't move it
        show(env, "What are you doing?")
    with env.engine.connect() as conn:
        rows = conn.execute(text("SELECT role, tells_message_id, interrupt_source_message_id, interrupt_content_offset "
                                 "FROM messages WHERE id LIKE 'lv-app-%' ORDER BY timestamp")).all()
    asked = turn.trigger_message_id
    assert [tuple(r) for r in rows] == [("user", None, asked, 7), ("assistant", asked, None, None)]
    assert [(m["tells_message_id"], m["interrupt_source_message_id"], m["interrupt_content_offset"])
            for *_, m in env.shown] == [(None, asked, 7), (asked, None, None)] * 2


@pytest.mark.parametrize("answer", ["bot", "Bot.", "", None])
def test_words_that_want_more_than_that_are_the_bots(env, seen, monkeypatch, answer):
    at_work(env, monkeypatch)
    seen.answer = answer
    assert show(env, "How is it that nine failed?") is None and len(seen.asked) == 1


def test_the_screen_still_moves_while_the_bot_works(env, seen, monkeypatch):
    """"Progress" and "status" are also names of things to open."""
    env.memory.add_message("assistant", f"[Progress](/bots/playground?open={PALETTE})", author_entity_type="bot",
                           author_entity_id=BOT)
    at_work(env, monkeypatch)
    seen.answers["calls.doing"], seen.together = "bot", asyncio.Barrier(2)
    assert show(env, "Open the progress page") == "It's open." and seen.moved
    assert len(seen.asked) == 2


def test_no_secret_reaches_the_model_that_tells_of_the_work(env, seen, monkeypatch):
    turn = at_work(env, monkeypatch)
    turn.user_prompt = "Rotate it with password=sample-secret, " + "then check it. " * 30
    turn.response_text = "Setting password: " + "k" * 390 + "sample-secret now."
    seen.answer = "Rotating it with password=sample-secret."
    assert "sample-secret" not in show(env, "What are you doing? password=sample-secret")
    [asked] = seen.asked
    assert "sample-secret" not in asked and "kkk" not in asked and "Rotate it with" in asked


@pytest.mark.parametrize(("said", "asks"), [
    ("What are you doing?", True), ("How's it going?", True), ("How much longer?", True), ("What's taking so long?", True),
    ("Are you still there?", True), ("Did the tests pass?", False), ("Make it blue", False), ("How are you " + "x" * 200, False),
])
def test_only_words_that_may_ask_how_it_goes_cost_a_models_time(said, asks):
    from llm_bawt.calls import progress

    assert progress.may_ask(said) is asks


@pytest.mark.parametrize("other", [{"user": "kim"}, {"trigger": "a-message-of-another-chat"}])
def test_work_in_another_chat_is_not_told_of(env, seen, monkeypatch, other):
    at_work(env, monkeypatch, **other)
    assert show(env, "What are you doing?") is None and not seen.asked


@pytest.fixture
def models(env, monkeypatch):
    """Which bots are private or local, and which small models have a working key."""
    from llm_bawt import bot_tags
    from llm_bawt.service import maintenance_default
    from llm_bawt.service.jobs import job_model

    from llm_bawt.service.calls import narration

    state = SimpleNamespace(private=False, companies=None, working={"claude-haiku-9@second", "tiny-mini@hosted", "shared-model"},
                            settings=RuntimeSettingsStore(env.config))
    monkeypatch.setattr(bot_tags.BotTags, "has", lambda *_, **__: state.private)
    monkeypatch.setattr(job_model, "allowed_companies", lambda *_, **__: state.companies)
    monkeypatch.setattr(maintenance_default, "small_models_anywhere",
                        lambda _config: ["claude-haiku-9@first", "claude-haiku-9@second", "tiny-mini@hosted"])
    monkeypatch.setattr(maintenance_default, "_usable", lambda _config, ref, _label: ref in state.working)

    def client(_config, ref):
        if ref not in state.working:
            raise LookupError(ref)

    monkeypatch.setattr(narration, "_client", client)
    return state


def inherited(env, bot=BOT):
    return env.client.get("/v1/narrator-model", params={"bot_id": bot} if bot else {}).json()


def test_with_no_model_chosen_narrator_uses_haiku_and_names_the_account(env, models):
    from llm_bawt.service.calls import narration

    haiku = {"model": "claude-haiku-9@second", "source": "haiku", "why_none": None}
    assert inherited(env) == inherited(env, None) == haiku
    assert narration._model_for(route.get_service(), BOT) == haiku["model"]
    models.working = {"tiny-mini@hosted"}
    assert inherited(env) == {"model": None, "source": None, "why_none": "no_haiku"}
    models.settings.set_value("global", "*", narration.MODEL_KEY, "tiny-mini@hosted")
    assert inherited(env) == {"model": "tiny-mini@hosted", "source": "setting", "why_none": None}


def test_a_chosen_model_whose_account_is_gone_is_not_offered_or_replaced(env, models):
    from llm_bawt.service.calls import narration

    gone = {"model": None, "source": None, "why_none": "disconnected"}
    models.settings.set_value("global", "*", narration.MODEL_KEY, "tiny-mini@hosted")
    models.working = {"claude-haiku-9@second"}
    assert inherited(env) == inherited(env, None) == gone  # not Haiku: someone chose who gets the chats
    assert narration._model_for(route.get_service(), BOT) is None

    def own(ref):
        return env.client.get("/v1/narrator-model", params={"bot_id": BOT, "model": ref}).json()

    assert own("tiny-mini@hosted") == gone
    assert own("claude-haiku-9@second") == {"model": "claude-haiku-9@second", "source": "own", "why_none": None}


def test_a_private_bots_chat_goes_only_to_a_model_chosen_for_it(env, models):
    from llm_bawt.service.calls import narration

    service, models.private = route.get_service(), True
    assert inherited(env)["why_none"] == "private"
    models.settings.set_value("global", "*", narration.MODEL_KEY, "shared-model")
    assert inherited(env)["why_none"] == "private" and narration._model_for(service, BOT) is None
    models.settings.set_value("bot", BOT, narration.MODEL_KEY, "its-own")
    assert narration._model_for(service, BOT) == "its-own"


def test_a_local_bots_chat_goes_online_only_by_the_users_choice(env, models):
    from llm_bawt.service.calls import narration

    service, models.companies = route.get_service(), frozenset()
    assert inherited(env)["why_none"] == "local" and narration._model_for(service, BOT) is None
    models.settings.set_value("global", "*", narration.MODEL_KEY, "shared-model")
    assert narration._model_for(service, BOT) == "shared-model"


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
