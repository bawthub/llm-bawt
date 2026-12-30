"""What a narrator calls a bot, and what it knows when the user speaks mid-turn (TASK-4864)."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from llm_bawt import bots
from llm_bawt.calls import narrator_chat, progress, pronouns
from llm_bawt.narrator.core import PROGRESS
from llm_bawt.narrator.steps import Step
from llm_bawt.service.calls import narration
from llm_bawt.service.jobs import own_model


@pytest.fixture
def service(monkeypatch):
    team = [SimpleNamespace(slug="sam", name="Sam"), SimpleNamespace(slug="max", name="Max")]
    monkeypatch.setattr(bots, "BotManager", lambda _config: SimpleNamespace(
        get_bot=lambda slug: next(bot for bot in team if bot.slug == slug), list_bots=lambda: team))
    monkeypatch.setattr(narrator_chat, "chat_so_far", lambda *_a, **_kw: narrator_chat.ChatSoFar([], turn))
    monkeypatch.setattr(own_model, "known_user_name", lambda *_a: "")
    monkeypatch.setattr(narration, "_stream_for", lambda *_a, **_kw: lambda _messages: iter(["-"]))
    monkeypatch.setattr(narration, "_memories", {})
    monkeypatch.setattr(pronouns, "bot_pronouns", lambda _config: {"max": "he"})
    now = time.time()
    turn = SimpleNamespace(id="t1", response_text="", created_at=None)
    monkeypatch.setattr(progress, "recorded_steps", lambda _engine, _turn: {
        "0": Step("Read", {"title": "Old"}, now - 60, ended=now - 50), "1": Step("Bash", {"title": "Read the log"}, now - 20)})
    return SimpleNamespace(config=None, _default_bot="sam", _turn_log_store=SimpleNamespace(engine=None))


@pytest.mark.parametrize("bot, by_voice, called", [("max", "she", "he"), ("sam", "she", "she"), ("sam", "they", "")])
def test_the_bots_own_setting_goes_before_its_voice(service, bot, by_voice, called) -> None:
    narrator, _, _ = narration._narrator(service, bot_id=bot, user_id="u", session_id=None, pronoun=by_voice)
    assert narrator.pronoun == called and narrator.others == {"Sam": "", "Max": "he"}


def test_what_the_bot_is_doing_is_known_at_once_and_what_was_said_is_kept(service, monkeypatch) -> None:
    async def user_id(*_a):
        return "u"

    monkeypatch.setattr(narration, "request_user_id", user_id)
    request = SimpleNamespace(messages=[{"role": "user", "content": "hello?"}], user="u", bot_id="sam",
                              session_id=None, narrator_pronoun="they", user_message_id=None)

    async def speak_twice():
        first = await narration.start_narration(service, request, lambda *_a: None)
        ask = first._narrator.poll(asyncio.get_running_loop().time())
        first._narrator.spoke("Sam's reading the log.", asyncio.get_running_loop().time())
        second = await narration.start_narration(service, request, lambda *_a: None)
        return ask, second._narrator.lines

    ask, lines = asyncio.run(speak_twice())
    assert ask.kind == PROGRESS and "Read the log" in ask.messages[-1]["content"] and "Old" not in ask.messages[-1]["content"]
    assert [line for _, line in lines] == ["Sam's reading the log."]
