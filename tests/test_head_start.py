"""TASK-5203: a chat bot's reply is asked for while the caller is still pausing."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt.clients import direct_usage
from llm_bawt.clients.usage_hook import last_finish_reason, report_usage
from llm_bawt.models.message import Message
from llm_bawt.service.calls import head_start
from llm_bawt.service.calls.head_start import HeadStarts
from llm_bawt.service.schemas import ChatCompletionRequest, ChatMessage

KEY = ("chatty", "owner")


class Client:
    """Answers from a script, one entry per request. An exception in it is raised."""

    model_definition = {"type": "openai"}
    model_alias = "model-a"

    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []
        self.gate = threading.Event()
        self.gate.set()

    def stream_raw(self, messages, **kwargs):
        self.asked.append([m.content for m in messages])
        for item in self.replies.pop(0):
            self.gate.wait(5)
            if isinstance(item, Exception):
                raise item
            yield item
        report_usage(self, {"id": f"r{len(self.asked)}"}, stopped="stop")


@pytest.fixture
def rig(monkeypatch):
    bot = SimpleNamespace(agent_backend=None, harness="chat")
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda _config: SimpleNamespace(get_bot=lambda _id: bot))
    monkeypatch.setattr(head_start, "apply_request", lambda *_a: None)
    charged = []
    monkeypatch.setattr("llm_bawt.service.usage.background_spend.BackgroundSpendRecorder",
                        lambda _definition: charged.append)
    out = SimpleNamespace(bot=bot, charged=charged, heads=HeadStarts(), client=None, after=[], ran=[])

    def reply(ctx, messages, *, ask):
        """A reply with one tool round, as the real loops make."""
        first = list(ask(ctx.llm_bawt.client.stream_raw, messages, stop=None))
        out.ran.append("tool")
        yield from first

    monkeypatch.setattr(head_start, "chat_reply_stream", reply)

    def prepare(text, *, practice):
        assert practice is True
        return [Message("system", "be kind"), Message("user", text)]

    def start(client, text="hello there", replying=False):
        out.client = client
        llm = SimpleNamespace(client=client, bot_id="chatty", user_id="owner", prepare_messages_for_query=prepare)
        service = SimpleNamespace(
            config=None, is_replying=lambda _bot: replying,
            _resolve_request_model=lambda *_a: ("model-a", []), _get_llm_bawt=lambda *_a: llm)
        request = ChatCompletionRequest(messages=[ChatMessage(role="user", content=text)], bot_id="chatty")
        return out.heads.begin(service, request, bot_id="chatty", user_id="owner")

    def turn(text="hello there"):
        ask = out.heads.asker(*KEY)
        return ask(out.client.stream_raw, [Message("system", "be kind"), Message("user", text)], stop=None)

    out.start, out.turn = start, turn
    yield out
    if left := out.heads._heads.get(KEY):
        left.drop()


def until(check):
    end = time.monotonic() + 5
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


def finished(rig):
    until(lambda: rig.heads._heads[KEY]._done)


def test_the_turn_gets_the_answer_already_under_way(rig):
    assert rig.start(Client(["Hi", " you"]))
    finished(rig)
    assert list(rig.turn()) == ["Hi", " you"]
    assert len(rig.client.asked) == 1
    assert rig.ran == []  # what follows the answer, tools included, is the turn's


def test_an_answer_still_coming_is_followed_live(rig):
    client = Client(["Hi", " you"])
    client.gate.clear()
    rig.start(client)
    until(lambda: client.asked)
    reply = rig.turn()
    client.gate.set()
    assert list(reply) == ["Hi", " you"]
    assert len(client.asked) == 1


def test_other_words_ask_again(rig):
    rig.start(Client(["old"], ["new"]))
    finished(rig)
    assert list(rig.turn("hello there, one more thing")) == ["new"]
    until(lambda: rig.charged)  # the finished answer was paid for


def test_only_the_first_request_of_a_turn_may_use_it(rig):
    rig.start(Client(["first"], ["second"]))
    finished(rig)
    ask = rig.heads.asker(*KEY)
    messages = [Message("system", "be kind"), Message("user", "hello there")]
    assert list(ask(rig.client.stream_raw, messages, stop=None)) == ["first"]
    assert list(ask(rig.client.stream_raw, messages, stop=None)) == ["second"]


def test_a_newer_one_replaces_the_last(rig):
    client = Client(["old", "old"], ["new"])
    client.gate.clear()
    rig.start(client)
    until(lambda: client.asked)
    old = rig.heads._heads[KEY]
    rig.start(client, "hello there you")
    assert old.stopped.is_set()
    client.gate.set()
    assert list(rig.turn("hello there you")) == ["new"]


def test_the_turn_counts_its_usage_and_why_it_stopped(rig):
    rig.start(Client(["Hi"]))
    finished(rig)
    counted = []
    with direct_usage.usage_counted_by(rig.client, SimpleNamespace(record=counted.append)):
        last_finish_reason.set(None)
        list(rig.turn())
    assert counted == [{"id": "r1"}]
    assert last_finish_reason.get() == "stop"
    assert rig.charged == []


def test_a_failure_before_any_words_is_asked_again(rig):
    rig.start(Client([RuntimeError("busy")], ["fine"]))
    finished(rig)
    assert list(rig.turn()) == ["fine"]


def test_a_failure_after_words_reaches_the_turn(rig):
    rig.start(Client(["Hi", RuntimeError("cut")]))
    finished(rig)
    reply = rig.turn()
    assert next(reply) == "Hi"
    with pytest.raises(RuntimeError):
        next(reply)


def test_one_no_turn_takes_goes_away(rig, monkeypatch):
    monkeypatch.setattr(head_start, "KEEP_SECONDS", 0.05)
    rig.start(Client(["Hi"]))
    until(lambda: KEY not in rig.heads._heads and rig.charged)
    assert rig.charged == [{"id": "r1"}]


def test_agents_and_a_bot_still_replying_get_none(rig):
    client = Client(["Hi"])
    assert not rig.start(client, replying=True)
    rig.bot.agent_backend = "claude-code"
    assert not rig.start(client)
    assert client.asked == []


def test_an_agent_model_behind_a_chat_bot_is_never_asked(rig):
    client = Client(["Hi"])
    client.model_definition = {"type": "agent_backend"}
    rig.start(client)
    until(lambda: KEY not in rig.heads._heads)
    assert client.asked == []


def test_practice_saves_nothing():
    from llm_bawt.service.core import ServiceLLMBawt

    bot = object.__new__(ServiceLLMBawt)
    bot._turn_source = SimpleNamespace(_last_history_load_at=7.0)
    bot.bot_id, bot.user_id, bot.config = "chatty", "owner", None
    bot.model_definition = {"type": "openai"}
    bot.history_manager = SimpleNamespace(messages=[Message("user", "earlier")])
    bot._refresh_history_if_stale = Mock()
    bot._persistence = Mock()
    bot._build_context_messages = lambda *_a, **_k: list(bot.history_manager.messages)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("llm_bawt.service.first_run.week_prompt", lambda *_a, **_k: None)
        patch.setattr("llm_bawt.service.first_run.message_note", lambda *_a, **_k: None)
        messages = bot.prepare_messages_for_query("hello", practice=True)
    assert [m.content for m in messages] == ["earlier", "hello"]
    bot._persistence.assert_not_called()
    assert bot._cached._last_history_load_at == 7.0

    bot._turn_follow_up, bot._due_follow_ups = "ask how it went", [{"id": 1}]
    with pytest.MonkeyPatch.context() as patch:
        engine = Mock()
        patch.setattr("llm_bawt.utils.db.get_shared_engine", engine)
        bot._mark_follow_ups_sent()
    engine.assert_not_called()
