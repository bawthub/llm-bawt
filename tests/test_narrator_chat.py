"""The chat Narrator has read before a turn (TASK-4751)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from llm_bawt.calls import narrator_chat
from llm_bawt.narrator.core import HISTORY_CHARS, Narrator
from llm_bawt.narrator.events import TextDelta, UserSaid
from llm_bawt.service.calls import narration


def _row(id_, role, content, **more):
    return {"id": id_, "role": role, "content": content, **more}


@pytest.fixture
def read(monkeypatch):
    monkeypatch.setattr(narrator_chat, "_begins", {})
    turn: list = [None]
    service = SimpleNamespace(_turn_log_store=SimpleNamespace(active_turn_for_bot=lambda _bot: turn[0]))

    def chat(rows, said="Why would it do that?", said_id=None, running=None):
        turn[0] = running
        monkeypatch.setattr(narrator_chat, "chat_rows", lambda *_args, **_kw: rows)
        so_far = narrator_chat.chat_so_far(
            service, bot_id="sam", bot_name="Sam", user_id="u", session_id=None, said=said, said_id=said_id)
        return [line["content"] for line in so_far.messages], so_far.turn
    return chat


def test_each_part_says_who_it_is_from_and_the_new_message_is_left_out(read) -> None:
    rows = [
        _row("1", "user", "Is the backup okay?"),
        _row("lv-own-1", "assistant", "Sam says it ran last night."),
        _row("2", "assistant", "It ran last night. password: sample-secret"),
        _row("3", "user", "A test is done.", author_entity_type="bot"),
        _row("4", "user", "Why would it do that?"),
    ]
    said, _ = read(rows)
    assert said[:2] == ["[User] Is the backup okay?", "[Narrator] Sam says it ran last night."]
    assert said[2].startswith("[Sam] It ran last night.") and "sample-secret" not in said[2] and len(said) == 3
    assert read(rows, said_id="1")[0][0].startswith("[Narrator]")  # the id decides when there is one


def test_a_line_they_talked_over_says_so(read) -> None:
    said, _ = read([_row("lv-own-1", "assistant", "Sam says it ran"), _row("lv-own-2", "assistant", 'It is "done."')])
    assert said == ["[Narrator] Sam says it ran" + narrator_chat.CUT_OFF, '[Narrator] It is "done."']


@pytest.mark.parametrize("answer, named, line", [
    ("Sam says it ran.", False, "Sam says it ran."), ("-", True, ""), ("-", False, None), (None, True, None)])
def test_what_waited_is_retold_in_one_line(monkeypatch, read, answer, named, line) -> None:
    asked: list = []

    def stream(messages):
        asked.append(messages[-1]["content"])
        if answer is None:
            raise ConnectionError
        yield answer

    monkeypatch.setattr(narration, "_narrator", lambda *_a, **_kw: (Narrator("Sam", named=named), stream, {}))
    text = "The backup ran. It took an hour. " * 20
    assert asyncio.run(narration.retell(
        None, bot_id="sam", user_id="u", session_id=None, text=text, pronoun="he", seconds=5)) == line
    assert len(asked) == 1 and "SAY: closing" in asked[0]
    assert ("<heard>" in asked[0]) is named  # else nothing was


def test_the_oldest_drop_out_a_large_piece_at_a_time(read) -> None:
    rows = [_row(str(n), "assistant", f"{n} " + "word " * 200) for n in range(60)]
    starts = [read(rows[:n])[0][0].split()[1] for n in range(1, 60)]
    assert len(set(starts)) <= 5 and starts[-1] != "0"  # so the model has the start cached most times
    assert all(sum(map(len, read(rows[:n])[0])) <= narrator_chat.MAX_CHARS for n in range(1, 60))


def test_what_they_heard_of_a_running_answer_is_known(read) -> None:
    running = SimpleNamespace(id="t1", user_id="u", trigger_message_id="1", response_text="The backup skips Sundays.")
    assert read([_row("1", "user", "Is the backup okay?")], running=running)[1] is running
    [writing] = narrator_chat.still_writing("Sam", running.response_text)
    assert writing["content"] == "[Sam, in an answer still being written] The backup skips Sundays."


def test_a_long_turn_stays_within_a_size_too() -> None:
    n = Narrator("Sam", history=[{"role": "user", "content": "[User] " + "old " * 5000}])
    n.feed(UserSaid("go on"), 0.0)
    for at in range(0, 600, 20):
        n.feed(TextDelta("word " * 400 + ". "), at)
        assert n.poll(at) is not None
        n.spoke(f"Line {at}.", at)
    assert sum(len(m["content"]) for m in n.history) <= HISTORY_CHARS
    assert n.history[0]["role"] == "user" and n.history[-1]["content"] == "Line 580."


def test_the_chat_and_the_turn_so_far_are_cached_for_the_next_line() -> None:
    asked: dict = {}

    class Messages:
        def stream(self, **fields):
            asked.update(fields)
            raise ConnectionError

    chat = [{"role": "user", "content": "[User] Hi"}, {"role": "user", "content": "[Sam] Hello"}]
    client = SimpleNamespace(api_model="small", client=SimpleNamespace(messages=Messages()))
    messages = [*chat, {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    with pytest.raises(ConnectionError):
        list(narration.model_stream(client, "Be brief.", chat)(messages))
    assert [isinstance(m["content"], list) for m in asked["messages"]] == [False, True, False, False, True]
    assert asked["messages"][-1]["content"][0]["text"] == "c"
