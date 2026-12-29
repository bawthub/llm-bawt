"""When Narrator speaks, and what may be said (TASK-4752)."""
from __future__ import annotations

import pytest

from llm_bawt.narrator.core import HEARD, PROGRESS, QUIET, REPLY, Narrator, own_words, plain, spoken_line
from llm_bawt.narrator.events import StepEnded, StepStarted, StepWriting, TextDelta, TurnEnded, UserSaid
from llm_bawt.narrator.replay import replay


def _greeted(at: float = 0.0) -> Narrator:
    """A narrator that has said its first line and is silent again."""
    n = Narrator()
    n.feed(UserSaid("look at the login page"), at)
    assert n.poll(at).kind == HEARD
    n.spoke("Okay, the login page.", at)
    return n


def _until_ask(n: Narrator, start: float, end: float):
    at = start
    while at < end:
        if ask := n.poll(at):
            return at, ask
        at += 0.1
    return None, None


def test_speaks_at_once_when_the_user_has_spoken() -> None:
    n = Narrator()
    n.feed(UserSaid("look at the login page"), 0.0)
    ask = n.poll(0.0)
    assert ask.kind == HEARD and "look at the login page" in ask.messages[-1]["content"]


def test_an_answer_already_there_beats_the_first_line() -> None:
    n = Narrator()
    n.feed(UserSaid("is it up?"), 0.0)
    assert n.poll(0.0).kind == HEARD
    n.feed(TextDelta("Yes, it has been up all day. "), 0.3)
    assert not n.wanted(0.4)
    n.drop()
    ask = n.poll(0.5)
    assert (ask.kind, ask.line) == (REPLY, "Yes, it has been up all day.")


def test_a_call_still_being_written_is_told() -> None:
    n = _greeted()
    n.feed(StepWriting("1", "tasks_create", {"title": "Fix the login page"}), 5.0)
    at, ask = _until_ask(n, 5.0, 12.0)
    assert ask.kind == PROGRESS and at >= 6.5
    assert "Fix the login page" in ask.messages[-1]["content"]


def test_a_quick_call_alone_is_never_told_but_several_are() -> None:
    n = _greeted()
    n.feed(StepStarted("1", "read"), 5.0)
    n.feed(StepEnded("1"), 5.2)
    assert _until_ask(n, 5.0, 30.0) == (None, None)
    for i in "23":
        n.feed(StepStarted(i, "read"), 30.0)
        n.feed(StepEnded(i), 30.2)
    _, ask = _until_ask(n, 30.3, 40.0)
    assert ask.kind == PROGRESS and ask.steps == ("1", "2", "3")


def test_progress_that_is_over_or_overtaken_is_not_said() -> None:
    for later in (StepEnded("1"), TextDelta("It is fixed now, have a look. "), UserSaid("stop")):
        n = _greeted()
        n.feed(StepStarted("1", "run_tests"), 5.0)
        at, ask = _until_ask(n, 5.0, 12.0)
        assert ask.kind == PROGRESS and n.wanted(at, "I'm running the tests.")
        n.feed(later, at)
        assert not n.wanted(at, "I'm running the tests.")


def test_the_same_progress_is_said_once() -> None:
    n = _greeted()
    n.feed(StepStarted("1", "run_tests"), 5.0)
    at, _ = _until_ask(n, 5.0, 12.0)
    n.spoke("I'm running the tests now.", at)
    again, ask = _until_ask(n, at, at + 60)
    assert ask.kind == PROGRESS and again - at >= 30
    assert not n.wanted(again, "Still running the tests.")
    assert n.wanted(again, "I'm uploading the pictures.")


def test_a_short_reply_is_said_in_its_own_words_and_a_long_one_is_retold() -> None:
    n = _greeted()
    n.feed(TextDelta("I found the bug. "), 5.0)
    assert n.poll(5.0).line == "I found the bug."
    n.spoke("I found the bug.", 5.0)
    n.feed(TextDelta("The form drops the address. " * 12 + "Shall I fix it?"), 5.1)
    n.feed(TurnEnded(), 5.2)
    _, ask = _until_ask(n, 5.2, 12.0)
    assert ask.line is None and "asks them" in ask.messages[-1]["content"]


def test_a_reply_waits_for_the_end_of_a_sentence() -> None:
    n = _greeted()
    n.feed(TextDelta("I found the"), 5.0)
    n.feed(StepStarted("1", "read"), 5.1)
    assert n.poll(5.2) is None
    n.feed(TextDelta(" bug. Now"), 5.3)
    assert n.poll(5.4).line == "I found the bug."


def test_a_list_number_does_not_end_a_sentence() -> None:
    n = _greeted()
    n.feed(TextDelta("Please check two things.\n\n1. "), 5.0)
    assert n.poll(5.0).line == "Please check two things."


def test_a_failing_model_is_asked_less_and_less() -> None:
    n = Narrator()
    n.feed(UserSaid("hello"), 0.0)
    n.feed(TextDelta("word " * 60 + "."), 0.0)
    n.feed(TurnEnded(), 0.0)
    asked, at = [], 0.0
    while at < 60:
        if n.poll(at):
            asked.append(at)
            n.failed(at)
        at += 0.5
    gaps = [b - a for a, b in zip(asked, asked[1:])]
    assert gaps[:5] == [1, 2, 4, 8, 16] and max(gaps) == 16


@pytest.mark.parametrize("text, said", [
    ("**Done.** It is live:", "Done. It is live."),
    ("Run `make`.", None),
    ("See https://example.com/a.", None),
    ("- one\n- two", None),
    ("word " * 40, None),
])
def test_own_words(text: str, said: str | None) -> None:
    assert own_words(text) == said


def test_plain_leaves_out_what_is_only_for_the_eye() -> None:
    assert plain("[The page](https://a.b/c) uses src/app/page.tsx (abc1234f) for TASK-12, 6/10 and/or 3.5.") \
        == "The page uses the file for the task, 6/10 and/or 3.5."
    assert plain(r"It is at C:\apps\one.exe now.") == "It is at the path on screen now."
    assert plain("Run `make x --all`, then:\n```\nls\n```") == "Run the command on screen, then:\nthe command on screen"


@pytest.mark.parametrize("kind, model, mentioned, said", [
    (HEARD, "Okay, the login page.", True, "Okay, the login page."),
    (HEARD, "Yes, I can hear you.", True, QUIET),  # an answer, before there is one
    (PROGRESS, "I'm running the tests. They look fine.", True, "I'm running the tests."),
    (PROGRESS, "Still running the tests.", False, "I'm running the tests."),
    (PROGRESS, "Still running the tests.", True, "Still running the tests."),
    (PROGRESS, "word " * 20, True, QUIET),
    (REPLY, " - ", True, QUIET),
])
def test_spoken_line(kind: str, model: str, mentioned: bool, said: str) -> None:
    assert spoken_line(kind, model, mentioned) == said


def test_replay_adds_the_models_latency_to_the_turns_own_clock() -> None:
    def stream(messages):
        yield "Okay, the login page." if "SAY: heard" in messages[-1]["content"] else "-"

    out = replay([(0.0, UserSaid("the login page")), (4.0, TextDelta("It works again now.")), (4.1, TurnEnded())], stream)
    assert [(line.kind, line.text, line.own) for line in out.spoken] == [
        (HEARD, "Okay, the login page.", False), (REPLY, "It works again now.", True)]
    assert out.spoken[1].starts == pytest.approx(4.1, abs=0.11)


def test_replay_goes_on_after_a_failed_call() -> None:
    def stream(messages):
        raise RuntimeError("down")
        yield

    out = replay([(0.0, UserSaid("hi")), (1.0, TextDelta("It works again now.")), (1.1, TurnEnded())], stream)
    assert [line.outcome for line in out.lines] == ["failed", "spoken"]
