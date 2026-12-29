"""When Narrator speaks, and what may be said (TASK-4752)."""
from __future__ import annotations

import pytest

from llm_bawt.narrator.core import (
    FAILED_CUES, HEARD, HEARD_WAIT_SEC, PROGRESS, QUIET, QUIET_GAPS_SEC, REPLY, WAIT_CUES, Narrator, own_words, plain,
    reply_words, spoken_line,
)
from llm_bawt.narrator.events import StepEnded, StepStarted, StepWriting, TextDelta, TurnEnded, UserSaid
from llm_bawt.narrator.replay import replay


def _greeted(at: float = 0.0) -> Narrator:
    """A narrator that has said its stock line and is silent again."""
    n = Narrator("Sam")
    n.feed(UserSaid("look at the login page"), at - HEARD_WAIT_SEC)
    ask = n.poll(at)
    assert (ask.kind, ask.line) == (HEARD, "One sec.")
    n.spoke(ask.line, at)
    return n


def _named(cues: tuple[str, ...]) -> list[str]:
    return [cue.format(bot="Sam") for cue in cues]


def _until_ask(n: Narrator, start: float, end: float):
    at = start
    while at < end:
        if ask := n.poll(at):
            return at, ask
        at += 0.1
    return None, None


def test_what_the_user_said_gets_no_answer_only_a_stock_line_after_a_silence() -> None:
    n = Narrator("Sam")
    n.feed(UserSaid("look at the login page"), 0.0)
    assert n.poll(HEARD_WAIT_SEC - 0.1) is None
    n.spoke(n.poll(HEARD_WAIT_SEC).line, HEARD_WAIT_SEC)
    n.feed(TextDelta("It is up. "), 3.0)
    ask = n.poll(3.0)  # the model learns what was asked with the first thing there is to tell
    assert "look at the login page" in ask.messages[-1]["content"] and len(ask.messages) == 1


def test_an_answer_that_comes_soon_needs_no_stock_line() -> None:
    n = Narrator("Sam")
    n.feed(UserSaid("is it up?"), 0.0)
    n.feed(TextDelta("Yes, it has been up all day. "), 0.3)
    assert n.poll(0.4).kind == REPLY


def test_a_call_still_being_written_is_told() -> None:
    n = _greeted()
    n.feed(StepWriting("1", "tasks_create", {"title": "Fix the login page"}), 5.0)
    at, ask = _until_ask(n, 5.0, 12.0)
    assert ask.kind == PROGRESS and "writing it" in ask.messages[-1]["content"]
    assert "Fix the login page" in ask.messages[-1]["content"]


def test_a_failed_step_is_told_once_even_if_it_was_told_of_while_it_ran() -> None:
    n = _greeted()
    n.feed(StepStarted("1", "Bash", {"description": "Run the tests"}), 5.0)
    at, _ = _until_ask(n, 5.0, 12.0)
    n.spoke("Tests next.", at)
    n.feed(StepEnded("1", "failed"), at + 1)
    at, ask = _until_ask(n, at + 1, at + 6)  # the third remark on the same wait comes later
    assert ask.kind == PROGRESS and "- failed: Bash; description=Run the tests" in ask.messages[-1]["content"]
    n.spoke("Ah, that didn't go through.", at)
    assert "failed" not in _until_ask(n, at, at + 30)[1].messages[-1]["content"]


@pytest.mark.parametrize("model", ["The backup check failed.", "-", None])
def test_a_stock_line_still_says_that_a_step_failed(model: str | None) -> None:
    n = _greeted()
    n.feed(StepStarted("1", "Bash", {"description": "Check the backup"}), 1.0)
    at, _ = _until_ask(n, 1.0, 20.0)
    n.spoke(n.words("Now the backup."), at)
    if model is None:  # it is down
        for _ in range(5):
            n.failed(at)
    n.feed(StepEnded("1", "failed"), at + 1)
    at, ask = _until_ask(n, at + 1, at + 30)
    assert ask.kind == PROGRESS
    line = n.words(model or "")
    assert line in _named(FAILED_CUES)
    n.spoke(line, at)
    at, ask = _until_ask(n, at, at + 60)
    assert n.words("") in _named(WAIT_CUES)  # told once


def test_a_silence_is_always_filled_with_or_without_a_step() -> None:
    n = _greeted()
    at, said = 0.0, []
    while at < 60:
        if ask := n.poll(at):
            assert ask.kind == PROGRESS
            assert ask.line in _named(WAIT_CUES)  # no model: there is nothing to tell
            n.spoke(ask.line, at)
            said.append(at)
        at += 0.1
    gaps = [b - a for a, b in zip([0.0, *said], said)]
    assert max(gaps) <= QUIET_GAPS_SEC[-1] + 2.0  # and the time a line takes


def test_progress_that_is_overtaken_is_not_said() -> None:
    for later in (TurnEnded(), TextDelta("It is fixed now, have a look. "), UserSaid("stop")):
        n = _greeted()
        n.feed(StepStarted("1", "run_tests"), 5.0)
        at, ask = _until_ask(n, 5.0, 12.0)
        assert ask.kind == PROGRESS and n.wanted(at)
        assert not n.wanted(at + 10)  # too late to be about now
        n.feed(later, at)
        assert not n.wanted(at)


def test_what_was_already_said_becomes_a_cue_and_cues_take_turns() -> None:
    n = _greeted()
    n.feed(StepStarted("1", "run_tests"), 5.0)
    at, heard = 5.0, []
    for _ in range(4):
        at, _ask = _until_ask(n, at, at + 60)
        heard.append(n.words("Tests are running now."))
        n.spoke(heard[-1], at)
    assert heard == ["Tests are running now.", *_named(WAIT_CUES)[:3]]


def test_the_model_is_told_which_first_words_were_just_used() -> None:
    n = _greeted()
    n.feed(StepStarted("1", "read"), 0.0)
    for line in ("Sam's reading it.", "Checking the page."):
        at, _ = _until_ask(n, n.free_at, n.free_at + 30)
        n.spoke(line, at)
    at, ask = _until_ask(n, n.free_at, n.free_at + 30)
    assert ask.messages[-1]["content"].endswith("Don't start with One, Sam's, Checking, any other -ing word")
    n.drop()
    n.feed(TextDelta("I found the bug. "), at)
    ask = n.poll(at)  # but a reply opens with whose it is
    assert "crediting Sam by name" in ask.messages[-1]["content"]
    assert ask.messages[-1]["content"].endswith("Don't start with One, Checking, any other -ing word")


def test_every_part_of_a_reply_is_retold_however_short() -> None:
    n = _greeted()
    n.feed(TextDelta("I found the bug. "), 5.0)
    ask = n.poll(5.0)
    assert ask.line is None and "I found the bug." in ask.messages[-1]["content"]
    n.spoke("Sam found the bug.", 5.0)
    n.feed(TextDelta("The form drops the address. " * 12 + "Shall I fix it?"), 5.1)
    n.feed(TurnEnded(), 5.2)
    _, ask = _until_ask(n, 5.2, 12.0)
    assert ask.line is None and "what it asks them or" in ask.messages[-1]["content"]
    assert "crediting" not in ask.messages[-1]["content"]  # once is enough


def test_the_length_of_a_line_follows_the_length_of_the_reply() -> None:
    assert [reply_words("word " * n) for n in (3, 30, 100, 260, 900)] == [9, 22, 35, 80, 80]


def test_a_reply_waits_for_the_end_of_a_sentence() -> None:
    n = _greeted()
    n.feed(TextDelta("I found the"), 1.0)
    n.feed(StepStarted("1", "read"), 1.1)
    assert n.poll(1.2) is None
    n.feed(TextDelta(" bug. Now"), 1.3)
    assert "<reply>\nI found the bug.\n</reply>" in n.poll(1.4).messages[-1]["content"]


def test_a_list_number_does_not_end_a_sentence() -> None:
    n = _greeted()
    n.feed(TextDelta("Please check two things.\n\n1. "), 5.0)
    assert "<reply>\nPlease check two things.\n</reply>" in n.poll(5.0).messages[-1]["content"]


def test_cues_and_the_bots_words_go_on_while_the_model_fails() -> None:
    n = _greeted()
    n.feed(StepStarted("1", "read"), 2.0)
    at, _ = _until_ask(n, 2.0, 20.0)
    for _ in range(4):
        n.failed(at)
    at, ask = _until_ask(n, at, at + 8.0)
    assert ask.kind == PROGRESS and ask.line in _named(WAIT_CUES) and n.wanted(at)
    n.spoke(ask.line, at)
    n.feed(TextDelta("I'll check the shoes. I'll compare the socks. " + "word " * 40 + "."), at)
    for said in ("I'll check the shoes.", "I'll compare the socks."):
        at, ask = _until_ask(n, at, at + 4.0)
        assert ask.line == f"Sam says: {said}"  # never passed off as Narrator's own
        n.spoke(ask.line, at)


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


def test_a_secret_is_never_said_and_never_in_what_the_model_reads() -> None:
    assert plain("Set password=sample-secret now.") == "Set password=something private now."
    assert plain("Tokens: 1200 in. The password: change it.") == "Tokens: 1200 in. The password: change it."
    narrator = Narrator()
    narrator.feed(UserSaid("Rotate it, password: sample-secret"), 0.0)
    narrator.feed(TextDelta("It is rotated. "), 0.0)
    ask = narrator.poll(0.0)
    assert "Rotate it" in ask.messages[-1]["content"] and "sample-secret" not in str(ask.messages)


def test_plain_leaves_out_what_is_only_for_the_eye() -> None:
    assert plain("[The page](https://a.b/c) uses src/app/page.tsx (abc1234f) for TASK-12, 6/10 and/or 3.5.") \
        == "The page uses the file for the task, 6/10 and/or 3.5."
    assert plain("Look in /usr/lib, not /etc/x1/conf.d.") == "Look in usr lib, not the path on screen."
    assert plain(r"It is at C:\apps\one.exe now.") == "It is at the path on screen now."
    assert plain("Run `make x --all`, then:\n```\nls\n```") == "Run the command on screen, then:\nthe command on screen"


@pytest.mark.parametrize("kind, model, said", [
    (PROGRESS, '"Hm, it came back?', "Hm, it came back?"),
    (PROGRESS, '"How" to what?', '"How" to what?'),
    (PROGRESS, "Hm. Let me see. It could be the page.", "Hm. Let me see."),
    (PROGRESS, "word " * 20, ("word " * 20).strip()),
    (PROGRESS, "...", QUIET),
    (REPLY, " - ", QUIET),
    (REPLY, "The command on screen.", QUIET),
])
def test_spoken_line(kind: str, model: str, said: str) -> None:
    assert spoken_line(kind, model) == said


def test_replay_adds_the_models_latency_to_the_turns_own_clock() -> None:
    out = replay([(0.0, UserSaid("the login page")), (6.0, TextDelta("It works again now.")), (6.1, TurnEnded())],
                 lambda _: iter(["Sam says it works again."]), Narrator("Sam"))
    assert [(line.kind, line.text, line.own) for line in out.spoken] == [
        (HEARD, "One sec.", True), (REPLY, "Sam says it works again.", False)]
    assert out.spoken[0].starts == pytest.approx(HEARD_WAIT_SEC, abs=0.11)


def test_replay_goes_on_after_a_failed_call() -> None:
    def stream(messages):
        raise RuntimeError("down")
        yield

    out = replay([(0.0, UserSaid("hi")), (1.0, TextDelta("It works again now.")), (1.1, TurnEnded())], stream,
                 Narrator("Sam"))
    assert [(line.outcome, line.text) for line in out.lines] == [
        ("failed", "down"), ("spoken", "Sam says: It works again now.")]
