"""When Narrator speaks, and what may be said (TASK-4752)."""
from __future__ import annotations

import pytest

from llm_bawt.narrator.asks import DOING, FAILED, THERE, after_stop, asks
from llm_bawt.narrator.core import (
    BUSY_CUES, CUE_GAP_SEC, FAILED_CUES, HEARD, HEARD_WAIT_SEC, PROGRESS, QUIET, REPLY, SPEECH_CPS, Narrator, own_words, plain, spoken_line,
)
from llm_bawt.narrator.events import StepEnded, StepStarted, StepWriting, TextDelta, TurnEnded, UserSaid
from llm_bawt.narrator.memory import ChatMemory
from llm_bawt.narrator.replay import replay
from llm_bawt.narrator.steps import Step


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
    at, ask = _until_ask(n, at + 1, at + 6)
    assert ask.kind == PROGRESS and "- failed: Bash; description=Run the tests" in ask.messages[-1]["content"]
    n.spoke("Ah, that didn't go through.", at)
    assert _until_ask(n, at, at + 60) == (None, None)


@pytest.mark.parametrize("model", ["The backup check failed.", "-", None])
def test_a_failure_is_told_even_without_the_models_help(model: str | None) -> None:
    n = _greeted()
    n.feed(StepStarted("1", "Bash", {"description": "Check the backup"}), 1.0)
    at, _ = _until_ask(n, 1.0, 20.0)
    n.spoke(n.words("Now the backup."), at)
    if model is None:  # it is down
        for _ in range(5):
            n.failed(at) if n.poll(at) else None
            n._failures, n._hold_until = 5, at + 16
    n.feed(StepEnded("1", "failed"), at + 1)
    at, ask = _until_ask(n, at + 1, at + 30)
    assert ask.kind == PROGRESS
    line = n.words(model or "")
    assert line in _named(FAILED_CUES)  # the model's own words were too close to the line before
    n.spoke(line, at)
    assert _until_ask(n, at, at + 60) == (None, None)  # told once


def test_with_nothing_new_to_say_it_stays_quiet() -> None:
    assert _until_ask(_greeted(), 0.0, 120.0) == (None, None)
    n = _greeted()
    n.feed(StepStarted("1", "run_tests"), 5.0)
    at, _ = _until_ask(n, 5.0, 65.0)
    n.spoke(n.words("Tests are running now."), at)
    assert _until_ask(n, at, at + 120) == (None, None)  # it was said, and it is still that


def test_the_words_it_just_said_are_not_said_again() -> None:
    n = _greeted()
    for id_ in "12":
        n.feed(StepStarted(id_, "run_tests", {"suite": id_}), 5.0 * int(id_))
        at, _ = _until_ask(n, n.free_at, n.free_at + 60)
        said = n.words("Tests are running now.")
        n.spoke(said, at)
    assert said == QUIET


def test_a_long_call_is_told_of_while_it_is_written_and_again_when_more_is_known() -> None:
    n = _greeted()
    n.feed(StepWriting("1", "tasks_create"), 5.0)
    at, _ = _until_ask(n, 5.0, 60.0)
    assert at - 5.0 <= 4.0
    n.spoke(n.words("Now a new task."), at)
    n.feed(StepWriting("1", "tasks_create", {"title": "The bubble that moves"}), at)
    at, ask = _until_ask(n, at, at + 10)
    assert "The bubble that moves" in ask.messages[-1]["content"]
    n.spoke(n.words("Sam's writing it up about the bubble."), at)
    n.feed(StepWriting("1", "tasks_create", {"title": "The bubble that moves", "priority": ""}), at)
    assert _until_ask(n, at, at + 60) == (None, None)


def test_a_step_silences_the_stock_line() -> None:
    n = Narrator("Sam")
    n.feed(UserSaid("look at the login page"), 0.0)
    n.feed(StepStarted("1", "Bash", {"description": "Read the login page"}), 0.5)
    _, ask = _until_ask(n, 0.5, 10.0)
    assert ask.kind == PROGRESS and "Read the login page" in ask.messages[-1]["content"]


def test_one_stock_line_however_often_the_user_speaks() -> None:
    """TASK-4864: "One sec, one sec, one sec." Each message gets its own Narrator."""
    lines: list = []
    heard = []
    for at in (0.0, 22.0, 50.0, 58.0, 71.0, CUE_GAP_SEC + 80.0):
        n = Narrator("Sam", lines=lines)
        n.feed(UserSaid("hello?"), at)
        _, ask = _until_ask(n, at, at + 20.0)
        if ask:
            n.spoke(ask.line, at + HEARD_WAIT_SEC)
            heard.append(ask.line)
    assert heard == ["One sec.", "Just a moment."]


def test_what_an_earlier_narrator_said_of_a_step_is_not_said_again() -> None:
    lines: list = []
    said = []
    for at in (100.0, 120.0):
        n = Narrator("Sam", lines=lines)
        n.feed(UserSaid("hello?"), at)
        n.feed(StepStarted("1", "Bash", {"description": "Read the router log"}), at - 10.0)
        when, ask = _until_ask(n, at, at + 5.0)
        assert ask.kind == PROGRESS and when - at < 0.5  # at once, it has run for a while
        said.append(n.words("Sam's reading the router log."))
        n.spoke(said[-1], when)
    assert said == ["Sam's reading the router log.", QUIET]


def test_a_line_about_a_step_is_not_an_answer_and_not_late() -> None:
    n = Narrator("Sam", "he")
    n.feed(UserSaid("Stop calling him they."), 100.0)
    n.feed(StepStarted("1", "Bash", {"description": "Read the router log"}), 90.0)
    _, ask = _until_ask(n, 100.0, 103.0)
    assert ask.kind == PROGRESS and "Stop calling" not in ask.messages[-1]["content"]
    for wrong in ("Sure, I'll say he from here on.", "Sam says they're reading the router log."):
        assert n.words(wrong) is None
    assert n.words("Sam's reading the router log.") == "Sam's reading the router log." and n.wanted(103.0)
    n.feed(StepEnded("1"), 103.1)
    assert not n.wanted(103.2)
    n.drop()
    n.feed(TextDelta("He it is from now on. "), 103.3)
    assert "Stop calling" in n.poll(103.4).messages[-1]["content"]  # the bot answers it


def test_a_word_of_its_own_waits_for_what_follows() -> None:
    n = Narrator("Sam")
    n.feed(UserSaid("One sec?"), 0.0)
    n.feed(TextDelta("One sec. "), 0.1)
    assert n.poll(0.2) is None
    n.feed(TextDelta("The router is back. "), 0.3)
    assert "The router is back" in n.poll(0.4).messages[-1]["content"]


def test_other_bots_get_their_own_pronoun_and_an_unknown_one_its_name() -> None:
    n = Narrator("Sam", others={"Sam": "she", "Max": "he", "Kim": "", "Lee": "he"})
    n.feed(UserSaid("Can you stop calling Max they?"), 0.0)
    n.feed(TextDelta("Kim is busy too. "), 0.1)
    said = n.poll(0.2).messages[-1]["content"]
    assert 'Max is "he", never "they"' in said and 'For Kim say the name, never "they"' in said and "Lee" not in said
    assert 'If identifying the bot matters, use the name "Sam"; otherwise leave the bot out' in said


def test_it_catches_up_in_one_line_and_is_soon_silent_after_the_reply() -> None:
    """TASK-4751: he was still going through the parts 20 to 40 s after the text was complete."""
    n, at, asks = _greeted(), 1.0, []
    parts = [f"Point {i} is about one more thing that changed on the board today. " * 3 for i in range(12)]
    coming = [(1.0 + i * 0.8, TextDelta(part)) for i, part in enumerate(parts)] + [(11.0, TurnEnded())]
    while at < 60:
        while coming and coming[0][0] <= at:
            n.feed(coming.pop(0)[1], at)
        if ask := n.poll(at):
            content = ask.messages[-1]["content"]
            words = int(content.rsplit(" words at most", 1)[0].rsplit(" ", 1)[1])
            asks.append((at, ask, words))
            n.spoke("x" * (words * 6), at)
        at += 0.1
    (_, last, words) = asks[-1]
    assert "SAY: closing" in last.messages[-1]["content"] and words <= 30
    assert [("SAY: closing" in ask.messages[-1]["content"]) for _, ask, _ in asks].count(True) == 1
    told = "".join(ask.messages[-1]["content"] for _, ask, _ in asks)
    assert all(f"Point {i} " in told for i in range(12))  # nothing is dropped before the model saw it
    assert n.finished and n.free_at - 11.0 <= 12.0 + 20 * 6 / SPEECH_CPS


def test_consecutive_beats_make_attribution_optional_but_keep_the_name_for_who() -> None:
    n = Narrator("Sam", pronoun="she", listener="Ann")
    n.feed(UserSaid("is it up?"), 0.0)
    n.feed(TextDelta("I told Ann it is up. "), 0.1)
    said = n.poll(0.2).messages[-1]["content"]
    instruction = 'Leave the bot out unless identity matters. If asked who, name "Sam"; for a clear reference use "she" if needed'
    assert instruction in said and 'Ann is who you talk to: say "you"' in said
    n.spoke("The service is up.", 0.2)
    n.feed(TextDelta("I'll watch it."), 0.3)
    n.feed(TurnEnded(), 0.4)
    _, ask = _until_ask(n, 0.4, 20.0)
    said = ask.messages[-1]["content"]
    assert instruction in said and 'not "Sam"' not in said and "Ann" not in said


def test_the_bots_words_are_read_out_while_the_model_fails() -> None:
    n, at = _greeted(), 0.0
    n._failures, n._hold_until = 5, 100.0
    n.feed(TextDelta("I'll check the shoes. I'll compare the socks. " + "word " * 40 + ". "), at)
    for said in ("I'll check the shoes.", "I'll compare the socks."):
        at, ask = _until_ask(n, at, at + 9.0)
        assert ask.line == f"Sam says: {said}"  # never passed off as Narrator's own
        n.spoke(ask.line, at)


def test_progress_that_is_overtaken_is_not_said() -> None:
    for later in (TurnEnded(), TextDelta("It is fixed now, have a look. "), UserSaid("stop")):
        n = _greeted()
        n.feed(StepStarted("1", "run_tests"), 5.0)
        at, ask = _until_ask(n, 5.0, 12.0)
        assert ask.kind == PROGRESS and n.wanted(at)
        assert not n.wanted(at + 10)  # too late to be about now
        n.feed(later, at)
        assert not n.wanted(at)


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
    assert spoken_line(model, one_sentence=kind == PROGRESS) == said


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


@pytest.mark.parametrize("written, said", [
    ("It all works. " * 30, "One two three four five six seven eight nine ten."),
    ("It all works. " * 30 + "Shall I ship it?", None),
])
def test_a_closing_line_too_long_is_cut_at_a_sentence_unless_there_is_a_question(written, said):
    line = " ".join(["One two three four five six seven eight nine ten."] + ["More of it " * 7 + "here."] * 2)
    narrator = Narrator(bot="Sam")
    narrator.feed(UserSaid("Does it work?"), 0.0)
    narrator.feed(TextDelta(written), 1.0)
    narrator.feed(TurnEnded(), 1.0)
    assert narrator.poll(1.0) is not None
    assert narrator.words(line) == (said or line)


def test_the_listeners_name_stays_out_of_steps_and_the_last_line_is_not_told_again():
    narrator = Narrator(bot="Sam", listener="Kim")
    narrator.feed(UserSaid("You just read Sam's words out."), 0.0)
    narrator.feed(TextDelta("I'm checking the log.\n\n"), 1.0)
    first = narrator.poll(1.0).messages[-1]["content"]
    assert "begin with what Sam answers" in first and "You just said" not in first
    narrator.spoke("Sam is checking the log.", 1.0)
    narrator.feed(StepStarted("s1", "tasks_create", {"title": "Kim's first report"}), 1.0)
    steps = narrator.poll(8.0)
    assert steps.kind == PROGRESS
    told = steps.messages[-1]["content"]
    assert "the listener's first report" in told and "Kim's" not in told and "say \"you\"" in told
    narrator.drop()
    narrator.feed(TextDelta("It was the model."), 9.0)
    narrator.feed(TurnEnded(), 9.0)
    assert 'You just said "Sam is checking the log."' in narrator.poll(9.0).messages[-1]["content"]


@pytest.mark.parametrize("chat, again", [
    ("[User] Which are the three biggest folders in /usr?", True),
    ("<said>\nWhich are the three biggest folders in /usr?\n</said>\n<reply>\nlib.\n</reply>", True),
    ("[User] Is the pump still running?", False),
    ("[Sam] The three biggest folders in /usr are lib, local and share.", False),
    ("<said>\nHow full is it?\n</said>\n<reply>\nThe three biggest folders are lib and local.\n</reply>", False),
])
def test_a_question_asked_again_gets_its_answer_told_in_full(chat, again):
    narrator = Narrator(bot="Sam", history=[{"role": "user", "content": chat}])
    narrator.feed(UserSaid("What are the three biggest folders in /usr?"), 0.0)
    narrator.feed(TextDelta("Still lib, local and share."), 1.0)
    narrator.feed(TurnEnded(), 1.0)
    assert ("told in full again" in narrator.poll(1.0).messages[-1]["content"]) is again


def _asked_while_it_runs() -> Narrator:
    n = Narrator("Sam", "he", named=True, lines=[(0.0, "He's checking the free disk space.")])
    n.feed(UserSaid("What are you doing right now?", asks=DOING), 10.0)
    n.feed(StepStarted("1", "Bash", {"description": "Check the free disk space"}), 9.0)
    return n


def test_asked_what_it_does_the_running_step_is_told_at_once_though_told_before() -> None:
    n = _asked_while_it_runs()
    ask = n.poll(10.0)
    assert ask.kind == PROGRESS and "just asked what Sam is doing" in ask.messages[-1]["content"]
    assert n.words("-") is None  # no answer is a failed call here, not silence
    n.spoke(n.words("He's checking the free disk space."), 10.5)
    assert n.lines[-1] == (10.5, "He's checking the free disk space.")
    assert _until_ask(n, 10.5, 40.0) == (None, None)


def test_after_that_it_goes_on_telling_the_turn() -> None:
    n = _asked_while_it_runs()
    n.poll(10.0)
    n.spoke(n.words("He's checking the free disk space."), 10.5)
    n.feed(StepEnded("1"), 20.0)
    n.feed(TextDelta("I was on the disk, it is 72% full. "), 20.0)
    n.feed(StepStarted("2", "Bash", {"description": "Read the backup status"}), 20.5)
    ask = n.poll(20.6)
    assert ask.kind == REPLY and "72% full" in ask.messages[-1]["content"]
    assert "You just said" in ask.messages[-1]["content"] and "<said>" not in ask.messages[-1]["content"]


def test_asked_what_it_does_the_running_step_goes_before_what_is_left_to_tell() -> None:
    n = Narrator("Sam", "he", named=True, lines=[(0.0, "Yes, the backup file is missing.")])
    n.feed(UserSaid("What are you doing right now?", asks=DOING), 10.0)
    n.feed(TextDelta("Yes, one step failed: the backup file is missing. ", earlier=True), 10.0)
    n.feed(StepStarted("1", "Bash", {"description": "Count the folders"}), 9.0)
    assert n.poll(10.0).kind == PROGRESS and n.wanted(10.4)
    n.spoke(n.words("He's counting the folders."), 10.5)
    ask = _until_ask(n, 10.5, 40.0)[1]
    assert ask.kind == REPLY and n.words("Sam says the backup file is missing.") == QUIET


@pytest.mark.parametrize("answer, said", [
    ("- alone", QUIET), ("alone", QUIET), ('"-" alone.', QUIET),
    ("Done.", "Done."), ("All set.", "All set."), ("- Done.", "Done."), ("He's alone.", "He's alone."),
])
def test_the_word_after_the_dash_it_was_told_to_answer_with_is_not_said(answer: str, said: str) -> None:
    """A call spoke "alone" by itself (TASK-5008): "answer with - alone" had been taken at its word."""
    n = Narrator("Sam", "he", named=True)
    n.feed(UserSaid("What are you doing right now?", asks=DOING), 10.0)
    n.feed(TextDelta("This is step 3 of 7, which is meant to fail. ", earlier=True), 10.0)
    n.feed(StepStarted("3", "Bash", {"description": "Run step 3"}), 9.0)
    assert n.poll(10.0).kind == PROGRESS
    n.spoke(n.words("He's running step 3 now, the one meant to fail."), 10.5)
    ask = _until_ask(n, 10.5, 40.0)[1]
    assert ask.kind == REPLY and n.words(answer) == said


def test_what_was_heard_is_not_told_again_unless_it_answers_them_or_has_news() -> None:
    def told(line: str, earlier: bool) -> str | None:
        n = Narrator("Sam", "he", named=True, lines=[(0.0, "The backup file is missing.")])
        n.feed(UserSaid("Did anything fail so far?"), 10.0)
        n.feed(TextDelta("The backup file is missing, and the load is high. ", earlier=earlier), 10.0)
        assert n.poll(10.0).kind == REPLY
        return n.words(line)

    assert told("He says the backup file is missing.", True) == QUIET
    assert told("Yes, the backup file is missing.", False) == "Yes, the backup file is missing."
    news = "The backup file is missing, and the load reached 17, above the 16 processors."
    assert told(news, True) == news


@pytest.mark.parametrize("said, what", [
    ("What are you doing?", DOING), ("How's it going?", DOING), ("How much longer?", DOING), ("What's taking so long?", DOING),
    ("Wow. Hello? Are you still there?", THERE), ("Wow. Um, hello?", THERE), ("Hello?", THERE), ("Can you hear me?", THERE),
    ("Did anything fail so far?", FAILED), ("Has anything gone wrong?", FAILED), ("What failed?", FAILED), ("Any errors so far?", FAILED),
    ("Did the tests pass?", ""), ("Did anything fail in last night's backup?", ""), ("Make it blue", ""), ("Hello Sam, make it blue", ""),
    ("How are you " + "x" * 200, ""), ("", ""),
])
def test_which_words_the_steps_answer(said, what) -> None:
    assert asks(said) == what


def _busy(said: str, *, failed: bool = False, cued: bool = True) -> Narrator:
    n = Narrator("Sam", "he", named=True, lines=[(0.0, "One sec.")] if cued else [])
    n.feed(UserSaid(said, asks=asks(said), busy=True), 10.0)
    if failed:
        n.failed_before({"0": Step("Read", {"title": "Read the backup status"}, 1.0, ended=2.0, error="failed")})
    return n


def test_asked_if_anyone_is_there_the_running_step_answers_at_once() -> None:
    n = _busy("Hello? Are you still there?")
    n.feed(StepStarted("1", "Bash", {"description": "Check the uptime"}), 10.0)
    ask = n.poll(10.0)
    assert ask.kind == PROGRESS and "Sam is still here" in ask.messages[-1]["content"]
    n.spoke(n.words("He's still here, checking the uptime."), 10.5)
    assert _until_ask(n, 10.5, 40.0) == (None, None)


def test_between_two_steps_it_still_says_the_bot_is_there_and_then_tells_the_step() -> None:
    n = _busy("Are you still there?")
    at, ask = _until_ask(n, 10.0, 20.0)
    assert ask.kind == HEARD and at < 12 and ask.line == BUSY_CUES[0].format(bot="Sam")
    n.spoke(n.words(""), at)
    n.feed(StepStarted("1", "Bash", {"description": "Check the uptime"}), 12.0)
    ask = _until_ask(n, 12.0, 20.0)[1]
    assert ask.kind == PROGRESS and "They just asked" not in ask.messages[-1]["content"]


def test_a_bot_that_isnt_busy_answers_for_itself() -> None:
    n = Narrator("Sam", "he", named=True, lines=[(0.0, "One sec.")])
    n.feed(UserSaid("Did anything fail so far?", asks=FAILED), 10.0)
    assert _until_ask(n, 10.0, 20.0) == (None, None)


@pytest.mark.parametrize("failed", [True, False])
@pytest.mark.parametrize("running", [True, False])
def test_asked_if_anything_failed_it_knows(failed, running) -> None:
    n = _busy("Did anything fail so far?", failed=failed)
    if running:
        n.feed(StepStarted("1", "Bash", {"description": "Count the folders"}), 10.0)
    ask = n.poll(10.0)
    told = ask.messages[-1]["content"]
    assert ask.kind == PROGRESS and "asked if anything failed" in told
    # It hears what runs now, or that nothing does: else it makes up what came after the failure.
    assert ("Count the folders" in told) is running and ("Between two steps now" in told) is not running
    assert ("failed: Read; title=Read the backup status" in told) is failed
    assert ("none has failed so far" in told) is not failed


def test_what_failed_before_is_no_news_unless_asked() -> None:
    assert _until_ask(_busy("Make it blue", failed=True), 10.0, 40.0) == (None, None)


def test_a_failure_between_two_steps_comes_with_no_guess_at_the_next() -> None:
    n = Narrator("Sam", "he", named=True, lines=[(-20.0, "One sec.")])
    n.feed(StepStarted("0", "Bash", {"description": "Read the backup status"}), 0.0)
    n.feed(StepEnded("0", "failed"), 10.0)
    told = _until_ask(n, 10.2, 30.0)[1].messages[-1]["content"]
    assert "failed: Bash" in told and "Between two steps now" in told


@pytest.mark.parametrize("said, rest", [
    ("Stop, please.", ""), ("the light back on. Stop, please.", ""), ("was throwing down... Stop please.", ""),
    ("Okay, that's enough.", ""), ("Can you stop talking, please?", ""), ("Be quiet for a minute.", ""), ("Hold on.", ""),
    ("Wait a second.", ""), ("Stop it. Stop!", ""), ("Stop. What's the weather?", "what s the weather"),
    ("Wait, what did she say?", None), ("Stop calling him they.", None), ("Stop the server.", None), ("No, don't stop.", None),
    ("When does the bus stop?", None), ("Is that quiet enough?", None), ("Thanks", None), ("", None),
])
def test_which_words_tell_it_to_stop(said, rest) -> None:
    assert after_stop(said) == rest


def test_told_to_stop_it_never_goes_back_to_what_they_talked_over() -> None:
    """TASK-5199: "Stop, please" was answered with the rest of the story."""
    memory = ChatMemory()
    story = "Elias lit the lamp. The storm came in from the west. "
    n = Narrator("Sam", "he", answers=memory.answers)
    n.feed(TextDelta(story, earlier=True), 10.0)
    n.feed(UserSaid("the lamp. Stop, please.", busy=True), 10.0)
    n.feed(StepStarted("1", "Bash", {"description": "Write the next part"}), 10.0)
    more = "The boat was saved. "
    n.feed(TextDelta(more, earlier=True), 14.0)  # written before the bot had the words
    assert _until_ask(n, 10.0, 40.0) == (None, None) and n.told == len(story + more)
    n.feed(TextDelta("Stopped."), 40.0)
    n.feed(TurnEnded(), 40.0)
    ask = n.poll(40.1)
    assert ask.kind == REPLY and "<reply>\nStopped.\n</reply>" in ask.messages[-1]["content"]
    # Nor does their next message, while the bot is still in that turn, bring it back.
    memory.split("turn", 0.0, "")
    assert memory.split("turn", 0.0, story + more)[1].strip() == ""


def test_told_to_stop_and_do_something_else_the_steps_are_told() -> None:
    n = Narrator("Sam", "he")
    n.feed(TextDelta("The storm came in. ", earlier=True), 10.0)
    n.feed(UserSaid("Stop. Look at the login page.", busy=True), 10.0)
    n.feed(StepStarted("1", "Bash", {"description": "Open the login page"}), 10.0)
    _, ask = _until_ask(n, 10.0, 30.0)
    assert ask.kind == PROGRESS and "storm" not in ask.messages[-1]["content"]


def test_any_other_interruption_still_gets_what_they_missed() -> None:
    n = Narrator("Sam", "he")
    n.feed(TextDelta("The storm came in. ", earlier=True), 10.0)
    n.feed(UserSaid("What was her name?", busy=True), 10.0)
    assert n.poll(10.0).kind == REPLY
