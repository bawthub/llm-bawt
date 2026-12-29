"""Narrator on a running turn, and its lines in the call's reply stream (TASK-4751)."""
from __future__ import annotations

import asyncio
import json
import time

import pytest

from llm_bawt.narrator import live as live_module
from llm_bawt.narrator.core import HEARD_CUES
from llm_bawt.narrator.events import StepEnded, StepStarted, StepWriting, TextDelta, TurnEnded, UserSaid
from llm_bawt.narrator.live import LiveNarration
from llm_bawt.narrator.steps import Step, describe
from llm_bawt.service import chat_response_adapter as adapter
from llm_bawt.service import voice_step
from tests.test_voice_step import (  # noqa: F401 - resolver is a fixture
    DONE, RECEIPT, _collect, _complete, _delta, _Reader, _request, _spoken, _started, _stream_service, _tool, resolver,
)

LONG = "The login page was missing its password check, so I put that back and " * 3 + "it works again."


def _run(events, stream):
    """What is said when ``events`` happen all at once."""
    async def scenario():
        said: list[str] = []
        narration = LiveNarration(stream, lambda line, _told: said.append(line))
        for event in events:
            narration.feed(event)
        await asyncio.wait_for(narration.run(), 10)
        return said
    return asyncio.run(scenario())


def test_a_long_reply_is_retold_and_a_short_one_said_as_written():
    said = _run([UserSaid("fix it"), TextDelta(LONG), TurnEnded()], lambda _: iter(["Password check is ", "back."]))
    assert said == ["Password check is back."]
    said = _run([UserSaid("fix it"), TextDelta("It is fixed now."), TurnEnded()], lambda _: iter(["never used"]))
    assert said == ["It is fixed now."]


def test_a_slow_model_never_keeps_the_user_waiting(monkeypatch):
    monkeypatch.setattr(live_module, "HEARD_WAIT_SEC", 0.1)

    async def scenario():
        said: list[str] = []

        def slow(_messages):
            time.sleep(0.6)
            yield "Too late."

        narration = LiveNarration(slow, lambda line, _told: said.append(line))
        narration.feed(UserSaid("look at the login page"))
        task = asyncio.create_task(narration.run())
        await asyncio.sleep(0.4)
        task.cancel()
        return said

    [line] = asyncio.run(scenario())  # the model was still silent when it was stopped
    assert line in HEARD_CUES


def test_a_first_line_that_has_begun_in_time_is_waited_for(monkeypatch):
    monkeypatch.setattr(live_module, "HEARD_WAIT_SEC", 0.2)

    def begins_in_time(_messages):
        yield "Okay, "
        time.sleep(0.4)
        yield "the login page."

    said = _run([UserSaid("look at the login page"), TurnEnded()], begins_in_time)
    assert said == ["Okay, the login page."]


def test_a_finished_reply_is_said_in_full_when_the_model_is_down():
    def down(_messages):
        raise ConnectionError
        yield

    listed = "Two things are left:\n- the password check in `login.py`\n- the sign-out link on the phone page"
    said = _run([UserSaid("what is left"), TextDelta(listed), TurnEnded()], down)
    assert "the sign-out link on the phone page" in said[-1] and "login.py" not in said[-1]


@pytest.mark.parametrize("answer", ["", "-", "**"])
def test_a_reply_the_model_has_no_words_for_is_said_as_written(answer):
    def model(messages):
        return iter(["Okay, looking." if "SAY: heard" in messages[-1]["content"] else answer])

    async def scenario():
        said: list[tuple[str, int]] = []
        narration = LiveNarration(model, lambda *line: said.append(line))
        narration.feed(UserSaid("fix it"))
        task = asyncio.create_task(narration.run())
        await asyncio.sleep(0.2)
        narration.feed(TextDelta(LONG))
        narration.feed(TurnEnded())
        await asyncio.wait_for(task, 10)
        return said

    assert asyncio.run(scenario()) == [("Okay, looking.", 0), (LONG, len(LONG))]


def test_a_part_that_only_repeats_may_go_without_words():
    first = "It is fixed now. "

    async def scenario():
        said: list[tuple[str, int]] = []
        narration = LiveNarration(lambda _: iter(["-"]), lambda *line: said.append(line))
        for event in (UserSaid("fix it"), TextDelta(first)):
            narration.feed(event)
        task = asyncio.create_task(narration.run())
        await asyncio.sleep(0.2)
        narration.feed(TextDelta(LONG))
        narration.feed(TurnEnded())
        await asyncio.wait_for(task, 10)
        return said

    said = asyncio.run(scenario())
    assert said[0][0] == first.strip() and said[-1] == ("", len(first + LONG))


@pytest.mark.parametrize(("change", "expected"), [
    ({"pending": True}, StepWriting("c1", "Bash", {"command": "df"})),
    ({}, StepStarted("c1", "Bash", {"command": "df"})),
    ({"event": "tool_end"}, StepEnded("c1")),
    ({"event": "tool_end", "is_error": True, "result": "secret"}, StepEnded("c1", "failed")),
    ({"parent_tool_use_id": "helper"}, None),
    ({"turn_id": "another-turn"}, None),
])
def test_a_step_is_followed_from_being_written_to_its_end(change, expected):
    event = _tool(tool_name="Bash", arguments={"command": "df"})
    who = {"turn_id": event["turn_id"], "bot_id": event["bot_id"], "user_id": event["user_id"]}
    assert voice_step.narrated_step({**event, "call_id": "c1", **change}, **who) == expected


def _narration_frames(monkeypatch, stream, reader):
    async def scenario():
        async def start(_service, _request, say):
            narration = LiveNarration(stream, say)
            narration.feed(UserSaid("fix it"))
            return narration

        monkeypatch.setattr(adapter, "start_narration", start)
        request = _request()
        request.own_narrator = True
        frames = await asyncio.wait_for(
            _collect(_stream_service(dict(RECEIPT), reader), request, extensions="comment"), 10)
        told = [json.loads(frame.removeprefix(adapter.EXTENSION_COMMENT)) for frame in frames
                if "service.narration" in frame]
        return frames, [{k: v for k, v in frame.items() if k != "object"} for frame in told]
    return asyncio.run(scenario())


def test_the_stream_carries_the_whole_reply_and_the_lines_to_say(monkeypatch, resolver):  # noqa: F811
    reader = _Reader([_started(), _delta(LONG), _complete(12 + len(LONG))])
    frames, told = _narration_frames(monkeypatch, lambda _: iter(["Password check is back."]), reader)
    assert told[0] == {"on": True} and told[-1] == {"say": "Password check is back.", "told": len(LONG)}
    assert _spoken(frames) == LONG and frames[-1] == DONE


def test_the_call_is_told_to_speak_the_reply_itself_if_narrator_breaks(monkeypatch, resolver):  # noqa: F811
    async def broken(_self):
        raise RuntimeError

    monkeypatch.setattr(LiveNarration, "run", broken)
    reader = _Reader([_started(), _delta(LONG), _complete(12 + len(LONG))])
    frames, told = _narration_frames(monkeypatch, lambda _: iter([]), reader)
    assert told == [{"on": True}, {"on": False}]
    assert _spoken(frames) == LONG and frames[-1] == DONE


def test_a_step_already_running_when_the_user_speaks_is_known(monkeypatch, resolver):  # noqa: F811
    """TASK-4747"""
    now = time.time()
    monkeypatch.setattr(voice_step, "recorded_steps", lambda _engine, turn: {
        "c0": Step("Read", {}, now, ended=now), "c1": Step("Bash", {"title": "Run the tests"}, now)})
    fed: list = []
    feed = LiveNarration.feed
    monkeypatch.setattr(LiveNarration, "feed", lambda self, event: (fed.append(event), feed(self, event))[1])
    end = {**_tool(12, tool_name="Bash", call_id="c1"), "event": "tool_end"}
    reader = _Reader([_started(), end, _delta(LONG), _complete(12 + len(LONG))])
    _narration_frames(monkeypatch, lambda _: iter(["Password check is back."]), reader)
    steps = [event for event in fed if isinstance(event, (StepStarted, StepEnded))]
    assert steps == [StepStarted("c1", "Bash", {"title": "Run the tests"}), StepEnded("c1")]


def test_a_step_is_told_without_its_secrets():
    told = describe("Bash", {"command": "deploy --token abc123def", "password": "hunter2", "description": "Ship it"})
    assert told.startswith("Bash; description=Ship it") and "abc123" not in told and "hunter2" not in told
