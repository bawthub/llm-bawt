"""Narrator on a running turn, and its lines in the call's reply stream (TASK-4751)."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llm_bawt.narrator.core import Narrator
from llm_bawt.narrator.events import StepEnded, StepStarted, StepWriting, TextDelta, TurnEnded, UserSaid
from llm_bawt.narrator.live import LiveNarration
from llm_bawt.narrator.steps import Step, describe
from llm_bawt.service import chat_response_adapter as adapter
from llm_bawt.service import voice_step
from tests.test_voice_step import (  # noqa: F401 - resolver is a fixture
    DONE, RECEIPT, _collect, _complete, _delta, _Reader, _request, _service, _spoken, _started, _stream_service, _tool, resolver,
)

LONG = "The login page was missing its password check, so I put that back and " * 3 + "it works again."


def _run(events, stream):
    """What is said when ``events`` happen all at once."""
    async def scenario():
        said: list[str] = []
        narration = LiveNarration(stream, lambda line, _told: said.append(line), narrator=Narrator("Sam"))
        for event in events:
            narration.feed(event)
        await asyncio.wait_for(narration.run(), 10)
        return said
    return asyncio.run(scenario())


def test_a_reply_is_always_retold():
    for reply in (LONG, "It is fixed now."):
        said = _run([UserSaid("fix it"), TextDelta(reply), TurnEnded()], lambda _: iter(["Sam says ", "it works."]))
        assert said == ["Sam says it works."]


def test_a_finished_reply_is_said_in_full_when_the_model_is_down():
    def down(_messages):
        raise ConnectionError
        yield

    listed = "Two things are left:\n- the password check in `login.py`\n- the sign-out link on the phone page"
    said = _run([UserSaid("what is left"), TextDelta(listed), TurnEnded()], down)
    assert said[-1].startswith("Sam says: ") and "the sign-out link on the phone page" in said[-1] and "login.py" not in said[-1]


@pytest.mark.parametrize("answer", ["", "-", "**"])
def test_a_reply_the_model_has_no_words_for_is_said_as_written(answer):
    def model(messages):
        return iter([answer])

    async def scenario():
        said: list[tuple[str, int]] = []
        narration = LiveNarration(model, lambda *line: said.append(line), narrator=Narrator("Sam"))
        narration.feed(UserSaid("fix it"))
        task = asyncio.create_task(narration.run())
        narration.feed(TextDelta(LONG))
        narration.feed(TurnEnded())
        await asyncio.wait_for(task, 10)
        return said

    assert asyncio.run(scenario()) == [(f"Sam says: {LONG}", len(LONG))]


def test_a_part_that_only_repeats_may_go_without_words():
    first = "It is fixed now. "

    async def scenario():
        said: list[tuple[str, int]] = []
        answers = iter(["Sam says it's fixed.", "-"])
        narration = LiveNarration(lambda _: iter([next(answers)]), lambda *line: said.append(line))
        for event in (UserSaid("fix it"), TextDelta(first)):
            narration.feed(event)
        task = asyncio.create_task(narration.run())
        await asyncio.sleep(0.2)
        narration.feed(TextDelta(LONG))
        narration.feed(TurnEnded())
        await asyncio.wait_for(task, 10)
        return said

    said = asyncio.run(scenario())
    assert said[0][0] == "Sam says it's fixed." and said[-1] == ("", len(first + LONG))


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
        "c1": Step("Bash", {"title": "Run the tests"}, now)})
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


def test_what_the_turn_does_is_heard_while_the_words_wait_for_its_step(monkeypatch, resolver):  # noqa: F811
    """TASK-4873: "Are you still there?" was said between two steps, and the next took 30 s."""
    monkeypatch.setattr(voice_step, "TURN_LOOK_SECONDS", 0.0)
    now = time.time()
    first, second = Step("Read", {"title": "Read the backup status"}, now), Step("Bash", {"title": "Check the uptime"}, now)
    looks = iter([{"c1": first}, {"c1": Step(first.tool, first.args, now, ended=now, error="failed")}, {"c1": Step(
        first.tool, first.args, now, ended=now, error="failed"), "c2": second}])
    last: dict = {}
    monkeypatch.setattr(voice_step, "recorded_steps", lambda _engine, turn: last.update(next(looks, last)) or dict(last))
    bound = resolver.return_value
    waits = {"status": "STEERING", "voice_direct_reply": False, "joining_turn_id": bound["voice_binding"]["turn_id"]}
    resolver.side_effect = [waits, waits, waits, bound]
    who = _tool()
    monkeypatch.setattr(voice_step.asyncio, "sleep", AsyncMock())
    heard: list = []

    async def scenario(user):
        service = _service()
        service._turn_log_store.get_turn = lambda _id: SimpleNamespace(
            bot_id=who["bot_id"], user_id=user, response_text="Yes, I am here.")
        await voice_step.observe_voice_step(
            service, _request(), dict(RECEIPT), _Reader([_started(), _complete()]),
            deadline=asyncio.get_running_loop().time() + 5, on_text=heard.append, on_step=heard.append,
            on_earlier=lambda *said: heard.append(said))

    asyncio.run(scenario(who["user_id"]))
    assert [event for event in heard if not isinstance(event, tuple)] == [
        StepStarted("c1", "Read", first.args), StepEnded("c1", "failed"), StepStarted("c2", "Bash", second.args)]
    # The record may already hold the answer to these words, which the stream speaks (TASK-4873).
    assert not any("Yes, I am here." in event for event in heard if isinstance(event, tuple))

    heard.clear()
    last.clear()
    resolver.side_effect = [waits, {"status": "FAILED"}]
    asyncio.run(scenario("somebody-else"))
    assert heard == []
