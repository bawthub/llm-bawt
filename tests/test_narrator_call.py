"""The busy call again, with a model that says the plainest thing (TASK-4864).

Run it with a real one on every change to Narrator: ``scripts/narrator_call.py``.
"""
from __future__ import annotations

import re

import pytest

from llm_bawt.narrator.core import HEARD_CUES, REPLY
from llm_bawt.narrator.replay import replay_call, transcript
from tests.support import busy_call


def _plain_model(messages):
    """The first sentence of the reply, or the step it is told of."""
    asked = messages[-1]["content"]
    if reply := re.search(r"<reply>\n(.*?)\n</reply>", asked, re.S):
        return iter(["Sam says: " + re.split(r"(?<=[.!?]) ", reply.group(1))[0]])
    step = re.findall(r"description=([^;\n]+)", asked)
    return iter([f"He's at this: {step[-1]}." if step else "-"])


def _was_heard(line) -> bool:
    return len(line.heard.split()) * 2 >= len(line.text.split())


@pytest.fixture(scope="module")
def told():
    return replay_call(busy_call.messages, busy_call.turn(), _plain_model, busy_call.narrator)


def test_nothing_is_said_twice(told) -> None:
    lines = [line.text for _, one in told for line in one.spoken if _was_heard(line)]
    assert len(lines) == len(set(lines)), transcript(told, busy_call.turn())
    assert sum(line in HEARD_CUES for line in lines) <= 1


def test_what_the_bot_wrote_while_they_talked_is_told(told) -> None:
    """It answered while the user was already talking again, and they never heard it."""
    after = [line for _, one in told[3:] for line in one.spoken]
    assert after[0].kind == REPLY and "Max is a he" in after[0].text
    assert "wrote this before hearing <said>" in after[0].prompt


def test_the_whole_turn_is_accounted_for(told) -> None:
    """Every part of what it wrote was told in one line they heard."""
    parts = [part for _, one in told for line in one.spoken if line.kind == REPLY and _was_heard(line)
             for part in re.findall(r"<reply>\n(.*?)\n</reply>", line.prompt, re.S)]
    for sentence in ("Max is a he", "take your time", "restarted itself, and I'm confirming", "Max is on this same outage"):
        assert sum(sentence in part for part in parts) == 1, sentence


def test_a_step_is_told_only_while_it_is_true(told) -> None:
    steps = [(at, event) for at, event in busy_call.turn()]
    for _, one in told:
        for line in one.spoken:
            if name := re.fullmatch(r"He's at this: (.*)\.", line.text):
                [begun] = [e for _, e in steps if getattr(e, "args", {}).get("description") == name.group(1)]
                start = next(at for at, e in steps if e is begun)
                assert start <= line.starts, line.text
