"""A real call, names and places changed: the user speaks seven times while the bot works for
almost five minutes, and it takes each message only once its step is over (TASK-4864)."""
from __future__ import annotations

import json
from pathlib import Path

from llm_bawt.narrator.core import Narrator
from llm_bawt.narrator.events import Event, StepEnded, StepStarted, TextDelta, TurnEnded
from llm_bawt.narrator.replay import Message

_CALL = json.loads((Path(__file__).parents[1] / "fixtures" / "busy_call.json").read_text())
WORD_SEC = 0.04

messages = [Message(**message) for message in _CALL["messages"]]


def turn() -> list[tuple[float, Event]]:
    events: list[tuple[float, Event]] = [(_CALL["over"], TurnEnded())]
    for at, text in _CALL["text"]:
        words = f"{text}\n\n".split(" ")
        events += [(at + n * WORD_SEC, TextDelta(word + " " * (n < len(words) - 1))) for n, word in enumerate(words)]
    for n, step in enumerate(_CALL["steps"], 1):
        args = {"description": step["description"]} if step["description"] else {}
        events += [(step["start"], StepStarted(str(n), step["tool"], args)),
                   (step["end"], StepEnded(str(n), "failed" if step["failed"] else None))]
    return sorted(events, key=lambda item: item[0])


def narrator() -> Narrator:
    others = _CALL["pronouns"]
    return Narrator(_CALL["bot"], others[_CALL["bot"]], others)
