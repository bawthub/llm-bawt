"""Play a saved turn through Narrator and record what it would have said, when (TASK-4752).

The turn runs on its own clock, so a five-minute turn takes only as long as the
model calls in it. A call's real latency is added to that clock: a line is as
late in the replay as it would have been live.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Any

from .core import HEARD, HEARD_WAIT_SEC, PROGRESS, QUIET, SPEECH_CPS, Ask, Narrator
from .events import Event

TICK_SEC = 0.1
#: Nothing to say this long after the turn's end means it is over.
TAIL_SEC = 30.0

#: Streams the model's answer to the messages.
Stream = Callable[[list[dict[str, str]]], Iterable[str]]


@dataclass
class Line:
    kind: str
    asked_at: float
    first_word: float  # when the model's first word arrived
    starts: float  # when it would be heard: after the line before it
    ends: float
    text: str
    outcome: str  # spoken | quiet | dropped | failed
    prompt: str = ""
    own: bool = False  # the reply's own words, no model
    model: str = ""  # the model's answer, before it was made speakable


@dataclass
class Replay:
    lines: list[Line] = field(default_factory=list)

    @property
    def spoken(self) -> list[Line]:
        return [line for line in self.lines if line.outcome == "spoken"]

    def as_dict(self) -> dict[str, Any]:
        return {"lines": [asdict(line) for line in self.lines]}


def _timed(stream: Stream, ask: Ask) -> tuple[float, str]:
    """Seconds until there is something to say, and the whole line."""
    if ask.line is not None:
        return 0.0, ask.line
    began, first, text = time.perf_counter(), None, ""
    for piece in stream(ask.messages):
        text += piece
        if first is None and text.strip():
            first = time.perf_counter() - began
    if ask.kind == PROGRESS:  # said only once it is known to be new, so whole
        first = None
    first = first if first is not None else time.perf_counter() - began
    if ask.kind == HEARD and first > HEARD_WAIT_SEC:  # a live call stops waiting too
        return HEARD_WAIT_SEC, ""
    return first, text.strip()


def replay(events: list[tuple[float, Event]], stream: Stream, narrator: Narrator | None = None) -> Replay:
    narrator = narrator or Narrator()
    out = Replay()
    queue: Iterator[tuple[float, Event]] = iter(sorted(events, key=lambda e: e[0]))
    coming = next(queue, None)
    end = max((at for at, _ in events), default=0.0)
    now = 0.0

    def catch_up(until: float) -> None:
        nonlocal coming
        while coming is not None and coming[0] <= until:
            narrator.feed(coming[1], coming[0])
            coming = next(queue, None)

    while now <= end + TAIL_SEC:
        catch_up(now)
        ask = narrator.poll(now)
        if ask is None:
            now += TICK_SEC
            continue
        prompt = ask.messages[-1]["content"]
        try:
            latency, answer = _timed(stream, ask)
            if (text := narrator.words(answer)) is None:
                raise ValueError("no words for a part of the reply")
        except Exception as error:  # noqa: BLE001 - one failed line never ends a replay
            narrator.failed(now)
            out.lines.append(Line(ask.kind, now, now, now, now, str(error)[:200], "failed", prompt))
            now += TICK_SEC
            continue
        first = now + latency
        catch_up(first)
        starts = max(first, narrator.free_at)
        if text == QUIET:
            narrator.spoke(QUIET, first)
            out.lines.append(Line(ask.kind, now, first, first, first, "", "quiet", prompt, model=answer))
        elif not narrator.wanted(first):
            narrator.drop()
            out.lines.append(Line(ask.kind, now, first, first, first, text, "dropped", prompt, model=answer))
        else:
            narrator.spoke(text, first)
            out.lines.append(Line(ask.kind, now, first, starts, starts + len(text) / SPEECH_CPS,
                                  text, "spoken", prompt, ask.line is not None, answer))
        now = max(now + TICK_SEC, first)
    return out
