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

from .asks import asks
from .core import PROGRESS, QUIET, SPEECH_CPS, Ask, Narrator
from .events import Event, StepEnded, StepStarted, TextDelta, UserSaid
from .memory import ChatMemory
from .steps import Step, follow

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
    heard: str | None = None  # what of it was, when the user talked over it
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
    return first, text.strip()


def replay(events: list[tuple[float, Event]], stream: Stream, narrator: Narrator | None = None,
           *, start: float = 0.0, until: float | None = None) -> Replay:
    """``until``: the user speaks then, so nothing starts after it."""
    narrator = narrator or Narrator()
    out = Replay()
    queue: Iterator[tuple[float, Event]] = iter(sorted(events, key=lambda e: e[0]))
    coming = next(queue, None)
    end = until if until is not None else max((at for at, _ in events), default=0.0) + TAIL_SEC
    now = start

    def catch_up(until: float) -> None:
        nonlocal coming
        while coming is not None and coming[0] <= until:
            narrator.feed(coming[1], coming[0])
            coming = next(queue, None)

    while now < end if until is not None else now <= end:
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
        if until is not None and first >= until:
            break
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


@dataclass(frozen=True)
class Message:
    """Something the user said on a call. ``begins``: their first word, which stops what is being said."""
    text: str
    begins: float
    sent: float
    taken: float | None  # when the bot had it; None when it never did


def replay_call(messages: list[Message], turn: list[tuple[float, Event]], stream: Stream,
                make: Callable[[], Narrator]) -> list[tuple[Message, Replay]]:
    """One turn of the bot while the user keeps talking (TASK-4864): a Narrator for each message,
    with what the service gives it. ``turn`` starts at 0, begun by the first message."""
    memory, out, heard = ChatMemory(), [], None
    turn = sorted(turn, key=lambda item: item[0])
    for n, message in enumerate(messages):
        until = messages[n + 1].begins if n + 1 < len(messages) else None
        memory.forget_unheard(heard)
        events: list[tuple[float, Event]] = []
        earlier: dict[str, Step] = {}
        for at, event in turn:
            if at < message.sent:
                follow(earlier, event, at)
        if n:
            written = "".join(event.text for at, event in turn if at < message.sent and isinstance(event, TextDelta))
            _, untold = memory.split("turn", 0.0, written)
            ended = {event.id for at, event in turn if at < message.sent and isinstance(event, StepEnded)}
            events = [(message.sent, TextDelta(untold, earlier=True))] if untold else []
            events += [(at, event) for at, event in turn
                       if at < message.sent and isinstance(event, StepStarted) and event.id not in ended]
        narrator = make()
        narrator.lines, narrator.answers = memory.lines, memory.answers
        memory.started = memory.started_at = message.sent
        for at, event in events:
            narrator.feed(event, at)
        narrator.feed(UserSaid(message.text, asks=asks(message.text), busy=bool(n)), message.sent)
        narrator.failed_before({id_: step for id_, step in earlier.items() if step.error is not None})
        taken = message.taken if message.taken is not None else float("inf")
        coming = [(at, TextDelta(event.text, earlier=at < taken) if n and isinstance(event, TextDelta) else event)
                  for at, event in turn if at >= message.sent and (until is None or at < until)]
        told = replay(coming, stream, narrator, start=message.sent, until=until)
        for line in told.spoken:
            line.heard = line.text if until is None else _heard(line, until)
        heard = " ".join(line.heard or "" for line in told.spoken).strip() or None
        out.append((message, told))
    return out


def _heard(line: Line, until: float) -> str:
    """As much of it as was said before the user talked over it."""
    share = (until - line.starts) / max(0.1, line.ends - line.starts)
    words = line.text.split()
    return " ".join(words[:max(0, int(share * len(words)))])


def transcript(messages: list[tuple[Message, Replay]], turn: list[tuple[float, Event]]) -> str:
    """What was said and heard, between what the bot was really doing."""
    written: list[tuple[float, Event]] = []
    for at, event in turn:  # each stretch of text on one line
        if isinstance(event, TextDelta) and written and isinstance(before := written[-1][1], TextDelta):
            written[-1] = written[-1][0], TextDelta(before.text + event.text)
        else:
            written.append((at, event))
    rows = [(at, "", f"step {event.id} starts: {event.args.get('description') or event.tool}" if isinstance(event, StepStarted)
             else f"step {event.id} {'FAILS' if event.error else 'ends'}" if isinstance(event, StepEnded)
             else f"writes: {' '.join(event.text.split())}" if isinstance(event, TextDelta) else "turn over")
            for at, event in written if not isinstance(event, UserSaid)]
    for message, told in messages:
        rows.append((message.sent, "USER", message.text))
        rows += [(line.starts, "NARRATOR", line.text if line.heard == line.text else f"{line.heard}|| [talked over: {line.text}]")
                 for line in told.spoken]
    return "\n".join(f"{at:6.1f}  {who:8}  {text}" for at, who, text in sorted(rows, key=lambda row: row[0]))
