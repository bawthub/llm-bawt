"""The bot's steps in a turn as a Narrator is told of them: what each is for, and
whether it is running, over or failed. Never what a step returned (TASK-4747)."""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from agent_bridge.secret_scrub import scrub_text

from .events import Event, StepEnded, StepStarted, StepWriting

#: A call's own words for what it is; the rest of it is only a hint.
_TITLES = ("description", "title")
_TITLE_CHARS = 160
_ARG_CHARS = 80
_STEP_CHARS = 320
_READ_CHARS = 2000  # a file being written can be a whole argument
#: Steps told of at once, the latest ones.
MAX_STEPS = 12
THINKING = "- no step now, it is thinking"


@dataclass
class Step:
    tool: str
    args: dict[str, Any]
    since: float
    writing: bool = False
    ended: float | None = None
    error: str | None = None
    told_as: str | None = None  # how it was described when a line last covered it
    reported: bool = False  # its end was in a message to the model

    @property
    def untold_failure(self) -> bool:
        return self.error is not None and not self.reported


def follow(steps: dict[str, Step], event: Event, now: float) -> bool:
    """Bring ``steps`` up to date; False when ``event`` is not about one."""
    if isinstance(event, (StepWriting, StepStarted)):
        writing = isinstance(event, StepWriting)
        step = steps.get(event.id)
        if step is None:
            steps[event.id] = Step(event.tool, event.args, now, writing)
        else:
            step.args, step.writing = event.args or step.args, writing
    elif isinstance(event, StepEnded):
        if (step := steps.get(event.id)) is not None:
            step.ended, step.error = now, event.error
    else:
        return False
    return True


def lines(steps: Iterable[Step], now: float) -> list[str]:
    """One line for each, the latest ones."""
    return [_line(step, now) for step in list(steps)[-MAX_STEPS:]]


def current(steps: Iterable[Step]) -> str:
    """What the bot does now: its newest step still running, or nothing."""
    running = [step for step in steps if step.ended is None]
    return describe(running[-1].tool, running[-1].args) if running else ""


def _line(step: Step, now: float) -> str:
    if step.error is not None:
        state = "failed"  # not why: error text is for the eye, and gets read out
    elif step.ended is not None:
        state = "over"
    else:
        open_for = now - step.since
        state = ("writing it" if step.writing else "running") + (
            ", over a minute now" if open_for > 60 else ", a while now" if open_for > 15 else "")
    return f"- {state}: {describe(step.tool, step.args)}"


def describe(tool: str, args: dict[str, Any]) -> str:
    """A step for the model: the call's name and the start of each argument, secrets hidden."""
    out = [tool.rsplit("__", 1)[-1].replace("_", " ")]
    # A call's own description says best what it is for.
    for key in sorted(args, key=lambda k: k not in _TITLES):
        value = args[key]
        if value in (None, "", [], {}):
            continue
        # With its name, which is what tells a password from other words.
        text = " ".join(unnumbered(scrub_text(f"{key}={value}"[:_READ_CHARS])).split())
        limit = len(key) + 1 + (_TITLE_CHARS if key in _TITLES else _ARG_CHARS)
        out.append(f"{text[:limit]}{'…' if len(text) > limit else ''}")
    return "; ".join(out)[:_STEP_CHARS]


def unnumbered(text: str) -> str:
    """Without task numbers and commit ids."""
    text = re.sub(r"\s*\((?:TASK-\d+|[0-9a-f]{7,40})(?:,\s*(?:TASK-\d+|[0-9a-f]{7,40}))*\)", "", text)
    text = re.sub(r"\bTASK-\d+\b", "the task", text)
    return re.sub(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b", "the commit", text)
