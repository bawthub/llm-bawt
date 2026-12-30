"""What the Narrators of one chat told so far (TASK-4864).

Each message on a call gets its own Narrator, often several in one turn of the bot. This is
what they share: what was said, and how much of the running answer the user has heard. What
the bot wrote while they were talking, or what they talked over, is still to be told.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .core import HEARD_CUES, QUIET

#: A turn this close to a Narrator's start is the one its message began, so none of it is old.
SAME_START_SEC = 10.0
#: The most of an answer that is still told once they missed it.
MAX_UNTOLD = 4000
MAX_ANSWERS = 50


@dataclass
class ChatMemory:
    lines: list[tuple[float, str]] = field(default_factory=list)  # when, by the event loop's clock
    answers: list[tuple[float, str, str]] = field(default_factory=list)  # when, the line, the part of the reply it told
    started: float = 0.0  # when the latest Narrator did, by the wall clock
    started_at: float = 0.0  # and by the event loop's
    _turn: str = ""
    _begin: int = 0  # where in this turn's answer the first Narrator came in

    def forget_unheard(self, heard: str | None) -> None:
        """Leave out what the latest Narrator said but they talked over. ``heard`` is what is saved
        of it; nothing saved proves nothing."""
        if heard is None:
            return
        words = _words(heard)
        self.lines[:] = [(at, line) for at, line in self.lines
                         if at < self.started_at or line in HEARD_CUES or _was_heard(line, words)]
        self.answers[:] = [(at, line, part) for at, line, part in self.answers
                           if at < self.started_at or line == QUIET or _was_heard(line, words)]

    def split(self, turn: str, began: float, written: str) -> tuple[str, str]:
        """What they know of the running answer, and what is still to be told."""
        del self.answers[:-MAX_ANSWERS]
        if turn != self._turn:
            self._turn = turn
            self._begin = 0 if abs(began - self.started) <= SAME_START_SEC else len(written)
        parts = (part.strip() for _, _, part in self.answers)
        known = max([self._begin, *(at + len(part) for part in parts if part and (at := written.rfind(part)) >= 0)])
        return written[:known], written[known:][-MAX_UNTOLD:]


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def _was_heard(line: str, heard: str) -> bool:
    """The first half of it at least: that has the point."""
    words = _words(line).split()
    return " ".join(words[:(len(words) + 1) // 2]) in heard
