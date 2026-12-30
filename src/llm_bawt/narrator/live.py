"""Narrator on a live call: the running turn goes in, lines to say come out (TASK-4751).

:mod:`.core` decides when to speak and what it is told. This gives it the real
clock and asks the model on a worker thread, so a slow answer never holds the turn.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable, Iterable

from .core import QUIET, REPLY, Ask, Narrator
from .events import Event, TextDelta, TurnEnded

log = logging.getLogger(__name__)

TICK_SEC = 0.05
#: A model that takes longer than this over a line is treated as failed.
ANSWER_SEC = 6.0
#: Failed calls since the last told part after which a finished reply is said as it was written.
GIVE_UP_AFTER = 2

Stream = Callable[[list[dict[str, str]]], Iterable[str]]


class LiveNarration:
    """One turn. ``say`` gets each line, in order, as soon as it may be spoken, and how
    many characters of the reply are told with it. The line is empty when those
    needed no words of their own."""

    def __init__(self, stream: Stream, say: Callable[[str, int], None], *, narrator: Narrator | None = None) -> None:
        self._stream = stream
        self._say = say
        self._narrator = narrator or Narrator()
        self._loop = asyncio.get_running_loop()
        self._news = asyncio.Event()
        self._over = False
        self._failures = 0
        self._handed = 0  # characters of the reply that are not in this message's own stream
        self._position: int | None = None  # how far into the turn's text it is, in UTF-16 units

    def hand_over(self, untold: str, position: int) -> None:
        """What the bot wrote earlier in this turn that nobody told the user."""
        self._position = position
        if untold:
            self._handed += len(untold)
            self.feed(TextDelta(untold, earlier=True))

    def before_joining(self, start: int, text: str) -> None:
        """What it writes between the user's words and its taking them; it is in nobody else's stream."""
        raw = text.encode("utf-16-le", "surrogatepass")
        end = start + len(raw) // 2
        if self._position is not None and end > self._position:
            self.hand_over(raw[max(0, self._position - start) * 2:].decode("utf-16-le", "ignore"), end)

    def _told(self) -> int:
        return max(0, self._narrator.told - self._handed)

    def feed(self, event: Event) -> None:
        self._over = isinstance(event, TurnEnded)
        self._narrator.feed(event, self._loop.time())
        self._news.set()

    async def run(self) -> None:
        """Until the turn is over and all of its reply has been told."""
        while not (self._over and self._narrator.finished):
            ask = self._narrator.poll(self._loop.time())
            if ask is not None:
                await self._answer(ask)
                continue
            self._news.clear()
            try:
                await asyncio.wait_for(self._news.wait(), TICK_SEC)
            except TimeoutError:
                pass

    async def _answer(self, ask: Ask) -> None:
        narrator = self._narrator
        try:
            line = narrator.words("" if ask.line is not None else await self._ask_model(ask))
            if line is None:
                raise ValueError("no words for a part of the reply")
        except Exception as error:  # noqa: BLE001 - the call goes on without this line
            log.warning("Narrator's model gave no line: %s", type(error).__name__)
            narrator.failed(self._loop.time())
            self._failures += 1
            if self._over and self._failures >= GIVE_UP_AFTER and (rest := narrator.rest()):
                self._say(rest, self._told())
            return
        if ask.line is None and ask.kind == REPLY:
            self._failures = 0
        now = self._loop.time()
        if line != QUIET and not narrator.wanted(now):
            narrator.drop()
            return
        narrator.spoke(line, now)
        self._say("" if line == QUIET else line, self._told())

    async def _ask_model(self, ask: Ask) -> str:
        """The whole line."""
        enough = threading.Event()

        def read() -> str:
            text = ""
            for piece in self._stream(ask.messages):
                if enough.is_set():
                    break
                text += piece
            return text.strip()

        try:
            async with asyncio.timeout(ANSWER_SEC):
                return await asyncio.to_thread(read)
        finally:
            enough.set()
