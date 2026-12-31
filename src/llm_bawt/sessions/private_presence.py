"""Which open pages are in a private conversation, so leaving it ends it.

A page says it is in the conversation, that it went elsewhere in the app, or
that it is closing. Only the server can act after a page is gone, and a closing
page may just be reloading, so its place is held for ``RELOAD_SECONDS``: the
reloaded page says it is in, or the conversation ends. With no page left in it,
it ends at once.

Someone opening its address first looks: that never ends it on the spot, since
a page the server lost track of may still be in it, but starts the same wait.

App memory only, like the messages themselves (``PrivateHistoryStore``), whose
idle limit still covers a page that died without saying anything.
"""

from __future__ import annotations

import asyncio
import logging
import time
from math import inf
from typing import Awaitable, Callable, Literal, Mapping

logger = logging.getLogger(__name__)

#: How long a closing page's place is kept for its reload.
RELOAD_SECONDS = 30.0

PageState = Literal["open", "left", "closing", "look"]
End = Callable[[], Awaitable[None]]


class ConversationEnded(Exception):
    """It is being deleted, or already was: nobody can join it."""


class PrivatePresence:
    """Use from the app's event loop only."""

    def __init__(self, reload_seconds: float = RELOAD_SECONDS):
        self._reload = reload_seconds
        #: session -> page -> (number of its last word, when its place lapses).
        #: ``inf`` while open, 0 once it left: kept so a late "open" can't undo it.
        self._pages: dict[str, dict[str, tuple[int, float]]] = {}
        self._waits: dict[str, asyncio.Task] = {}
        self._ended: set[str] = set()

    async def note(
        self, session_id: str, page: str, state: PageState, end: End, *, seq: int = 0,
        others: Mapping[str, int] | None = None,
    ) -> bool:
        """Record what a page said. True when that ended the conversation.

        ``seq`` orders one page's words, which can arrive out of order.
        ``others``: pages the leaving one sees still in it, each with the number
        it had on coming in. One the server hasn't heard from since is open."""
        if session_id in self._ended:
            raise ConversationEnded(session_id)
        for other, came_in in (others or {}).items():
            known = self._pages.setdefault(session_id, {})
            if other != page and (other not in known or known[other][0] < came_in):
                known[other] = (came_in, inf)
        pages, now = self._pages.setdefault(session_id, {}), time.monotonic()
        if page in pages and seq < pages[page][0]:
            return False
        if state == "open":
            pages[page] = (seq, inf)
        elif state == "closing":
            pages[page] = (seq, now + self._reload)
        elif state == "left":
            pages[page] = (seq, 0.0)
        elif self._lapse(session_id) <= now:
            pages[page] = (seq, now + self._reload)
        return await self._end_if_empty(session_id, end)

    def is_open(self, session_id: str) -> bool:
        return self._lapse(session_id) == inf

    def ending(self, session_id: str) -> None:
        """Its deletion starts now. Call before the first await of deleting it."""
        self._ended.add(session_id)
        self._pages.pop(session_id, None)
        wait = self._waits.pop(session_id, None)
        if wait is not None:
            wait.cancel()

    def not_ended(self, session_id: str) -> None:
        """Deleting it failed, so it can be tried again."""
        self._ended.discard(session_id)

    def _lapse(self, session_id: str) -> float:
        return max((at for _, at in self._pages.get(session_id, {}).values()), default=0.0)

    async def _end_if_empty(self, session_id: str, end: End) -> bool:
        lapse = self._lapse(session_id)
        if lapse == inf:
            return False
        left = lapse - time.monotonic()
        if left > 0:
            if session_id not in self._waits:
                self._waits[session_id] = asyncio.create_task(self._wait(session_id, left, end))
            return False
        await end()
        return True

    async def _wait(self, session_id: str, seconds: float, end: End) -> None:
        await asyncio.sleep(seconds)
        self._waits.pop(session_id, None)
        try:
            # Waits again if a page began closing since.
            await self._end_if_empty(session_id, end)
        except Exception:  # noqa: BLE001 - the idle limit still drops its messages
            logger.warning("Private session %s not ended after its page closed", session_id, exc_info=True)


PRIVATE_PRESENCE = PrivatePresence()
