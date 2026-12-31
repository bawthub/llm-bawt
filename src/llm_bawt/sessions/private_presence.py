"""Which open pages are in a private conversation, so leaving it ends it.

A page says it is in the conversation, that it went elsewhere in the app, or
that it is closing. Only the server can act after a page is gone, and a closing
page may just be reloading, so its place is held for ``RELOAD_SECONDS``: the
reloaded page says it is in, or the conversation ends. With no page left in it,
it ends at once.

App memory only, like the messages themselves (``PrivateHistoryStore``), whose
idle limit still covers a page that died without saying anything.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Awaitable, Callable, Literal

logger = logging.getLogger(__name__)

#: How long a closing page's place is kept for its reload.
RELOAD_SECONDS = 30.0

PageState = Literal["open", "left", "closing"]
End = Callable[[], Awaitable[None]]


class PrivatePresence:
    """Use from the app's event loop only."""

    def __init__(self, reload_seconds: float = RELOAD_SECONDS):
        self._reload = reload_seconds
        #: session -> page -> when its place lapses; ``None`` while it is open.
        self._pages: dict[str, dict[str, float | None]] = {}
        self._waits: dict[str, asyncio.Task] = {}

    async def note(self, session_id: str, page: str, state: PageState, end: End) -> bool:
        """Record what a page said. True when that ended the conversation."""
        pages = self._pages.setdefault(session_id, {})
        if state == "open":
            pages[page] = None
            return False
        if state == "closing":
            pages[page] = time.monotonic() + self._reload
        else:
            pages.pop(page, None)
        return await self._end_if_empty(session_id, end)

    def forget(self, session_id: str) -> None:
        """The conversation ended."""
        self._pages.pop(session_id, None)
        wait = self._waits.pop(session_id, None)
        if wait is not None and wait is not asyncio.current_task():
            wait.cancel()

    async def _end_if_empty(self, session_id: str, end: End) -> bool:
        places = list(self._pages.get(session_id, {}).values())
        if None in places:
            return False
        left = max((at for at in places if at is not None), default=0.0) - time.monotonic()
        if left > 0:
            if session_id not in self._waits:
                self._waits[session_id] = asyncio.create_task(self._wait(session_id, left, end))
            return False
        self.forget(session_id)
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
