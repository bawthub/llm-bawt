"""Cut a started upstream stream that has gone silent.

The HTTP client's read timeout (600 s) also covers the wait for the first
byte, so it has to stay long. Once a stream has started, long silence means a
dead upstream, and waiting it out leaves the turn hanging.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import TypeVar

T = TypeVar("T")


class UpstreamStreamIdle(Exception):
    """A started upstream stream sent nothing for the whole idle limit."""

    def __init__(self, limit_s: float) -> None:
        super().__init__(f"the provider stopped sending for {limit_s:.0f}s")
        self.limit_s = limit_s


async def cut_when_idle(source: AsyncIterator[T], limit_s: float | None) -> AsyncIterator[T]:
    """Relay ``source``; raise :class:`UpstreamStreamIdle` after ``limit_s`` of silence."""
    items = aiter(source)
    while True:
        try:
            item = await asyncio.wait_for(anext(items), limit_s)
        except StopAsyncIteration:
            return
        except TimeoutError:
            raise UpstreamStreamIdle(limit_s) from None
        yield item
