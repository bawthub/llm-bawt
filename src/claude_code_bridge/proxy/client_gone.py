"""Stop working on an answer once the caller has hung up.

Starlette watches for a hang-up only while a ``StreamingResponse`` is being
sent. Until then, and for a whole JSON answer, a handler keeps running for
nobody, and a model keeps generating (and billing) for it: ``while_connected``
covers that part. Once a stream is being sent, Starlette stops sending but never
closes the stream it was reading: ``ClosingStreamingResponse`` does.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, TypeVar

import anyio
from fastapi import Request
from starlette.responses import StreamingResponse

from .errors import anthropic_error

T = TypeVar("T")


async def _hung_up(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def while_connected(request: Request, work: Coroutine[Any, Any, T]) -> T:
    """Run ``work``; cancel it, let it clean up and raise a 499 if the caller leaves.

    Read the request body first: this consumes the rest of the connection's
    messages.
    """
    working = asyncio.ensure_future(work)
    gone = asyncio.ensure_future(_hung_up(request))
    try:
        await asyncio.wait((working, gone), return_when=asyncio.FIRST_COMPLETED)
        if not working.done():
            raise anthropic_error(499, "The caller hung up", error_type="api_error")
        return working.result()
    finally:
        working.cancel()
        gone.cancel()
        await asyncio.wait((working, gone))


class ClosingStreamingResponse(StreamingResponse):
    """Closes its stream, then calls ``close``, however the response ends.

    A caller can leave while a chunk is still being sent. The stream is then
    paused at a ``yield``, so its own cleanup does not run. ``close`` is for an
    upstream that must be released even if the stream was never started.
    """

    def __init__(
        self, *args: Any, close: Callable[[], Awaitable[None]] | None = None, **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._close = close

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    if self._close is not None:
                        await self._close()
