"""Stop working on an answer once the caller has hung up.

Starlette watches for a hang-up only while a ``StreamingResponse`` is being
sent. Until then, and for a whole JSON answer, a handler keeps running for
nobody, and a model keeps generating (and billing) for it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

from fastapi import Request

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
