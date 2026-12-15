"""Run a synchronous body off the calling event loop (TASK-3313).

``@off_loop`` turns a plain ``def`` into an awaitable that runs in the default
thread pool, so sync SQLAlchemy work under an ``async`` API never blocks the
shared app or MCP loop. ``asyncio.to_thread`` copies the caller's context, so
request-scoped context variables (bot access, invocation) still apply.
"""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Awaitable, Callable
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def off_loop(fn: Callable[P, R]) -> Callable[P, Awaitable[R]]:
    @functools.wraps(fn)
    async def run(*args: P.args, **kwargs: P.kwargs) -> R:
        return await asyncio.to_thread(fn, *args, **kwargs)

    return run
