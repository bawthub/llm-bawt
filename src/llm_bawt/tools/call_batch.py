"""Running one model response's tool calls (TASK-3483).

Calls that only read run side by side, like Claude Code's concurrency-safe
tools; anything that writes keeps the model's order. Every call logs one info
line with its duration, result size and status.
"""
from __future__ import annotations

import contextvars
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Sequence

from .parser import tool_result_is_error

logger = logging.getLogger(__name__)

#: Claude Code's limit for concurrent tool calls from one response.
MAX_PARALLEL_TOOL_CALLS = 10


def can_run_in_parallel(executor, names: Sequence[str]) -> bool:
    """True when there are several calls and every one is a read."""
    is_read_only = getattr(executor, "is_read_only", None)
    return len(names) > 1 and is_read_only is not None and all(is_read_only(n) for n in names)


def timed_call(name: str, run: Callable[[], str]) -> str:
    """Run one call and log its name, duration, result size and status."""
    started = time.monotonic()
    result = run()
    elapsed_ms = int((time.monotonic() - started) * 1000)
    logger.info(
        "🔧 tool %s %dms %d chars %s", name, elapsed_ms, len(result or ""),
        "error" if tool_result_is_error(result or "") else "ok",
    )
    return result


def run_parallel(calls: Sequence[tuple[str, Callable[[], str]]]) -> list[str]:
    """Run ``(name, fn)`` calls concurrently; results keep the input order.

    Each call runs in a copy of the caller's context, so per-turn context
    (usage, identity) is visible to it.
    """
    if not calls:
        return []
    workers = min(len(calls), MAX_PARALLEL_TOOL_CALLS)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tool-call") as pool:
        futures = [
            pool.submit(contextvars.copy_context().run, timed_call, name, fn)
            for name, fn in calls
        ]
        return [future.result() for future in futures]
