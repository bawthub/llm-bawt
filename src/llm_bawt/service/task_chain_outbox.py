"""App lifespan loop for the chain check (TASK-2700).

Woken by commit-wake: each ended turn stages its check row in its terminal
transaction and notifies, so a pass runs right after the turn commits. The
loop also wakes at the earliest hold expiry. The backstop timer only repairs a
missed notification. A failed pass logs and retries; it never kills the loop.
"""
from __future__ import annotations

import asyncio
import logging
import time

from ..delivery.notice import announcer
from ..task_chain.checker import ChainChecker
from .dependencies import get_runtime_settings_store

log = logging.getLogger(__name__)

#: Every delivery, job and approval event wakes this loop; one pass serves all
#: that arrive within this long.
COMBINE_SECONDS = 3.0


def build_checker(service) -> ChainChecker | None:
    """The checker for this app, or None without a dispatcher on PostgreSQL."""
    dispatcher = getattr(service, "_inter_bot_dispatcher", None)
    engine = getattr(getattr(dispatcher, "store", None), "engine", None)
    if engine is None or engine.dialect.name != "postgresql":
        return None
    store = get_runtime_settings_store(service.config)

    def settings() -> dict:
        return store.get_scope_settings("global", "*")

    return ChainChecker(engine, dispatcher.store, on_enqueued=announcer(dispatcher), settings=settings)


async def run_task_chain_outbox(service, *, idle_seconds: float = 30.0) -> str:
    from .commit_wake import backstop, subscribe, wait_for_wake
    from .runtime_health import this_loop

    health = this_loop()

    checker = None
    wake = subscribe(service)
    interval = backstop(service, idle_seconds)
    breaks_checked: float | None = None
    while True:
        wait = interval
        recheck = breaks_checked is None or time.monotonic() - breaks_checked >= interval
        try:
            checker = checker or build_checker(service)
            if checker is None:
                return "no dispatcher or no PostgreSQL"
            await asyncio.to_thread(checker.run_pass, recheck_breaks=recheck)
            if recheck:
                breaks_checked = time.monotonic()
            deadline = await asyncio.to_thread(checker.next_deadline_seconds)
            if deadline is not None:
                wait = min(interval, deadline + 1.0)
            health.succeeded()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            health.failed(exc)
        if await wait_for_wake(wake, wait):
            await asyncio.sleep(COMBINE_SECONDS)
            wake.clear()  # the pass about to run covers these too


__all__ = ["build_checker", "run_task_chain_outbox"]
