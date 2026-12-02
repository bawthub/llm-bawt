"""App lifespan loop for the chain check (TASK-2700).

Woken by commit-wake: each ended turn stages its check row in its terminal
transaction and notifies, so a pass runs right after the turn commits. The
loop also wakes at the earliest hold expiry. The backstop timer only repairs a
missed notification. A failed pass logs and retries; it never kills the loop.
"""
from __future__ import annotations

import asyncio
import logging

from ..task_chain.checker import ChainChecker
from .dependencies import get_runtime_settings_store
from .ops_receipt_outbox import announce

log = logging.getLogger(__name__)


def build_checker(service) -> ChainChecker | None:
    """The checker for this app, or None without a dispatcher on PostgreSQL."""
    dispatcher = getattr(service, "_inter_bot_dispatcher", None)
    engine = getattr(getattr(dispatcher, "store", None), "engine", None)
    if engine is None or engine.dialect.name != "postgresql":
        return None
    store = get_runtime_settings_store(service.config)

    def settings() -> dict:
        return store.get_scope_settings("global", "*")

    return ChainChecker(engine, dispatcher.store, on_enqueued=announce(dispatcher), settings=settings)


async def run_task_chain_outbox(service, *, idle_seconds: float = 30.0) -> None:
    from .commit_wake import backstop, subscribe, wait_for_wake

    checker = None
    wake = subscribe(service)
    interval = backstop(service, idle_seconds)
    while True:
        wait = interval
        try:
            checker = checker or build_checker(service)
            if checker is None:
                log.info("chain check disabled: no dispatcher or no PostgreSQL")
                return
            await asyncio.to_thread(checker.run_pass)
            deadline = await asyncio.to_thread(checker.next_deadline_seconds)
            if deadline is not None:
                wait = min(interval, deadline + 1.0)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("chain check pass failed; retrying")
        await wait_for_wake(wake, wait)


__all__ = ["build_checker", "run_task_chain_outbox"]
