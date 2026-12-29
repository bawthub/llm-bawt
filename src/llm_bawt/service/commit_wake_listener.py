"""The app's one LISTEN connection for committed work (TASK-2108); see :mod:`..utils.commit_wake`."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..utils.commit_wake import WAKE_CHANNEL, hub_of
from .gate_change_republisher import IDLE_WAIT_SECONDS, RECONNECT_SECONDS, GateChangeWaiter
from ..utils.background_loops import this_loop

#: TASK-4671: the hub's loops all query the database at once. They wait this
#: long, so a new turn is claimed first and a burst of commits is one wake.
HUB_DELAY_SECONDS = 0.15


async def run_commit_wake_listener(service: Any, engine: Any, *, waiter_factory=None) -> str:
    """LISTEN on :data:`WAKE_CHANNEL`; wake the hub and dispatcher on each notify."""
    hub = hub_of(service)
    if hub is None or engine is None or engine.dialect.name != "postgresql":
        return "no PostgreSQL"
    health = this_loop()
    waiter = (waiter_factory or GateChangeWaiter)(engine, channel=WAKE_CHANNEL)
    service._commit_wake_waiter = waiter  # exposed so acceptance can drop the connection
    stop = threading.Event()
    listener = ThreadPoolExecutor(1, thread_name_prefix="commit-wake")

    loop = asyncio.get_running_loop()
    pending: asyncio.TimerHandle | None = None

    def fire_hub() -> None:
        nonlocal pending
        pending = None
        hub.fire()

    def wake_all() -> None:
        nonlocal pending
        service.dispatcher.wake()
        if pending is None:
            pending = loop.call_later(HUB_DELAY_SECONDS, fire_hub)

    try:
        while True:
            try:
                if await asyncio.to_thread(waiter.ensure_listening):
                    wake_all()  # anything committed while nothing listened
                if await asyncio.get_running_loop().run_in_executor(
                        listener, waiter.wait, stop, IDLE_WAIT_SECONDS):
                    wake_all()
                health.succeeded()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - loops run on their backstop meanwhile
                health.failed(exc)
                waiter.close()
                await asyncio.sleep(RECONNECT_SECONDS)
    finally:
        if pending is not None:
            pending.cancel()
        stop.set()
        listener.shutdown(wait=False)
        waiter.close()
