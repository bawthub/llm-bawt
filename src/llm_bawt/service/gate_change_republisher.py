"""Re-announce waiting deliveries when a system gate changes (TASK-1676).

A queued message's label says why it waits (:mod:`.delivery_wait_reason`).
That reason changes without the row changing: a quiesce or freeze opens or
is released (often in the ops process, not this one), or its lease lapses.
This loop hears every open and release on ``LISTEN system_gate_changed``
(:func:`.turn_gates.notify_gate_change`) and arms a one-shot timer for the
earliest live gate's expiry. On either, it republishes the lifecycle event of
every QUEUED row a chat shows, so each tab relabels through the normal live
event path, and wakes the dispatcher so a released head is claimed at once
rather than at the next recovery pass.

It LISTENs before it reads any gate state, and republishes once on every
(re)connect, so no change is lost to a race or a dropped connection. Between
gate changes it does no work: with no live gate the listener just waits on the
socket (:data:`IDLE_WAIT_SECONDS` only bounds the wait). Any failure is logged;
the next change, timer or reconnect retries.
"""

from __future__ import annotations

import asyncio
import logging
import select
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text as sa_text

from ..ops.reconciler import JobCreatedWaiter
from .delivery_wait_reason import is_waiting
from ..delivery.turn_gates import GATE_CHANGED_CHANNEL

log = logging.getLogger(__name__)

IDLE_WAIT_SECONDS = 600.0
RECONNECT_SECONDS = 5.0
EXPIRY_SLACK_SECONDS = 0.5
REPUBLISH_BATCH = 500

_WAITING = (
    "SELECT id, ordinal FROM inter_bot_deliveries"
    " WHERE status='QUEUED'"
    " AND (CAST(:bot AS text) IS NULL OR target_bot_id=:bot)"
    " AND ordinal > :after ORDER BY ordinal LIMIT :limit"
)
_NEXT_EXPIRY = "SELECT min(expires_at) FROM system_gates WHERE released_at IS NULL AND expires_at > now()"


def next_expiry_wait(engine, *, now: datetime | None = None) -> float | None:
    """Seconds until the earliest live gate lapses (plus slack), else None."""
    with engine.connect() as conn:
        expires = conn.execute(sa_text(_NEXT_EXPIRY)).scalar_one_or_none()
    if expires is None:
        return None
    now = now or datetime.now(timezone.utc)
    return max(0.0, (expires - now).total_seconds()) + EXPIRY_SLACK_SECONDS


def republish_waiting(dispatcher: Any, bot_id: str | None = None) -> int:
    """Announce the lifecycle of every QUEUED row a chat shows again and wake the dispatcher.

    With ``bot_id``, only that bot's rows: a live call started or stopped holding them.
    """
    store = dispatcher.store
    announced, after = 0, -1
    while True:  # keyset pages, so every waiting row relabels (review r1 B2)
        with store.engine.connect() as conn:
            page = conn.execute(sa_text(_WAITING), {"after": after, "limit": REPUBLISH_BATCH, "bot": bot_id}).all()
        for delivery_id, ordinal in page:
            after = ordinal
            record = store.get(delivery_id)
            if record is not None and is_waiting(record):
                dispatcher.announce_lifecycle(record)
                announced += 1
        if len(page) < REPUBLISH_BATCH:
            break
    dispatcher.wake()
    return announced


class GateChangeWaiter(JobCreatedWaiter):
    """The job-created waiter on ``system_gate_changed``, connectable up front.

    The loop must be LISTENing before it reads gate state, or a change that
    commits between the read and the LISTEN is never heard (review r1 B1).
    """

    def ensure_listening(self) -> bool:
        """LISTEN if not already; True when this call (re)connected."""
        if self._conn is not None:
            return False
        self._conn = self._connect()
        return True

    def wait(self, stop: threading.Event, timeout: float) -> bool:
        """Like the base wait, but a broken listener raises at once (review r2 B1).

        The base wait logs and sleeps out the rest of ``timeout`` on a listener
        failure; here that could be a whole gate lease with nothing listening.
        The loop instead closes, reconnects after :data:`RECONNECT_SECONDS`
        and republishes, since a change in the outage was not heard.
        """
        deadline = time.monotonic() + timeout
        if self._drain():
            return True
        while not stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            ready, _, _ = select.select([self._conn], [], [], min(self.SLICE_SECONDS, remaining))
            if ready and self._drain():
                return True
        return False


async def run_gate_change_republisher(service: Any, *, waiter_factory=GateChangeWaiter) -> str:
    """The app loop: LISTEN, read the next expiry, wait for a change or it, republish.

    Every (re)connect republishes once, since a change made while nothing
    listened was not heard. A failed connect retries after
    :data:`RECONNECT_SECONDS`.
    """
    from ..utils.background_loops import this_loop

    health = this_loop()
    dispatcher = service.dispatcher
    engine = dispatcher.store.engine
    if engine is None or engine.dialect.name != "postgresql":
        return "no PostgreSQL"
    waiter = waiter_factory(engine, channel=GATE_CHANGED_CHANNEL)
    stop = threading.Event()
    listener = ThreadPoolExecutor(1, thread_name_prefix="gate-change")
    try:
        while True:
            try:
                fresh = await asyncio.to_thread(waiter.ensure_listening)
            except Exception as exc:  # noqa: BLE001 - retried; nothing is lost while republish-on-connect holds
                health.failed(exc)
                waiter.close()
                await asyncio.sleep(RECONNECT_SECONDS)
                continue
            try:
                deadline = await asyncio.to_thread(next_expiry_wait, engine)
                health.succeeded()
            except Exception as exc:  # noqa: BLE001 - a failed read waits for the next notify
                health.failed(exc)
                deadline = None
            if fresh:
                await _republish(dispatcher)
            try:
                woke = await asyncio.get_running_loop().run_in_executor(
                    listener, waiter.wait, stop, deadline if deadline is not None else IDLE_WAIT_SECONDS)
            except Exception as exc:  # noqa: BLE001 - reconnect now; the reconnect republishes
                health.failed(exc)
                waiter.close()
                await asyncio.sleep(RECONNECT_SECONDS)
                continue
            if woke or deadline is not None:
                await _republish(dispatcher)
    finally:
        stop.set()
        listener.shutdown(wait=False)
        waiter.close()


async def _republish(dispatcher: Any) -> None:
    # TASK-2109: a gate opened, released or lapsed (queue holds are gates), so
    # the state watcher re-reads the queue-hold fingerprint.
    from .state_events import watcher_of

    watcher = watcher_of(dispatcher.service)
    if watcher is not None:
        watcher.nudge()
    try:
        await asyncio.to_thread(republish_waiting, dispatcher)
    except Exception:  # noqa: BLE001 - the next change retries
        log.warning("could not republish waiting chat deliveries", exc_info=True)
