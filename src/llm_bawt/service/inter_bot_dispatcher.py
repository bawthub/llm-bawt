"""Application-owned dispatcher for durable inter-bot deliveries."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any

import httpx

from ..inspection_admission import INSPECTION_QUEUE_FIELD
from ..inter_bot_auto_delivery import unclaim
from ..inter_bot_delivery import DeliveryRecord, InterBotDeliveryStore
from ..inter_bot_delivery_retry import fail_claim_with_restart_retry
from ..inter_bot_delivery_user import resolve_delivery_user
from ..steer_capabilities import INBOX_NEXT, bot_steer_caps
from .dispatcher_leadership import (
    PROBE_TIMEOUT_SECONDS,
    SESSION_GONE_ERRORS,
    close_quietly,
    probe_within,
)
from .inter_bot_delivery_log import log_delivery_event
from .inter_bot_dispatcher_recovery import StartupCheck, StartupRecoveryRunner
from .inter_bot_dispatcher_steer import (
    APP_RUN_NOT_READY,
    BRIDGE_RUN_NOT_READY,
    DEFINITIVE_NOT_ACCEPTED,
    NOT_READY_BOUND,
    OPEN_TURN_STATUSES,
    SteerGeneration,
)
from .model_failure import failure_in
from .owned_thread import run_in_thread
from .run_stream_retention import shorten_settled_runs
from .schemas import ChatCompletionRequest
from .turn_logs import DeliveryTargetBusy


def is_execution_frame(chunk: Any) -> bool:
    """TASK-2480: does this SSE chunk prove the model is executing the turn?

    Only a completion delta carrying output (text, reasoning or a tool call)
    counts. SSE comments (the early ``: connected`` keepalive), service
    warnings (an in-band setup failure), role-only deltas, bare stop frames
    and ``[DONE]`` do not.
    """
    import json

    if not isinstance(chunk, str):
        return False
    for line in chunk.splitlines():
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if not body or body == "[DONE]":
            continue
        try:
            event = json.loads(body)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("object") != "chat.completion.chunk":
            continue
        for choice in event.get("choices") or []:
            delta = (choice or {}).get("delta") or {}
            if any(value for key, value in delta.items() if key != "role"):
                return True
    return False

logger = logging.getLogger(__name__)

#: TASK-1308: shortest wait before a pass for a just-due retry.
MIN_DEADLINE_WAIT_S = 0.05


def next_wait_seconds(due, db_now, elapsed: float, interval: float) -> float:
    """Seconds to wait for the next pass: until ``due`` (both DB-clock times,
    less the time already spent asking), floored and capped at ``interval``."""
    if due is None:
        return interval
    remaining = (due - db_now).total_seconds() - elapsed
    return min(interval, max(MIN_DEADLINE_WAIT_S, remaining))

# TASK-2191: a delivery in one of these no longer needs its run streams for
# reattach or recovery (see run_stream_retention).
SETTLED_DELIVERY_STATUSES = frozenset({"DELIVERED", "FAILED", "CANCELLED"})


def _queued_steer_attachments(payload: dict) -> list[str] | None:
    from .ordinary_turn_queue import payload_steer_attachment_ids

    return payload_steer_attachment_ids(payload) or None


def delivery_run_request_ids(delivery_id: str) -> list[str]:
    """The deterministic bridge run ids a delivery can use (first run and recovery)."""
    base = f"req_delivery_{delivery_id.removeprefix('delivery-')}"
    return [base, f"{base}_recovery_1"]


class InterBotDeliveryDispatcher:
    """Drain one FIFO callback per target through the normal chat path.

    The event is the fast path (enqueue and terminal turn transitions call
    ``wake``); the timed sweep is only restart/missed-signal recovery.
    """

    # TASK-1234: bound on waiting for the stream worker to finalize the turn
    # row after the drain ends. The claim heartbeat keeps the lease meanwhile.
    FINALIZE_WAIT_SECONDS = 30.0
    FINALIZE_POLL_SECONDS = 0.05
    # A fallback turn refused at admission is deferred, never spun at delay 0.
    TARGET_BUSY_REQUEUE_SECONDS = 1.0
    # TASK-1286: how long stop() waits for detached workers to prove they
    # exited. One bridge XREAD block is 2s; server.sh allows the process 8s.
    DETACH_CONFIRM_SECONDS = 3.0
    # TASK-1311: the leadership session is probed at most this often, on the
    # sweep that follows. With the 15s sweep cadence a dead session is seen
    # within about 30s of the next pass; acquisition then retries every
    # LEADERSHIP_RETRY_SECONDS, so leadership is back within that of
    # PostgreSQL returning.
    LOCK_PROBE_INTERVAL_SECONDS = 15.0
    LOCK_PROBE_TIMEOUT_SECONDS = PROBE_TIMEOUT_SECONDS
    # Passive wait between acquisition attempts (lock held elsewhere, or
    # PostgreSQL unreachable). Never a hot loop.
    LEADERSHIP_RETRY_SECONDS = 5.0
    # stop() waits this long for the unlock; a hung socket must not hold the
    # process past server.sh's budget.
    RELEASE_TIMEOUT_SECONDS = 2.0

    def __init__(
        self, service: Any, *, recovery_interval_seconds: float = 15.0,
        leadership_retry_delay_seconds: float = 1.0,
        startup_recovery: StartupCheck | None = None,
    ):
        self.service = service
        self.store = InterBotDeliveryStore(service.config)
        from .leader_side_pumps import LeaderSidePumps
        self.side_pumps = LeaderSidePumps.build(service, self.store)
        # Public handle for Talk webhook registration; side_pumps owns it.
        self.talk_replies = self.side_pumps.talk_replies
        self.recovery_interval_seconds = max(1.0, recovery_interval_seconds)
        self.leadership_retry_delay_seconds = max(0.0, leadership_retry_delay_seconds)
        self._wake_event = asyncio.Event()
        # TASK-1232: the startup recovery check, once per process, never on a
        # timer. Its end wakes the loop: a settled turn frees its target.
        self._recovery = (
            StartupRecoveryRunner(
                startup_recovery, on_done=self._wake_event.set,
                is_leader=lambda: self.is_leader,
            )
            if startup_recovery is not None else None
        )
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._leader_task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._target_tasks: dict[str, asyncio.Task] = {}
        self._dispatch_tasks: set[asyncio.Task] = set()
        # TASK-3736: the claim each dispatch task runs, so stop() can release one
        # cancelled before its turn had a worker, even before its first step.
        self._dispatch_records: dict[asyncio.Task, DeliveryRecord] = {}
        # Turns claimed by a drain that was cancelled before their task existed.
        self._undispatched_turns: set[str] = set()
        # Turns whose acceptance write could not be undone; they keep their lease.
        self._unsettled_accepts: set[str] = set()
        self._announce_tasks: set[asyncio.Task] = set()
        self.claim_owner = f"dispatcher-{uuid.uuid4().hex}"
        self._dispatcher_lock = None
        self._lock_probed_at: float | None = None
        self._subscriber_gap_logged = False

    @property
    def is_leader(self) -> bool:
        """Whether this process holds the dispatcher leadership lock now."""
        return self._dispatcher_lock is not None

    async def _acquire_leadership(self) -> bool | None:
        """One acquisition attempt, off the loop.

        True: acquired. False: another process holds the lock (passive).
        None: PostgreSQL unreachable (down or restarting); the caller retries
        on the passive cadence, so a DB outage never becomes a hot loop.
        """
        try:
            self._dispatcher_lock = await asyncio.to_thread(self.store.acquire_dispatcher_lock)
        except SESSION_GONE_ERRORS as exc:
            logger.warning(
                "inter-bot dispatcher cannot reach PostgreSQL for leadership (%s); "
                "retrying in %.0fs", type(exc).__name__, self.LEADERSHIP_RETRY_SECONDS,
            )
            return None
        if self._dispatcher_lock is None:
            return False
        self._lock_probed_at = asyncio.get_running_loop().time()
        return True

    async def _leadership_confirmed(self) -> bool:
        """Whether the lock session still answers; drops leadership when it doesn't.

        Probed at most every LOCK_PROBE_INTERVAL_SECONDS, off the loop and
        bounded (TASK-1311). A lost session is logged once; ``run()`` then
        returns so the leadership loop re-enters acquisition. In-flight
        dispatch tasks are left alone: their claims are fenced by
        ``claim_owner`` + lease, not by this lock.
        """
        conn = self._dispatcher_lock
        if conn is None:
            return False
        loop = asyncio.get_running_loop()
        probed_at = getattr(self, "_lock_probed_at", None)
        if probed_at is not None and loop.time() - probed_at < self.LOCK_PROBE_INTERVAL_SECONDS:
            return True
        alive = await probe_within(
            lambda: self.store.probe_dispatcher_lock(conn),
            timeout=self.LOCK_PROBE_TIMEOUT_SECONDS,
            abandon=lambda: close_quietly(conn),
        )
        self._lock_probed_at = loop.time()
        if alive:
            return True
        if self._dispatcher_lock is conn:
            self._dispatcher_lock = None
        logger.error(
            "inter-bot dispatcher lost its leadership lock session; claiming no new "
            "work until it is re-acquired"
        )
        return False

    def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        if self._leader_task is None or self._leader_task.done():
            self._leader_task = asyncio.create_task(
                self._leadership_loop(), name="inter-bot-delivery-leadership"
            )

    async def _leadership_loop(self) -> None:
        passive_logged = False
        while not self._stop_event.is_set():
            if self._dispatcher_lock is None:
                acquired = await self._acquire_leadership()
                if acquired is not True:
                    if acquired is False and not passive_logged:
                        logger.info(
                            "inter-bot dispatcher is passive; another process owns the lock"
                        )
                        passive_logged = True
                    try:
                        await asyncio.wait_for(
                            self._stop_event.wait(), timeout=self.LEADERSHIP_RETRY_SECONDS
                        )
                    except asyncio.TimeoutError:
                        pass
                    continue
                passive_logged = False
                logger.info("inter-bot dispatcher acquired singleton leadership")
                recovery = getattr(self, "_recovery", None)
                if recovery is not None:
                    # TASK-1311: a new leadership term starts like a startup.
                    recovery.rearm()
            if self._task is None or self._task.done():
                self._task = asyncio.create_task(
                    self.run(), name="inter-bot-delivery-dispatcher"
                )
            try:
                await self._task
            except Exception:
                # An unhandled crash in run() must not kill leadership forever:
                # before this guard, one transient DB error here left QUEUED
                # deliveries with no consumer until the next app restart.
                logger.exception(
                    "inter-bot dispatcher loop crashed; restarting under leadership"
                )
            if self._stop_event.is_set():
                break
            if self._dispatcher_lock is None:
                # TASK-1311: run() returned because the lock session died.
                # Acquisition retries on the passive cadence; no sleep here.
                logger.warning("inter-bot dispatcher leadership lost; re-entering acquisition")
                continue
            logger.warning("inter-bot dispatcher loop exited; restarting under leadership")
            await asyncio.sleep(self.leadership_retry_delay_seconds)

    async def stop(self) -> None:
        from .turn_execution import turn_executions

        self._stop_event.set()
        self._wake_event.set()
        # TASK-1286: let go of every streaming agent run before cancelling the
        # tasks that drive them. Detached workers exit without a terminal write,
        # which lets the interpreter exit and lets a confirmed-stopped claim go
        # to the next process now instead of after its lease. No await between
        # here and the cancels below, so no new worker can start in between.
        detached = turn_executions.detach_agents()
        side_pumps = getattr(self, "side_pumps", None)
        tasks = [
            task for task in (*self._target_tasks.values(), *self._dispatch_tasks,
                              *(side_pumps.running_tasks() if side_pumps is not None else ()))
            if task is not None and not task.done()
        ]
        dispatching = dict(self._dispatch_records)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        unlaunched = {
            record.turn_id for task, record in dispatching.items()
            if task.cancelled() and record.turn_id
            and turn_executions.get(record.turn_id) is None
            and record.turn_id not in self._unsettled_accepts
        } | self._undispatched_turns
        if side_pumps is not None:
            await side_pumps.stop()
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)
        if self._leader_task:
            await asyncio.gather(self._leader_task, return_exceptions=True)
        recovery = getattr(self, "_recovery", None)
        if recovery is not None:
            # Leader-only work: stop it before the lock is released.
            await recovery.stop()
        await self._release_detached_claims(detached, unlaunched)
        await self._release_leadership()

    async def _release_leadership(self) -> None:
        """Unlock off the loop, bounded. A dead session only logs (TASK-1311)."""
        conn, self._dispatcher_lock = self._dispatcher_lock, None
        if conn is None:
            return
        try:
            await asyncio.wait_for(
                asyncio.shield(asyncio.to_thread(self.store.release_dispatcher_lock, conn)),
                timeout=self.RELEASE_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "leadership lock release still pending after %.0fs; the lock ends with "
                "this process's session", self.RELEASE_TIMEOUT_SECONDS,
            )

    async def _release_detached_claims(self, detached: list, unlaunched: set[str]) -> None:
        """Expire our claims whose detached worker has provably exited (TASK-1286).

        Bounded by DETACH_CONFIRM_SECONDS. Each execution's own exit proof is
        polled; no worker future is cancelled or timed out, so a timeout can
        never pass for completion (I1). A claim whose worker didn't confirm
        keeps its lease, which is the pre-TASK-1286 fallback.

        ``unlaunched`` turns were cancelled during setup and their tasks have
        ended, so they have no execution to confirm (TASK-3736).
        """
        unlaunched = unlaunched - {e.turn_id for e in detached}
        if not detached and not unlaunched:
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.DETACH_CONFIRM_SECONDS
        while loop.time() < deadline and not all(e.confirmed_stopped() for e in detached):
            await asyncio.sleep(0.05)
        confirmed = {e.turn_id: e.confirmed_stopped() for e in detached}
        unconfirmed = sorted(turn for turn, done in confirmed.items() if not done)
        if unconfirmed:
            logger.warning("Detached turn workers still running after %.0fs; their claims keep "
                           "their lease: %s", self.DETACH_CONFIRM_SECONDS, unconfirmed)
        stopped = sorted(unlaunched | {turn for turn, done in confirmed.items() if done})
        if not stopped:
            return
        try:
            released = await asyncio.to_thread(
                self.store.expire_own_claims, claim_owner=self.claim_owner, turn_ids=stopped,
            )
        except Exception:
            logger.exception("Could not release confirmed-stopped delivery claims; they keep their lease")
            return
        if released:
            logger.info("Released %d delivery claim(s) to the next dispatcher: %s", len(released), released)

    def wake(self, target_bot_id: str | None = None) -> None:
        # target_bot_id is accepted for callers/documentation; eligible targets
        # are always read transactionally from PostgreSQL to avoid lost hints.
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(self._wake_event.set)
        else:
            self._wake_event.set()

    def announce_admitted(self, record: DeliveryRecord) -> None:
        """Publish a just-admitted row's QUEUED lifecycle, then wake.

        Sync-safe for admission code. Waking only after the publish keeps
        QUEUED ahead of this process's DISPATCHING for the same row, so every
        tab (not just the submitting one) shows the queued state and Cancel.
        """
        self._announce(record, wake=True)

    def announce_lifecycle(self, record: DeliveryRecord) -> None:
        """Publish a row's changed lifecycle without waking the dispatcher.

        Sync-safe. TASK-1300: a steer whose outcome is uncertain stays
        DELIVERED, so only this event tells the sender it may not have run.
        """
        self._announce(record, wake=False)

    def _announce(self, record: DeliveryRecord, *, wake: bool) -> None:
        loop = self._loop
        if loop is None or not loop.is_running():
            if wake:
                self.wake(record.target_bot_id)
            return

        async def publish() -> None:
            try:
                await self._emit(record)
            finally:
                if wake:
                    self._wake_event.set()

        def schedule() -> None:
            task = loop.create_task(publish(), name=f"inter-bot-announce:{record.id}")
            self._announce_tasks.add(task)
            task.add_done_callback(self._announce_tasks.discard)

        loop.call_soon_threadsafe(schedule)

    async def run(self) -> None:
        # Belt-and-suspenders around the outer leadership guard: transient
        # SQLAlchemy pool blips (e.g. InvalidatePoolError from a DB restart)
        # showed up in prod as 5 crashes in 25s because the outer guard tore
        # down and rebuilt the whole run() task each time. Guarding the sweep
        # in-place lets one task instance ride through pool recovery with
        # exponential backoff instead of hot-looping.
        recovery = getattr(self, "_recovery", None)
        try:
            await self._recover_expired()
        except Exception:
            logger.exception("initial recover_expired failed; continuing")
        if recovery is not None and not self._stop_event.is_set():
            # TASK-1232: the first run() entry is this process's startup under
            # held leadership; a crash re-entry never reruns the check. After
            # recover_expired: recovery steps defer claimed deliveries to it,
            # so the check must see the claims it released. TASK-1311: a new
            # leadership term re-arms it (see _leadership_loop).
            await recovery.run_once(stop=self._stop_event)
        self._wake_event.set()
        consecutive_failures = 0
        while not self._stop_event.is_set():
            timeout = await self._next_wait_seconds()
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
            self._wake_event.clear()
            if self._stop_event.is_set():
                break
            if not await self._leadership_confirmed():
                # TASK-1311: leaderless. No sweep, no new claims; in-flight
                # tasks run on under their own claim leases. The leadership
                # loop re-acquires and starts a fresh run().
                return
            if self._stop_event.is_set():
                # stop() ran while the probe was out: it has already cancelled
                # the workers, so no sweep may claim anything after it.
                break
            try:
                await self._recover_expired()
                if self._stop_event.is_set():
                    # stop() may have detached/cancelled workers during recovery.
                    break
                # TASK-2819: the eligibility read also fails expired accepted
                # deliveries (a write); it waits on locks under load, so it
                # runs in a worker, never on the loop. Like recovery, a
                # cancellation waits for that write to finish.
                eligible = await self._eligible_targets()
                if self._stop_event.is_set():
                    # stop() detached/cancelled workers while the scan was out.
                    break
                self._schedule_eligible_targets(eligible)
                side_pumps = getattr(self, "side_pumps", None)
                if side_pumps is not None:
                    await side_pumps.run_pass(self._emit)
            except Exception:
                consecutive_failures += 1
                backoff = min(30.0, float(2 ** min(consecutive_failures - 1, 5)))
                logger.exception(
                    "dispatcher sweep iteration failed (%d consecutive); "
                    "backing off %.1fs",
                    consecutive_failures,
                    backoff,
                )
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
            else:
                consecutive_failures = 0
        await asyncio.gather(
            *self._target_tasks.values(), *self._dispatch_tasks, return_exceptions=True
        )

    async def _recover_expired(self) -> None:
        # Keep the transaction and its commit hooks together in the worker.
        # A cancelled sweep must not leave a live writer behind its leadership.
        recovered = await run_in_thread(self.store.recover_expired, live_owner=self.claim_owner)
        # TASK-3899: a turn followed across an app restart settles here, never
        # through _emit, so its run stream is shortened here too.
        await shorten_settled_runs(self.service, [
            request_id for record in recovered or () if record.status in SETTLED_DELIVERY_STATUSES
            for request_id in delivery_run_request_ids(record.id)
        ])

    async def _eligible_targets(self) -> list[str]:
        """TASK-2819: the write-bearing eligibility scan, owned like recovery."""
        return await run_in_thread(lambda: list(self.store.eligible_targets()))

    @staticmethod
    async def _db(fn, *args, **kwargs):
        """TASK-2819: every store/registry read or write from the dispatch
        coroutines runs in a worker; a lock wait must never stall the loop."""
        return await asyncio.to_thread(fn, *args, **kwargs)

    @staticmethod
    async def _off_loop(fn, *args):
        return await asyncio.to_thread(fn, *args)

    async def _next_wait_seconds(self) -> float:
        """TASK-1308: sleep until the next delayed retry is due, capped at the
        recovery interval. Falls back to the interval on any doubt."""
        interval = self.recovery_interval_seconds
        probe = getattr(self.store, "next_due_after", None)
        watermark = getattr(self.store, "last_scan_at", None)
        if probe is None or watermark is None:
            return interval
        started = time.monotonic()
        try:
            due, db_now = await self._off_loop(probe, watermark)
        except Exception:
            logger.warning("next delivery deadline query failed; waiting %.1fs", interval, exc_info=True)
            return interval
        return next_wait_seconds(due, db_now, time.monotonic() - started, interval)

    def _schedule_eligible_targets(self, eligible: list[str] | None = None) -> None:
        """Start a drain task per eligible target. ``eligible`` is read off the
        loop by run(); the fallback read is for direct (test) callers only."""
        subscriber = getattr(self.service, "_redis_subscriber", None)
        if subscriber is None or not getattr(subscriber, "connected", False):
            # Silent-dead-consumer guard: if the Redis subscriber isn't
            # connected we cannot dispatch, but that must not be an invisible
            # no-op when ripe deliveries are sitting in the queue. Log once
            # per gap (throttled) so ops can see it in the same shape as the
            # 2026-08-07 stuck-delivery incident.
            try:
                if eligible is None:
                    eligible = list(self.store.eligible_targets())
            except Exception:
                logger.exception(
                    "eligible_targets probe failed while Redis subscriber offline"
                )
                return
            if eligible and not self._subscriber_gap_logged:
                logger.warning(
                    "Redis subscriber offline; %d target(s) with QUEUED deliveries "
                    "cannot be dispatched: %s",
                    len(eligible),
                    ", ".join(sorted(eligible)[:5]),
                )
                self._subscriber_gap_logged = True
            return
        if self._subscriber_gap_logged:
            logger.info("Redis subscriber back online; resuming dispatch sweeps")
            self._subscriber_gap_logged = False
        if eligible is None:
            eligible = list(self.store.eligible_targets())
        for target in eligible:
            existing = self._target_tasks.get(target)
            if existing and not existing.done():
                continue
            task = asyncio.create_task(self._drain_target(target), name=f"inter-bot:{target}")
            self._target_tasks[target] = task
            task.add_done_callback(lambda done, t=target: self._target_done(t, done))

    def _target_done(self, target: str, task: asyncio.Task) -> None:
        if self._target_tasks.get(target) is task:
            self._target_tasks.pop(target, None)
        if not task.cancelled() and task.exception():
            logger.error("inter-bot target drain failed for %s", target, exc_info=task.exception())
        elif not task.cancelled() and task.result():
            self._wake_event.set()
        # No progress (busy/maintenance) or failed publication waits for a real
        # wake/recovery sweep; immediately waking here would hot-loop the fence.

    async def _drain_target(self, target_bot_id: str) -> bool:
        from ..bots import BotManager

        bot = await self._db(lambda: BotManager(self.service.config).get_bot(target_bot_id))
        caps = bot_steer_caps(bot)
        if INBOX_NEXT in caps:
            # Existing commit/gate/release wakes reach this async path even
            # when the durable app claim yields a head to the bridge owner.
            # The broadcast is only a hint; houses retain actual run ownership.
            subscriber = getattr(self.service, "_redis_subscriber", None)
            try:
                if subscriber is not None:
                    await asyncio.wait_for(
                        subscriber.publish_inbox_wake(target_bot_id, bot.agent_backend), timeout=2,
                    )
            except Exception:
                logger.warning("Inbox wake publication failed for %s", target_bot_id, exc_info=True)
        from .maintenance_queue import MaintenanceQueue
        await MaintenanceQueue(self.service, dispatcher=self).publish_ready(target_bot_id)
        # Admission and rollout settings read the DB; keep them off the API loop.
        claiming = asyncio.create_task(asyncio.to_thread(
            self.store.claim_next, target_bot_id,
            claim_owner=self.claim_owner,
            steer_capable=caps,
        ))
        try:
            record = await asyncio.shield(claiming)
            if record is None:
                return False
            await self._emit(record)
        except asyncio.CancelledError:
            # TASK-3736: the claim's thread commits even when we are cancelled.
            # Note its turn so stop() releases it; steer rows never qualify there.
            await asyncio.wait({claiming}, timeout=self.RELEASE_TIMEOUT_SECONDS)
            claimed = (claiming.result() if claiming.done() and not claiming.cancelled()
                       and claiming.exception() is None else None)
            if claimed is not None and claimed.turn_id:
                self._undispatched_turns.add(claimed.turn_id)
            raise
        if record.status in SETTLED_DELIVERY_STATUSES:
            # Control refusals and already-consumed protocol identities may
            # settle at claim time. Never dispatch a terminal receipt again.
            return True
        if record.status == "STEERING":
            await self._steer(record)
        else:
            # A fallback turn runs for its whole duration. Holding the target's
            # drain open for it would hide later deliveries until the turn ends,
            # so they could never steer into it (TASK-1067). The claim already
            # serializes the target; the stream runs as its own tracked task.
            task = asyncio.create_task(
                self._dispatch(record), name=f"inter-bot-dispatch:{record.id}"
            )
            self._dispatch_tasks.add(task)
            self._dispatch_records[task] = record
            task.add_done_callback(self._dispatch_done)
        return True

    def _dispatch_done(self, task: asyncio.Task) -> None:
        self._dispatch_tasks.discard(task)
        self._dispatch_records.pop(task, None)
        if not task.cancelled() and task.exception():
            logger.error("inter-bot fallback dispatch failed", exc_info=task.exception())
        self._wake_event.set()

    async def _steer(self, record: DeliveryRecord) -> None:
        from ..inter_bot_control_lane import ControlSteerFailure, DeliveryControlGrant
        from ..inter_bot_reply_channel import delivery_reply_channel_note
        from ..sessions.private_prompts import PRIVATE_PROMPTS, PrivatePromptLost
        from .routes.chat import ChatSteerRequest, steer_active_turn
        from .system_gate_admission import SteerGateRefused

        # TASK-1431: a control row steers under its delivery grant, and a miss
        # settles there; it never falls back to a turn.
        control = DeliveryControlGrant.of(record)
        # TASK-1749/2853: the user's Send now steers at ``now`` (interrupt and
        # replace). The bridge acks only after the replacement query entered
        # the run, and a ``now`` steer publishes no ``started`` lifecycle, so
        # parking it would settle it uncertain at run end and resend it.
        send_now = bool((record.metadata or {}).get("send_now"))
        claim_token = record.claim_token or ""
        payload = await self._db(self.store.payload, record.id) or {}
        try:
            payload = PRIVATE_PROMPTS.restore(payload)
        except PrivatePromptLost as exc:
            failed = await self._db(self.store.fail_claim, record.id, claim_token, str(exc))
            if failed:
                await self._emit(failed)
            return
        message = str((payload.get("messages") or [{}])[-1].get("content") or record.message)
        user_id = resolve_delivery_user(self.service.config, payload.get("user"))
        # TASK-1251: the claimed row names the steer RPC this attempt uses.
        steer = SteerGeneration.of(record)
        target_turn_id = record.target_turn_id or ""
        heartbeat = asyncio.create_task(
            self._heartbeat(record.id, claim_token),
            name=f"inter-bot-steer-heartbeat:{record.id}",
        )
        try:
            # Registry and tag reads are synchronous DB work; keep them off the loop.
            wire_suffix = await asyncio.to_thread(delivery_reply_channel_note, record)
            response = await steer_active_turn(
                self.service,
                ChatSteerRequest(
                    turn_id=target_turn_id,
                    message=message,
                    message_id=record.user_message_id,
                    bot_id=record.target_bot_id,
                    user_id=user_id,
                    session_id=(payload.get("session_id")
                                if send_now or payload.get("voice_input")
                                or payload.get("user_text_steer") else None),
                    # Bot deliveries never kill running tools (TASK-934); only
                    # the user's own Send now may (TASK-1749, decided per run).
                    priority="next",
                    # TASK-3718: a queued user send's stored images ride its steer.
                    attachment_ids=(_queued_steer_attachments(payload)
                                    if payload.get("user_text_steer") else None),
                ),
                steer_request_id=steer.request_id, author=record.author,
                wire_suffix=wire_suffix, control=control,
                content_delivery_id=record.id,
                **({"send_now_delivery_id": record.id} if send_now else {}),
            )
            if response.ok:
                await asyncio.to_thread(self.store.mark_transport_accepted, record.id, claim_token)
            if response.ok and response.persisted and control is None and not send_now:
                # TASK-2480: accepted is not delivered. The row waits STEERING
                # (claim released) until the command's own ``started``.
                parked = await asyncio.to_thread(
                    self.store.park_accepted_steer, record.id, claim_token,
                )
                if parked:
                    await self._emit(parked)
            elif response.ok and response.persisted:
                delivered = await asyncio.to_thread(
                    self.store.mark_delivered,
                    record.id,
                    claim_token,
                    response_model=None,
                    response_chars=0,
                )
                if delivered:
                    await self._emit(delivered)
            elif control is not None:
                settled = await self._db(
                    ControlSteerFailure.settle,
                    self.store, record, response.detail or "steer_not_persisted",
                )
                if settled:
                    await self._emit(settled)
            else:
                current = await self._db(self.store.get, record.id) or record
                if current.attempt_count >= current.max_attempts:
                    settled = await self._db(self.store.fail_claim,
                        record.id, claim_token,
                        "steered_persistence_failed: accepted by run but not saved; do not resend",
                    )
                else:
                    # Keep the accepted target and generation: retry persistence,
                    # never replay the accepted message as a new turn.
                    settled = await self._db(self.store.requeue,
                        record.id, claim_token, response.detail,
                        delay_seconds=min(30.0, float(2 ** max(0, current.attempt_count - 1))),
                    )
                if settled:
                    await self._emit(settled)
        except SteerGateRefused as refused:
            # A live system gate refused before any RPC (TASK-1233). Not an
            # attempt, and the steer target is kept: the claim gate holds the
            # row until release, then the same target is steered or, if its
            # run ended meanwhile, the usual fallback applies. TASK-2773: a
            # generation this attempt was first to claim goes back unsent, so
            # an auto row checks the turn's card again before steering it.
            queued = await self._db(self.store.requeue,
                record.id,
                claim_token,
                str(refused.detail),
                delay_seconds=self.TARGET_BUSY_REQUEUE_SECONDS,
                refund_attempt=True,
                metadata_merge=unclaim((await self._db(self.store.get, record.id) or record).metadata),
            )
            if queued:
                await self._emit(queued)
        except Exception as exc:
            error = str(getattr(exc, "detail", None) or exc or exc.__class__.__name__)
            if control is not None:
                settled = await self._db(ControlSteerFailure.settle, self.store, record, error)
                if settled:
                    await self._emit(settled)
                return
            current = await self._db(self.store.get, record.id) or record
            accepted = current.transport_accepted_at is not None
            not_ready_count = steer.not_ready_count_for(target_turn_id)
            failure_action = self._steer_failure_action(
                error,
                accepted=accepted,
                target_open=(
                    not accepted and error in BRIDGE_RUN_NOT_READY
                    and await self._db(self._steer_target_open, target_turn_id)
                ),
                not_ready_count=not_ready_count,
            )

            if failure_action == "wait_ready_next_generation":
                # TASK-1251: the target turn is still open but its run has not
                # registered with the bridge yet. Generation k definitively did
                # not reach a run, so the next claim steers the same target
                # under a fresh RPC id; retrying k would only re-read its
                # cached rejection. Not a delivery attempt.
                queued = await self._db(self.store.requeue,
                    record.id,
                    claim_token,
                    f"steer target not ready: {error} (generation {steer.generation})",
                    delay_seconds=SteerGeneration.backoff_seconds(not_ready_count + 1),
                    refund_attempt=True,
                    metadata_merge=steer.advance(not_ready_target=target_turn_id),
                )
                if queued:
                    await self._emit(queued)
            elif failure_action == "fallback":
                # Steer RPC k proved it did not reach the target's run. Clear
                # that stale target exactly once; the next locked claim will
                # steer whichever run is current (under generation k+1, so the
                # bridge's cached rejection of k is never replayed) or reserve
                # one idle fallback turn. The failed probe is not an attempt.
                queued = await self._db(self.store.requeue,
                    record.id,
                    claim_token,
                    error,
                    delay_seconds=1,
                    reject_steer_target=True,
                    refund_attempt=True,
                    metadata_merge=steer.advance(),
                )
                if queued:
                    await self._emit(queued)
            elif failure_action == "wait_ready":
                # Turn metadata registration races its first tool/model work.
                # Waiting for agent_session_key must not consume the bounded
                # delivery attempt budget or prematurely dead-letter the message.
                # No RPC was published: hand back a generation this attempt
                # was first to claim (TASK-2773 same-card check on reclaim).
                queued = await self._db(self.store.requeue,
                    record.id,
                    claim_token,
                    error,
                    delay_seconds=1,
                    refund_attempt=True,
                    metadata_merge=unclaim(current.metadata),
                )
                if queued:
                    await self._emit(queued)
            elif current.attempt_count >= current.max_attempts:
                failed = await self._db(self.store.fail_claim, record.id, claim_token, error)
                if failed:
                    await self._emit(failed)
            else:
                # Timeouts and accepted-but-unpersisted steers retain the exact
                # target turn + steer generation, so the replay reuses the RPC id
                # the bridge may already have accepted. Replaying repairs message
                # persistence without issuing a second interrupt or idle turn.
                queued = await self._db(self.store.requeue,
                    record.id,
                    claim_token,
                    error,
                    delay_seconds=min(30.0, float(2 ** max(0, current.attempt_count - 1))),
                )
                if queued:
                    await self._emit(queued)
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    async def _accept_transport(self, record: DeliveryRecord, claim_token: str) -> bool:
        """Record transport acceptance; a cancelled dispatch takes it back.

        The write runs in a thread that outlives cancellation. Left alone it
        could mark a turn accepted whose stream never started, and an accepted
        reset is settled as ambiguous instead of retried (TASK-3736).
        """
        write = asyncio.create_task(
            asyncio.to_thread(self.store.mark_transport_accepted, record.id, claim_token)
        )
        try:
            return await asyncio.shield(write)
        except asyncio.CancelledError:
            async def undo() -> None:
                await asyncio.wait({write})
                # An earlier attempt's acceptance is real evidence; keep it.
                if record.transport_accepted_at is None:
                    await self._db(self.store.retract_transport_accepted, record.id, claim_token)

            try:
                await asyncio.wait_for(undo(), timeout=self.RELEASE_TIMEOUT_SECONDS)
            except Exception:
                logger.warning("could not undo transport acceptance for delivery %s; it keeps its lease",
                               record.id, exc_info=True)
                self._unsettled_accepts.add(record.turn_id)
            raise

    async def _dispatch(self, record: DeliveryRecord) -> None:
        claim_token = record.claim_token or ""
        payload = await self._db(self.store.payload, record.id)
        if not payload:
            failed = await self._db(self.store.fail_claim, record.id, claim_token, "delivery payload is missing")
            if failed:
                await self._emit(failed)
            return

        from ..sessions.private_prompts import PRIVATE_PROMPTS
        from .private_attachments import InlineAttachmentLost, restore_inline_data

        try:
            payload = restore_inline_data(PRIVATE_PROMPTS.restore(payload))
        except InlineAttachmentLost as exc:
            # TASK-3360: never run a private turn without its text or file.
            failed = await self._db(self.store.fail_claim, record.id, claim_token, str(exc))
            if failed:
                await self._emit(failed)
            return

        heartbeat = asyncio.create_task(
            self._heartbeat(record.id, claim_token),
            name=f"inter-bot-heartbeat:{record.id}",
        )
        finalize_awaited = False
        batch_metadata = getattr(record, "metadata", None) or {}
        batch_prompt = batch_metadata.get("batch_prompt")
        batch_delivery_ids = None
        if isinstance(batch_prompt, str) and payload.get("messages"):
            # TASK-1252 S1: this head's turn carries its inbox batch; the
            # stored payload stays the head's own message for any replay.
            messages = list(payload["messages"])
            messages[-1] = {**messages[-1], "content": batch_prompt}
            payload = {**payload, "messages": messages}
            batch_delivery_ids = [record.id, *batch_metadata.get("batch_member_ids", [])]
        try:
            payload = {
                **payload,
                "inter_bot_claim_token": claim_token,
                "stream": True,
            }
            # The claim validator restores provenance from the durable row,
            # never from the public request model.
            payload.pop(INSPECTION_QUEUE_FIELD, None)
            request = ChatCompletionRequest.model_validate(payload)
            request._internal_inter_bot_delivery_ids = batch_delivery_ids
            # TASK-2814: store writes run off the event loop.
            if not await self._accept_transport(record, claim_token):
                return
            started = False
            async for _chunk in self.service.chat_completion_stream(request):
                if not started and is_execution_frame(_chunk):
                    # TASK-2480: first execution frame = the START attempt RAN.
                    # The early ": connected" keepalive and setup-failure
                    # error events precede inference and prove nothing.
                    started = True
                    try:
                        await asyncio.to_thread(self.store.note_start_started, record.id, claim_token)
                    except Exception:
                        logger.exception("could not record STARTED for delivery %s", record.id)
                # Durable fallback has no originating HTTP consumer. Draining the
                # canonical generator starts/joins TurnStreamWorker; live text,
                # reasoning, tools, offsets, persistence, and turn_complete are
                # published independently through the unified Redis stream.
                pass
            await self._await_turn_finalized(record.turn_id)
            finalize_awaited = True
            turn = await self._db(self.service._turn_log_store.get_turn, record.turn_id)
            if turn is None or turn.ended_at is None:
                # TASK-1148: never mask a recorded terminal cause behind the
                # generic message; say which state the turn row was left in.
                raise RuntimeError(self._unfinalized_turn_error(record.turn_id, turn))
            if turn.status not in {"ok", "completed"} or turn.error_text:
                raise RuntimeError(
                    turn.error_text
                    or f"streamed durable turn ended with status={turn.status}"
                )
            content = turn.response_text or ""
            delivered = await asyncio.to_thread(
                self.store.mark_delivered,
                record.id,
                claim_token,
                response_model=turn.model,
                response_chars=len(content),
            )
            if delivered:
                await self._finish_delivered(delivered)
        except DeliveryTargetBusy as exc:
            # save_turn, the turn's first write, refused it: another producer
            # won the target, or a system gate went live after the claim
            # (SystemGateRefused is a TargetBusy). Nothing reached the
            # transport, so this is no attempt and no acceptance; under a
            # gate the claim then holds the row until release (TASK-1233).
            queued = await self._db(self.store.requeue,
                record.id, claim_token, str(exc),
                delay_seconds=self.TARGET_BUSY_REQUEUE_SECONDS,
                clear_delivery_mode=True, refund_attempt=True,
            )
            if queued:
                await self._emit(queued)
        except Exception as exc:  # classification is intentionally centralized
            error = str(exc) or exc.__class__.__name__
            if not finalize_awaited:
                await self._await_turn_finalized(record.turn_id)
            current = await self._db(self.store.get, record.id) or record
            turn_status, turn_ended_at = await self._db(self.store.turn_state, record.id)
            turn = await self._db(self.service._turn_log_store.get_turn, record.turn_id)
            turn_error = getattr(turn, "error_text", None) if turn else None
            if turn_status in {"aborted", "cancelled", "cancelling"}:
                stopped = await self._db(self.store.cancel_stopped_claim, record.id, claim_token)
                if stopped:
                    await self._emit(stopped)
                    return
                if turn_status in {"aborted", "cancelled"}:
                    # TASK-1231B: a turn its bridge host killed while shutting
                    # down gets one restart-retry child, committed with FAILED.
                    failed, child = await self._db(
                        fail_claim_with_restart_retry, self.store, record, claim_token, error,
                    )
                    if failed:
                        await self._emit(failed)
                    if child:
                        await self._emit(child)
                    return
            from .session_lifecycle.recovery import NewSessionRecovery

            if current.transport_accepted_at is not None and NewSessionRecovery.is_reset({
                "session_policy": current.session_policy, "metadata_json": current.metadata,
                "payload_json": payload,
            }) and not (turn_ended_at is not None and turn_status in {"ok", "completed"} and not turn_error):
                def mark_ambiguous():
                    with self.store.engine.begin() as conn:
                        return NewSessionRecovery.mark_ambiguous(
                            conn, delivery_id=record.id, claim_token=claim_token,
                            reason=f"accepted reset outcome is ambiguous: {error}",
                        )

                ambiguous = await self._db(mark_ambiguous)
                if ambiguous:
                    await self._emit(ambiguous)
                return
            if self._is_context_overflow(error):
                from ..bots import BotManager

                bot = await self._db(lambda: BotManager(self.service.config).get_bot(record.target_bot_id))
                backend = (
                    (getattr(bot, "agent_backend", None) or getattr(bot, "harness", None))
                    if bot else None
                )
                recovered = await self._db(self.store.recover_context_overflow,
                    record.id,
                    claim_token,
                    backend=backend,
                    error=error,
                )
                if recovered:
                    await self._emit(recovered)
                    return
                reason = (
                    "context overflow persisted after the single controlled recovery"
                    if current.overflow_recovery_count >= 1
                    else "context overflow cannot be replayed safely after output or tool side effects"
                )
                failed = await self._db(self.store.fail_claim, record.id, claim_token, reason)
                if failed:
                    await self._emit(failed)
                return
            # Automatic retries are safe before target acceptance (reserved/no
            # Automatic retries are safe before target acceptance (reserved/no
            # turn) and for deterministic agent runs, where Redis request-id
            # dedupe reattaches rather than launching a second SDK turn. Local
            # backends are capability-gated out of durable mode.
            # TASK-2817: an in-process chat turn carries the same request-id
            # prefix but nothing deduplicates on it, so it is never reattachable.
            from ..bot_types import is_native_turn
            deterministic_agent_run = (
                not is_native_turn(current.metadata)
                and isinstance(payload.get("inter_bot_bridge_request_id"), str)
                and payload["inter_bot_bridge_request_id"].startswith("req_delivery_")
            )
            if (
                turn_ended_at is not None
                and turn_status in {"ok", "completed"}
                and not turn_error
            ):
                delivered = await asyncio.to_thread(
                    self.store.mark_delivered,
                    record.id,
                    claim_token,
                    response_model=None,
                    response_chars=0,
                )
                if delivered:
                    await self._finish_delivered(delivered)
            elif (
                self._is_terminal(exc)
                or current.attempt_count >= current.max_attempts
                # TASK-1095: reattaching to a deterministic run only helps while
                # it may still be live. Once the turn has ended unsuccessfully,
                # every retry re-reads the same finished Redis stream from the
                # start (re-broadcasting its whole history) and fails again.
                or turn_ended_at is not None
                or not (turn_status in (None, "reserved") or deterministic_agent_run)
            ):
                # TASK-3843: say it as chat does when the model was the cause.
                failure = failure_in(getattr(turn, "response_text", None))
                failed = await self._db(
                    self.store.fail_claim, record.id, claim_token, failure.message if failure else error)
                if failed:
                    await self._emit(failed)
            else:
                delay = min(60.0, float(2 ** max(0, current.attempt_count - 1)))
                queued = await self._db(self.store.requeue,
                    record.id, claim_token, error, delay_seconds=delay
                )
                if queued:
                    await self._emit(queued)
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    async def _finish_delivered(self, record: DeliveryRecord) -> None:
        """A delivered reset still needs an exact app-authored receipt."""
        from .session_lifecycle.receipt import NewSessionReceipt
        from .session_lifecycle.recovery import NewSessionRecovery

        if record.session_policy in {"reset_retain_history", "reset_without_history"}:
            from .session_lifecycle.policy_receipt import BotPolicyReceipt

            try:
                receipt = await asyncio.to_thread(
                    BotPolicyReceipt.ensure, self.store.engine, record,
                )
            except Exception:
                logger.exception("bot-policy reset receipt verification failed: %s", record.id)
                receipt = None
            if receipt is not None:
                await self._emit((await self._db(self.store.get, record.id)) or record)
                return
            ambiguous = await asyncio.to_thread(
                NewSessionRecovery.fail_missing_policy_receipt,
                self.store.engine, record.id,
                "reset follow-up finished without exact provider binding and persisted receipt",
            )
            if ambiguous is None:
                current = (await self._db(self.store.get, record.id))
                if current is None or not current.metadata.get("new_session_receipt"):
                    raise RuntimeError(f"bot-policy reset receipt could not be settled: {record.id}")
                ambiguous = current
            await self._emit(ambiguous)
            return
        try:
            intent = NewSessionReceipt.typed_intent(record)
        except (TypeError, ValueError) as exc:
            intent = None
            reason = f"typed reset provenance is invalid: {exc}"
        else:
            reason = "typed reset finished without provider binding and persisted receipt"
        if intent is not None:
            try:
                receipt = await asyncio.to_thread(
                    NewSessionReceipt.ensure, self.store.engine, record, intent,
                )
            except Exception:
                logger.exception("typed reset receipt verification failed: %s", record.id)
                receipt = None
            if receipt is not None:
                await self._emit((await self._db(self.store.get, record.id)) or record)
                return
        elif (not isinstance(record.metadata.get("new_session_intent"), dict)
              or record.metadata["new_session_intent"].get("origin") not in {"chat_command", "scheduler"}):
            await self._emit(record)
            return
        ambiguous = await asyncio.to_thread(
            NewSessionRecovery.fail_missing_typed_receipt,
            self.store.engine, record.id, reason,
        )
        if ambiguous is None:
            # A concurrent receipt may have won the row lock; otherwise a DB
            # outage leaves this state unresolved for the next recovery sweep.
            current = (await self._db(self.store.get, record.id))
            if current is None or not current.metadata.get("new_session_receipt"):
                raise RuntimeError(f"typed reset receipt could not be settled: {record.id}")
            ambiguous = current
        await self._emit(ambiguous)

    LEASE_RENEW_INTERVAL_SECONDS = 60

    async def _heartbeat(self, delivery_id: str, claim_token: str) -> None:
        while True:
            await asyncio.sleep(self.LEASE_RENEW_INTERVAL_SECONDS)
            # The transaction and commit can wait on PostgreSQL. The same
            # claim token fences an in-flight renewal against terminalization.
            if not await asyncio.to_thread(self.store.renew_lease, delivery_id, claim_token):
                return

    @staticmethod
    def _steer_failure_action(
        error: str, *, accepted: bool, target_open: bool = False, not_ready_count: int = 0,
    ) -> str:
        """Classify one steer failure without guessing acceptance.

        Once transport acceptance is recorded, no failure may convert the
        delivery into a fresh turn; retries must replay the same steer RPC and
        repair persistence. Before acceptance, missing run metadata only waits
        (no RPC was published). A bridge "no run" rejection while the target
        turn is still open means its run has not registered yet: steer the same
        target again under the next generation, up to ``NOT_READY_BOUND``
        times (TASK-1251). Any other definitive rejection clears stale steer
        intent.
        """
        if accepted:
            return "retry_same_steer"
        if error == APP_RUN_NOT_READY:
            return "wait_ready"
        if error in BRIDGE_RUN_NOT_READY and target_open and not_ready_count < NOT_READY_BOUND:
            return "wait_ready_next_generation"
        if error in DEFINITIVE_NOT_ACCEPTED:
            return "fallback"
        return "retry_same_steer"

    def _steer_target_open(self, turn_id: str) -> bool:
        """Whether ``turn_id`` may still register a bridge run (TASK-1251)."""
        if not turn_id:
            return False
        turn = self.service._turn_log_store.get_turn(turn_id)
        return bool(turn is not None and turn.ended_at is None and turn.status in OPEN_TURN_STATUSES)

    async def _await_turn_finalized(self, turn_id: str | None) -> None:
        """Wait (bounded) until the stream worker has finalized ``turn_id``.

        TASK-1234: the worker hands an upstream failure to the chat stream,
        which ends the drain, *before* it writes the terminal turn row; its
        execution handle is retired only after finalize. Classifying on the
        earlier read saw ``streaming``, so the TASK-1095 ended-turn guard never
        fired and each fast replay burned an attempt (incident a67418db).
        """
        if not turn_id:
            return
        from .turn_execution import turn_executions

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.FINALIZE_WAIT_SECONDS
        while turn_executions.get(turn_id) is not None:
            if loop.time() >= deadline:
                logger.warning(
                    "durable turn %s still finalizing after %.1fs; classifying anyway",
                    turn_id, self.FINALIZE_WAIT_SECONDS,
                )
                return
            await asyncio.sleep(self.FINALIZE_POLL_SECONDS)

    @staticmethod
    def _unfinalized_turn_error(turn_id: str | None, turn) -> str:
        """Describe a drained stream whose turn row never ended."""
        if turn is None:
            return f"streamed durable turn did not finalize: no turn log for {turn_id}"
        detail = f"status={getattr(turn, 'status', None) or 'unknown'}"
        error_text = getattr(turn, "error_text", None)
        if error_text:
            detail += f"; error: {error_text}"
        return f"streamed durable turn did not finalize ({detail})"

    @staticmethod
    def _is_context_overflow(error: str) -> bool:
        normalized = (error or "").lower()
        return (
            "exceeds the context window" in normalized
            or "input is too long for requested model" in normalized
            or "maximum context length" in normalized
        )

    @staticmethod
    def _is_terminal(exc: Exception) -> bool:
        if isinstance(exc, (ValueError, TypeError)):
            return True
        if isinstance(exc, httpx.HTTPStatusError):
            return 400 <= exc.response.status_code < 500 and exc.response.status_code not in (408, 409, 425, 429)
        status_code = getattr(exc, "status_code", None)
        return isinstance(status_code, int) and 400 <= status_code < 500 and status_code not in (408, 409, 425, 429)

    async def _emit(self, record: DeliveryRecord) -> None:
        # TASK-1308: logged before the Redis checks, so a missing or failing
        # subscriber can't drop it.
        log_delivery_event(record)
        subscriber = getattr(self.service, "_redis_subscriber", None)
        if subscriber is None:
            return
        if record.status in SETTLED_DELIVERY_STATUSES:
            await shorten_settled_runs(self.service, delivery_run_request_ids(record.id))
        from .inter_bot_delivery_events import lifecycle_event, maintenance_steer_event

        engine = getattr(self.store, "engine", None)  # TASK-1676: the wait-reason gate read
        event = await lifecycle_event(engine, record, default_user=self.service.config.DEFAULT_USER)
        try:
            steer_event = maintenance_steer_event(record)
            if steer_event is not None:
                await subscriber.publish_tool_event(record.target_bot_id, record.author_entity_id, steer_event)
            await subscriber.publish_tool_event(event["bot_id"], event["user_id"], event)
        except Exception:
            logger.warning("could not publish inter-bot lifecycle event", exc_info=True)
        if record.author_entity_type == "user" and record.metadata.get("batch_id"):
            # TASK-2109: the dashboard's fan-out dialog waits on this instead of
            # polling each row; the frame above goes to a stream it can't read.
            from .state_events import DELIVERIES, publish_state_changed

            await publish_state_changed(self.service, [DELIVERIES])
