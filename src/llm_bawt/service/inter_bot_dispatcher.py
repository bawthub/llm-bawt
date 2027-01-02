"""Application-owned dispatcher for durable inter-bot deliveries."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any

import httpx
from agent_bridge.logfmt import log_context
from agent_bridge.maintenance import is_new_command

from ..inspection_admission import INSPECTION_QUEUE_FIELD
from ..delivery.auto import unclaim
from ..delivery.batch import carried_others, riders as batch_riders
from ..delivery.user_batch import is_user_chat, turn_payload
from ..delivery.store import DeliveryRecord, InterBotDeliveryStore
from ..delivery.retry import fail_claim_with_restart_retry
from ..delivery.user import resolve_delivery_user
from ..steer_capabilities import bot_steer_caps
from ..utils.error_text import FailureLog
from ..delivery.dispatcher_leadership import (
    PROBE_TIMEOUT_SECONDS,
    SESSION_GONE_ERRORS,
    close_quietly,
    probe_within,
)
from .inter_bot_delivery_log import log_delivery_event
from .inter_bot_dispatcher_recovery import StartupCheck, StartupRecoveryRunner
from ..delivery.dispatcher_steer import (
    APP_RUN_NOT_READY,
    BRIDGE_RUN_NOT_READY,
    DEFINITIVE_NOT_ACCEPTED,
    NOT_READY_BOUND,
    STEER_ATTACHMENT_UNRESOLVED,
    SteerGeneration,
)
from .session_lifecycle.left_questions import drop_questions_for_new_chat
from .jobs import topic_reports
from .model_failure import failure_in, shown_error
from .owned_thread import run_in_thread
from .run_stream_retention import shorten_settled_runs
from .schemas import ChatCompletionRequest
from .turn_handle import is_execution_item
from .turn_logs import DeliveryTargetBusy
from ..statuses import DELIVERY_SETTLED, TURN_OPEN, TURN_STOPPED, TURN_SUCCEEDED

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


def _queued_steer_attachments(payload: dict) -> list[str] | None:
    from ..delivery.images import payload_steer_attachment_ids

    return payload_steer_attachment_ids(payload) or None


def delivery_run_request_id(delivery_id: str) -> str:
    """The deterministic bridge run id a delivery uses."""
    return f"req_delivery_{delivery_id.removeprefix('delivery-')}"


def _is_send_now(record: DeliveryRecord) -> bool:
    """The user's Send now steers at ``now`` (interrupt and replace, TASK-1749/2853).

    The bridge acks only after the replacement query entered the run, and a
    ``now`` steer publishes no ``started`` lifecycle, so parking it would settle
    it uncertain at run end and resend it.
    """
    return bool((record.metadata or {}).get("send_now"))


def _interrupts(record: DeliveryRecord) -> bool:
    """Whether this steer replaces the running step: Send now, or the user's Interrupt now (TASK-4895)."""
    from ..delivery.steer_only import INTERRUPTS_KEY

    return _is_send_now(record) or (record.metadata or {}).get(INTERRUPTS_KEY) is True


def _retry_delay(record: DeliveryRecord, *, cap: float) -> float:
    return min(cap, float(2 ** max(0, record.attempt_count - 1)))


def _reattaches(record: DeliveryRecord, payload: dict) -> bool:
    """Whether a second try joins the same bridge run instead of starting another.

    Automatic retries are safe before target acceptance (reserved/no turn) and
    for deterministic agent runs, where Redis request-id dedupe reattaches
    rather than launching a second SDK turn. Local backends are
    capability-gated out of durable mode.
    TASK-2817: an in-process chat turn carries the same request-id prefix but
    nothing deduplicates on it, so it is never reattachable.
    """
    from ..bot_types import is_native_turn

    request_id = payload.get("inter_bot_bridge_request_id")
    return (not is_native_turn(record.metadata) and isinstance(request_id, str)
            and request_id.startswith("req_delivery_"))


def _turn_payload(record: DeliveryRecord, payload: dict, riders: list[dict]) -> tuple[dict, list[str] | None]:
    """The chat request of the delivery's own turn, and the batch it carries.

    ``riders`` are the rows sharing the turn: the user's own add their files and
    how the reply is heard (TASK-5186).
    """
    batch = getattr(record, "metadata", None) or {}
    delivery_ids = None
    if isinstance(batch.get("batch_prompt"), str) and payload.get("messages"):
        # TASK-1252 S1: this head's turn carries its inbox batch; the
        # stored payload stays the head's own message for any replay.
        messages = list(payload["messages"])
        messages[-1] = {**messages[-1], "content": batch["batch_prompt"]}
        payload = turn_payload({**payload, "messages": messages}, riders)
        delivery_ids = [record.id, *batch.get("batch_member_ids", [])]
    payload = {**payload, "inter_bot_claim_token": record.claim_token or "", "stream": True}
    # The claim validator restores provenance from the durable row,
    # never from the public request model.
    payload.pop(INSPECTION_QUEUE_FIELD, None)
    return payload, delivery_ids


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
                try:
                    await self._recover_expired()
                except Exception:
                    # New messages still go out; the next sweep retries this.
                    logger.exception("lease recovery failed; dispatching anyway")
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
                    side_pumps.start_pass(self._emit)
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
            delivery_run_request_id(record.id)
            for record in recovered or () if record.status in DELIVERY_SETTLED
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

    def _schedule_eligible_targets(self, eligible: list[str]) -> None:
        """Start a drain task per eligible target."""
        subscriber = self.service._redis_subscriber
        if subscriber is None or not getattr(subscriber, "connected", False):
            # Silent-dead-consumer guard: if the Redis subscriber isn't
            # connected we cannot dispatch, but that must not be an invisible
            # no-op when ripe deliveries are sitting in the queue. Log once
            # per gap (throttled) so ops can see it in the same shape as the
            # 2026-08-07 stuck-delivery incident.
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
        from .maintenance_queue import MaintenanceQueue
        await MaintenanceQueue(self.service, dispatcher=self).publish_ready(target_bot_id)
        await self._drop_stale_task_notices(target_bot_id)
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
            if record.status == "DISPATCHING" and is_new_command(record.message) and record.author_entity_type == "user":
                # The turn that ran before this /new may have asked something meanwhile.
                await drop_questions_for_new_chat(self.service, record.target_bot_id, record.author_entity_id)
        except asyncio.CancelledError:
            # TASK-3736: the claim's thread commits even when we are cancelled.
            # Note its turn so stop() releases it; steer rows never qualify there.
            await asyncio.wait({claiming}, timeout=self.RELEASE_TIMEOUT_SECONDS)
            claimed = (claiming.result() if claiming.done() and not claiming.cancelled()
                       and claiming.exception() is None else None)
            if claimed is not None and claimed.turn_id:
                self._undispatched_turns.add(claimed.turn_id)
            raise
        if record.status in DELIVERY_SETTLED:
            # Control refusals and already-consumed protocol identities may
            # settle at claim time. Never dispatch a terminal receipt again.
            return True
        if record.status == "STEERING":
            with log_context(bot=record.target_bot_id, task=record.task_id):
                await self._steer(record)
        else:
            # A fallback turn runs for its whole duration. Holding the target's
            # drain open for it would hide later deliveries until the turn ends,
            # so they could never steer into it (TASK-1067). The claim already
            # serializes the target; the stream runs as its own tracked task.
            with log_context(req=delivery_run_request_id(record.id), bot=record.target_bot_id, task=record.task_id):
                task = asyncio.create_task(
                    self._dispatch(record), name=f"inter-bot-dispatch:{record.id}"
                )
            self._dispatch_tasks.add(task)
            self._dispatch_records[task] = record
            task.add_done_callback(self._dispatch_done)
        return True

    async def _drop_stale_task_notices(self, target_bot_id: str) -> None:
        """TASK-4062, TASK-4685: no turn starts for a restart, release or review notice
        whose card has moved on. A failure leaves the notices queued, to run as before."""
        from ..task_chain.event_notices import drop_stale
        from ..task_chain.review_notice import drop_stale_reviews

        try:
            changed = [*await self._db(drop_stale, self.store, target_bot_id),
                       *await self._db(drop_stale_reviews, self.store, target_bot_id)]
        except Exception:
            logger.exception("could not check queued task notices for %s", target_bot_id)
            return
        for record in changed:
            await self._emit(record)
            if record.status not in DELIVERY_SETTLED:
                self.wake(record.target_bot_id)  # it moved to the card's new owner

    def _dispatch_done(self, task: asyncio.Task) -> None:
        self._dispatch_tasks.discard(task)
        self._dispatch_records.pop(task, None)
        if not task.cancelled() and task.exception():
            logger.error("inter-bot fallback dispatch failed", exc_info=task.exception())
        self._wake_event.set()

    async def _commit(self, action, *args, **kwargs) -> DeliveryRecord | None:
        """Run one store action and announce the row it changed; None if it lost its claim."""
        changed = await self._db(action, *args, **kwargs)
        if changed:
            await self._emit(changed)
        return changed

    async def _steer(self, record: DeliveryRecord) -> None:
        from ..delivery.control_lane import ControlSteerFailure, DeliveryControlGrant
        from ..sessions.private_prompts import PRIVATE_PROMPTS, PrivatePromptLost
        from ..delivery.system_gate_admission import SteerGateRefused

        # TASK-1431: a control row steers under its delivery grant, and a miss
        # settles there; it never falls back to a turn.
        control = DeliveryControlGrant.of(record)
        claim_token = record.claim_token or ""
        payload = await self._db(self.store.payload, record.id) or {}
        try:
            payload = PRIVATE_PROMPTS.restore(payload)
        except PrivatePromptLost as exc:
            await self._commit(self.store.fail_claim, record.id, claim_token, str(exc))
            return
        user_id = await asyncio.to_thread(resolve_delivery_user, self.service.config, payload.get("user"))
        # TASK-1251: the claimed row names the steer RPC this attempt uses.
        steer = SteerGeneration.of(record)
        heartbeat = asyncio.create_task(
            self._heartbeat(record.id, claim_token),
            name=f"inter-bot-steer-heartbeat:{record.id}",
        )
        try:
            response = await self._send_steer(record, payload, user_id, steer, control)
            await self._settle_steer_response(record, response, control)
        except SteerGateRefused as refused:
            # A live system gate refused before any RPC (TASK-1233). Not an
            # attempt, and the steer target is kept: the claim gate holds the
            # row until release, then the same target is steered or, if its
            # run ended meanwhile, the usual fallback applies. TASK-2773: a
            # generation this attempt was first to claim goes back unsent, so
            # an auto row checks the turn's card again before steering it.
            await self._commit(
                self.store.requeue, record.id, claim_token, str(refused.detail),
                delay_seconds=self.TARGET_BUSY_REQUEUE_SECONDS,
                refund_attempt=True,
                metadata_merge=unclaim((await self._db(self.store.get, record.id) or record).metadata),
            )
        except Exception as exc:
            error = str(getattr(exc, "detail", None) or exc or exc.__class__.__name__)
            if control is not None:
                await self._commit(ControlSteerFailure.settle, self.store, record, error)
            else:
                await self._settle_failed_steer(record, steer, error)
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    async def _send_steer(self, record: DeliveryRecord, payload: dict, user_id: str,
                          steer: SteerGeneration, control):
        """Put the message into the turn its claim names, exactly as the composer does."""
        from ..calls.handover import with_handover_note
        from ..delivery.reply_channel import delivery_reply_channel_note
        from .steer_turn import ChatSteerRequest, steer_active_turn

        send_now = _is_send_now(record)
        # Registry and tag reads are synchronous DB work; keep them off the loop.
        wire_suffix = await self._db(delivery_reply_channel_note, record)
        wire_suffix = await self._db(
            with_handover_note, payload.get("call_handover"), record.target_bot_id, wire_suffix)
        return await steer_active_turn(
            self.service,
            ChatSteerRequest(
                turn_id=record.target_turn_id or "",
                message=str((payload.get("messages") or [{}])[-1].get("content") or record.message),
                message_id=record.user_message_id,
                bot_id=record.target_bot_id,
                user_id=user_id,
                session_id=(payload.get("session_id")
                            if send_now or payload.get("voice_input")
                            or payload.get("user_text_steer") else None),
                # Bot deliveries never kill running tools (TASK-934); only
                # the user's own Send now (TASK-1749, decided per run) or
                # Interrupt now (TASK-4895) may.
                priority="now" if _interrupts(record) else "next",
                # Always named, never dropped (TASK-5031): a steer that can't take
                # them is refused, and the message gets a turn of its own.
                attachment_ids=_queued_steer_attachments(payload),
            ),
            steer_request_id=steer.request_id, author=record.author,
            wire_suffix=wire_suffix, control=control,
            content_delivery_id=record.id,
            **({"send_now_delivery_id": record.id} if send_now else {}),
            **({"spoken": True} if payload.get("voice_input") else {}),
        )

    async def _settle_steer_response(self, record: DeliveryRecord, response, control) -> None:
        """Move the row on after the steer route answered without an error."""
        from ..delivery.control_lane import ControlSteerFailure

        claim_token = record.claim_token or ""
        if response.ok:
            await self._db(self.store.mark_transport_accepted, record.id, claim_token)
        if response.ok and response.persisted:
            if control is None and not _interrupts(record):
                # TASK-2480: accepted is not delivered. The row waits STEERING
                # (claim released) until the command's own ``started``.
                await self._commit(self.store.park_accepted_steer, record.id, claim_token)
            else:
                await self._commit(self.store.mark_delivered, record.id, claim_token,
                                   response_model=None, response_chars=0)
            return
        if control is not None:
            await self._commit(ControlSteerFailure.settle, self.store, record,
                               response.detail or "steer_not_persisted")
            return
        current = await self._db(self.store.get, record.id) or record
        if current.attempt_count >= current.max_attempts:
            await self._commit(
                self.store.fail_claim, record.id, claim_token,
                "steered_persistence_failed: accepted by run but not saved; do not resend")
        else:
            # Keep the accepted target and generation: retry persistence,
            # never replay the accepted message as a new turn.
            await self._commit(self.store.requeue, record.id, claim_token, response.detail,
                               delay_seconds=_retry_delay(current, cap=30.0))

    async def _settle_failed_steer(self, record: DeliveryRecord, steer: SteerGeneration, error: str) -> None:
        """Hand a steer that raised back to the queue, or fail it once its attempts are spent."""
        target_turn_id = record.target_turn_id or ""
        current = await self._db(self.store.get, record.id) or record
        # TASK-5031: attachments are read before the bridge is asked, so failing there says
        # nothing about an earlier attempt under this id, which may have reached the run.
        accepted = current.transport_accepted_at is not None or (
            error == STEER_ATTACHMENT_UNRESOLVED and not unclaim(current.metadata))
        not_ready_count = steer.not_ready_count_for(target_turn_id)
        action = self._steer_failure_action(
            error,
            accepted=accepted,
            target_open=(
                not accepted and error in BRIDGE_RUN_NOT_READY
                and await self._db(self._steer_target_open, target_turn_id)
            ),
            not_ready_count=not_ready_count,
        )
        if action == "wait_ready_next_generation":
            # TASK-1251: the target turn is still open but its run has not
            # registered with the bridge yet. Generation k definitively did
            # not reach a run, so the next claim steers the same target
            # under a fresh RPC id; retrying k would only re-read its
            # cached rejection. Not a delivery attempt.
            error = f"steer target not ready: {error} (generation {steer.generation})"
            requeue = {"delay_seconds": SteerGeneration.backoff_seconds(not_ready_count + 1),
                       "refund_attempt": True,
                       "metadata_merge": steer.advance(not_ready_target=target_turn_id)}
        elif action == "fallback":
            # Steer RPC k proved it did not reach the target's run. Clear
            # that stale target exactly once; the next locked claim will
            # steer whichever run is current (under generation k+1, so the
            # bridge's cached rejection of k is never replayed) or reserve
            # one idle fallback turn. The failed probe is not an attempt.
            # Ready at once (TASK-4933): a newer message must not start first,
            # and the claim itself waits out the run that refused it.
            requeue = {"delay_seconds": 0, "reject_steer_target": True, "refund_attempt": True,
                       "metadata_merge": steer.advance()}
        elif action == "wait_ready":
            # Turn metadata registration races its first tool/model work.
            # Waiting for agent_session_key must not consume the bounded
            # delivery attempt budget or prematurely dead-letter the message.
            # No RPC was published: hand back a generation this attempt
            # was first to claim (TASK-2773 same-card check on reclaim).
            requeue = {"delay_seconds": 1, "refund_attempt": True,
                       "metadata_merge": unclaim(current.metadata)}
        elif current.attempt_count >= current.max_attempts:
            await self._commit(self.store.fail_claim, record.id, record.claim_token or "", error)
            return
        else:
            # Timeouts and accepted-but-unpersisted steers retain the exact
            # target turn + steer generation, so the replay reuses the RPC id
            # the bridge may already have accepted. Replaying repairs message
            # persistence without issuing a second interrupt or idle turn.
            requeue = {"delay_seconds": _retry_delay(current, cap=30.0)}
        await self._commit(self.store.requeue, record.id, record.claim_token or "", error, **requeue)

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
        from ..sessions.private_prompts import PRIVATE_PROMPTS
        from ..sessions.private_attachments import InlineAttachmentLost, restore_inline_data

        claim_token = record.claim_token or ""
        payload = await self._db(self.store.payload, record.id)
        if not payload:
            await self._commit(self.store.fail_claim, record.id, claim_token, "delivery payload is missing")
            return
        try:
            payload = restore_inline_data(PRIVATE_PROMPTS.restore(payload))
        except InlineAttachmentLost as exc:
            # TASK-3360: never run a private turn without its text or file.
            await self._commit(self.store.fail_claim, record.id, claim_token, str(exc))
            return
        heartbeat = asyncio.create_task(
            self._heartbeat(record.id, claim_token),
            name=f"inter-bot-heartbeat:{record.id}",
        )
        drained = False
        try:
            riders = (await self._db(batch_riders, self.store.engine, record.id)
                      if record.metadata.get("batch_member_ids") else [])
            payload, batch_delivery_ids = _turn_payload(record, payload, riders)
            request = ChatCompletionRequest.model_validate(payload)
            request._internal_inter_bot_delivery_ids = batch_delivery_ids
            request._internal_batch_carrier_id = record.id
            if riders and record.author_entity_type == "user":
                request._internal_batch_others = [row for row in riders if not is_user_chat(row)]
            elif record.metadata.get("batch_other_ids"):
                request._internal_batch_others = await self._db(carried_others, self.store.engine, record.id)
            # TASK-2814: store writes run off the event loop.
            if not await self._accept_transport(record, claim_token):
                return
            await self._run_turn(record, request)
            drained = True
            await self._deliver_finished_turn(record)
        except DeliveryTargetBusy as exc:
            # save_turn, the turn's first write, refused it: another producer
            # won the target, or a system gate went live after the claim
            # (SystemGateRefused is a TargetBusy). Nothing reached the
            # transport, so this is no attempt and no acceptance; under a
            # gate the claim then holds the row until release (TASK-1233).
            await self._commit(
                self.store.requeue, record.id, claim_token, str(exc),
                delay_seconds=self.TARGET_BUSY_REQUEUE_SECONDS,
                clear_delivery_mode=True, refund_attempt=True,
            )
        except Exception as exc:
            if not drained:
                await self._await_turn_finalized(record.turn_id)
            await self._settle_failed_dispatch(record, payload, exc)
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    async def _run_turn(self, record: DeliveryRecord, request: ChatCompletionRequest) -> None:
        """Run the delivery's own turn to its end.

        No client is reading: live text, tools, persistence and turn_complete
        come from the turn's own worker.
        """
        started = False
        async for item in (await self.service.start_turn(request)).items():
            if not started and is_execution_item(item):
                # TASK-2480: the START attempt RAN.
                started = True
                try:
                    await self._db(self.store.note_start_started, record.id, record.claim_token or "")
                except Exception:
                    logger.exception("could not record STARTED for delivery %s", record.id)
        await self._await_turn_finalized(record.turn_id)

    async def _deliver_finished_turn(self, record: DeliveryRecord) -> None:
        """Settle DELIVERED from the turn's own row; raises what that row says went wrong."""
        turn = await self._db(self.service._turn_log_store.get_turn, record.turn_id)
        if turn is None or turn.ended_at is None:
            # TASK-1148: never mask a recorded terminal cause behind the
            # generic message; say which state the turn row was left in.
            raise RuntimeError(self._unfinalized_turn_error(record.turn_id, turn))
        if turn.status not in TURN_SUCCEEDED or turn.error_text:
            raise RuntimeError(
                turn.error_text
                or f"streamed durable turn ended with status={turn.status}"
            )
        delivered = await self._db(
            self.store.mark_delivered, record.id, record.claim_token or "",
            response_model=turn.model, response_chars=len(turn.response_text or ""),
        )
        if delivered:
            await self._finish_delivered(delivered)

    async def _settle_failed_dispatch(self, record: DeliveryRecord, payload: dict, exc: Exception) -> None:
        """Settle or requeue a turn that raised, from what its rows prove happened."""
        from .session_lifecycle.recovery import NewSessionRecovery

        claim_token = record.claim_token or ""
        error = str(exc) or exc.__class__.__name__
        current = await self._db(self.store.get, record.id) or record
        turn_status, turn_ended_at = await self._db(self.store.turn_state, record.id)
        turn = await self._db(self.service._turn_log_store.get_turn, record.turn_id)
        turn_error = getattr(turn, "error_text", None) if turn else None
        succeeded = turn_ended_at is not None and turn_status in TURN_SUCCEEDED and not turn_error
        if turn_status in {"aborted", "cancelled", "cancelling"}:
            if await self._commit(self.store.cancel_stopped_claim, record.id, claim_token):
                return
            if turn_status in TURN_STOPPED:
                # TASK-1231B: a turn its bridge host killed while shutting
                # down gets one restart-retry child, committed with FAILED.
                failed, child = await self._db(
                    fail_claim_with_restart_retry, self.store, record, claim_token, error,
                )
                for changed in (failed, child):
                    if changed:
                        await self._emit(changed)
                return
        if current.transport_accepted_at is not None and not succeeded and NewSessionRecovery.is_reset({
            "session_policy": current.session_policy, "metadata_json": current.metadata,
            "payload_json": payload,
        }):
            def mark_ambiguous():
                with self.store.engine.begin() as conn:
                    return NewSessionRecovery.mark_ambiguous(
                        conn, delivery_id=record.id, claim_token=claim_token,
                        reason=f"accepted reset outcome is ambiguous: {error}",
                    )

            await self._commit(mark_ambiguous)
        elif self._is_context_overflow(error):
            # A run's turn is never replayed, so sending it again can't help.
            await self._commit(
                self.store.fail_claim, record.id, claim_token,
                "context overflow: the message did not fit in the bot's context window")
        elif succeeded:
            delivered = await self._db(self.store.mark_delivered, record.id, claim_token,
                                       response_model=None, response_chars=0)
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
            or not (turn_status in (None, "reserved") or _reattaches(current, payload))
        ):
            # TASK-3843: say it as chat does when the model was the cause.
            failure = failure_in(getattr(turn, "response_text", None))
            await self._commit(self.store.fail_claim, record.id, claim_token,
                               failure.message if failure else shown_error(error))
        else:
            await self._commit(self.store.requeue, record.id, claim_token, error,
                               delay_seconds=_retry_delay(current, cap=60.0))

    async def _finish_delivered(self, record: DeliveryRecord) -> None:
        """A delivered reset still needs an exact app-authored receipt.

        While its reply is still on the way into history, the receipt sweep
        owns it and announces the delivery with its receipt.
        """
        from .session_lifecycle.policy_receipt import RESET_POLICIES
        from .session_lifecycle.recovery import NewSessionRecovery
        from .session_lifecycle.reset_proof import ReceiptPending

        raw = record.metadata.get("new_session_intent")
        typed = isinstance(raw, dict) and raw.get("origin") == "chat_command"
        if not typed and record.session_policy not in RESET_POLICIES:
            await self._emit(record)
            return
        try:
            settled = await asyncio.to_thread(NewSessionRecovery.settle_receipt, self.store.engine, record)
        except ReceiptPending:
            return
        except Exception as exc:
            logger.exception("reset receipt verification failed: %s", record.id)
            settled = await asyncio.to_thread(
                NewSessionRecovery.fail_missing_receipt, self.store.engine, record.id,
                f"checking it failed ({type(exc).__name__})",
            )
        if settled is None:
            # A concurrent receipt may have won the row lock; otherwise a DB
            # outage leaves this state unresolved for the next recovery sweep.
            settled = await self._db(self.store.get, record.id)
            if settled is None or not settled.metadata.get("new_session_receipt"):
                raise RuntimeError(f"reset receipt could not be settled: {record.id}")
        await self._emit(settled)

    LEASE_RENEW_INTERVAL_SECONDS = 60
    LEASE_RENEW_RETRY_SECONDS = 10

    async def _heartbeat(self, delivery_id: str, claim_token: str) -> None:
        """Renew the claim until it is no longer ours; a failed renewal retries sooner."""
        renewals = FailureLog(f"Renewing the claim on {delivery_id}", logger)
        wait = self.LEASE_RENEW_INTERVAL_SECONDS
        while True:
            await asyncio.sleep(wait)
            # The transaction and commit can wait on PostgreSQL. The same
            # claim token fences an in-flight renewal against terminalization.
            try:
                if not await asyncio.to_thread(self.store.renew_lease, delivery_id, claim_token):
                    return
            except Exception as exc:  # noqa: BLE001 - the lease outlasts several retries
                renewals.failed(exc)
                wait = self.LEASE_RENEW_RETRY_SECONDS
                continue
            renewals.succeeded()
            wait = self.LEASE_RENEW_INTERVAL_SECONDS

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
        return bool(turn is not None and turn.ended_at is None and turn.status in TURN_OPEN)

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
        """Publish a row's lifecycle event, and those of the rows its turn carries.

        A database trigger moves an inbox batch's followers with their head, so
        no other code sees them change. Unannounced, each stayed in the chat as
        a message still waiting (TASK-4269).
        """
        from ..delivery.batch import followers_of

        await self._emit_one(record)
        try:
            followers = await self._db(followers_of, getattr(self.store, "engine", None), record.id)
        except Exception:
            logger.warning("could not read the batch of delivery %s", record.id, exc_info=True)
            return
        for follower in followers:
            await self._emit_one(follower)

    async def _emit_one(self, record: DeliveryRecord) -> None:
        # TASK-1308: logged before the Redis checks, so a missing or failing
        # subscriber can't drop it.
        log_delivery_event(record)
        subscriber = self.service._redis_subscriber
        if subscriber is None:
            return
        if record.status in DELIVERY_SETTLED:
            await shorten_settled_runs(self.service, [delivery_run_request_id(record.id)])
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
        if record.message_kind == topic_reports.KIND:
            # The report's page says whether its request waits, runs or was cancelled (TASK-4786).
            try:
                await self._db(topic_reports.request_moved, self.service, record.id)
            except Exception:
                logger.warning("could not show where report request %s stands", record.id, exc_info=True)
        if record.author_entity_type == "user" and record.metadata.get("batch_id"):
            # TASK-2109: the dashboard's fan-out dialog waits on this instead of
            # polling each row; the frame above goes to a stream it can't read.
            from .state_events import DELIVERIES, publish_state_changed

            await publish_state_changed(self.service, [DELIVERIES])
