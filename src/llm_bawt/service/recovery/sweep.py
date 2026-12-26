"""The startup recovery check (TASK-1232 Phase 2).

One procedure, run once per process: when this process takes dispatcher
leadership at startup, after the dispatcher's first ``recover_expired``
(``StartupRecoveryCheck``, the dispatcher's ``StartupCheck``). It never runs
on a timer. Turns the last process left running are not its business: the
terminal recovery pump (``turn_terminal_pump``) follows or ends each one.
``RecoverySweep.run`` is also callable directly; no HTTP route calls it yet. A mutating pass holds this process's ``asyncio.Lock`` and a
PostgreSQL advisory transaction lock for its whole run; a pass that finds
either busy skips and reports ``busy``. A dry run takes no lock and changes
nothing.

``purge_ops`` is never a default step: only an explicit
``run(purge_ops=True)`` runs it. The startup check never passes it.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text as sa_text

from .audit import RunStamp
from .base import Plan, RecoveryStep, StepReport, SweepScope
from .maintenance import CancelledContinuationsStep, PostCheckStep, UnresolvedToolsStep
from .purge_ops import publish_purge_resolutions, purge_ops
from .reservations import OrphanedReservationsStep
from .stop_swept import StopSweptSteersStep

logger = logging.getLogger(__name__)

RECOVERY_LOCK_KEY = "llm-bawt:recovery-sweep"


class PurgeOpsStep(RecoveryStep):
    """Explicit-only wrapper (``run(purge_ops=True)``): one transaction, not per candidate."""

    name = "purge_ops"

    async def detect(self, scope: SweepScope) -> list[dict[str, Any]]:
        return []

    async def plan(self, scope: SweepScope, candidate: dict[str, Any]) -> Plan:
        return Plan(None)

    async def run(self, scope: SweepScope) -> StepReport:
        result = await asyncio.to_thread(purge_ops, scope.engine, stamp=scope.stamp, dry_run=scope.dry_run)
        if not scope.dry_run:
            await publish_purge_resolutions(
                scope.engine, [row["id"] for row in result["approvals"] + result["unrecallable"]])
        report = StepReport(self.name)
        rows = result["approvals"] + result["jobs"]
        report.found = rows + result["unrecallable"]
        (report.planned if scope.dry_run else report.done).extend(rows)
        report.ambiguous = [{**row, "why": "continuation already dispatching or delivered"}
                            for row in result["unrecallable"]]
        return report


class SweepLock:
    """One pass's hold on the database-wide sweep lock.

    Cancelling a pass doesn't stop the thread that is still acquiring, so
    ``release`` may come first; ``acquire`` then gives up what it won.
    """

    def __init__(self, engine):
        self._engine = engine
        self._mutex = threading.Lock()
        self._conn = None
        self._released = False

    def acquire(self) -> bool:
        conn = self._connect_and_lock()
        if conn is None:
            return False
        with self._mutex:
            if not self._released:
                self._conn = conn
                return True
        conn.close()
        return False

    def release(self) -> None:
        with self._mutex:
            self._released = True
            conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()  # rolls back, which ends the transaction-level lock

    def _connect_and_lock(self):
        conn = self._engine.connect()
        try:
            conn.begin()
            if conn.dialect.name == "postgresql":
                if not conn.execute(
                    sa_text("SELECT pg_try_advisory_xact_lock(hashtext(:key))"), {"key": RECOVERY_LOCK_KEY},
                ).scalar():
                    conn.close()
                    return None
                # This transaction only holds the lock, so it is idle for the whole
                # pass; a slow one was ended midway by the 30 s limit (TASK-4364).
                conn.execute(sa_text("SET LOCAL idle_in_transaction_session_timeout = 0"))
                conn.detach()  # held while the steps take their own, so it must not occupy a pool slot
            return conn
        except BaseException:
            conn.close()
            raise


class RecoverySweep:
    # ``stop_swept_steers`` (TASK-3437) queues steers a Stop withdrew just before
    # the restart.
    DEFAULT_STEPS = ("stop_swept_steers", "reservations", "continuations", "unresolved_tools", "post_check")

    def __init__(self, engine, *, started_at: datetime | None = None):
        """``started_at``: when this process started."""
        self.engine = engine
        self.started_at = started_at or datetime.now(timezone.utc)
        self._steps: dict[str, RecoveryStep] = {step.name: step for step in (
            StopSweptSteersStep(started_at=self.started_at), OrphanedReservationsStep(),
            CancelledContinuationsStep(), UnresolvedToolsStep(), PostCheckStep(),
        )}
        self._lock = asyncio.Lock()

    @property
    def step_names(self) -> tuple[str, ...]:
        return tuple(self._steps)

    async def run(self, *, dry_run: bool, steps: list[str] | None = None, bots: list[str] | None = None,
                  purge_ops: bool = False, actor: str = "recovery_sweep") -> dict[str, Any]:
        unknown = sorted(set(steps or ()) - set(self._steps))
        if unknown:
            raise ValueError(f"unknown recovery steps: {unknown}")
        selected = [self._steps[name] for name in (steps or self.DEFAULT_STEPS)]
        if purge_ops:
            selected.insert(0, PurgeOpsStep())
        scope = SweepScope(engine=self.engine, now=datetime.now(timezone.utc), dry_run=dry_run,
                           bots=frozenset(bots) if bots else None, stamp=RunStamp.new(actor))
        if dry_run:
            return await self._run_steps(scope, selected)
        if self._lock.locked():
            return {"dry_run": False, "busy": True, "steps": []}
        async with self._lock:
            lock = SweepLock(self.engine)
            try:
                if not await asyncio.to_thread(lock.acquire):
                    return {"dry_run": False, "busy": True, "steps": []}
                return await self._run_steps(scope, selected)
            finally:  # shielded: a second cancel must not drop a release still waiting for a thread
                await asyncio.shield(asyncio.to_thread(lock.release))

    async def _run_steps(self, scope: SweepScope, steps: list[RecoveryStep]) -> dict[str, Any]:
        reports = []
        for step in steps:
            try:
                reports.append((await step.run(scope)).to_dict())
            except Exception as exc:  # one broken step never hides the others' results
                logger.exception("recovery step %s failed", step.name)
                reports.append({**StepReport(step.name).to_dict(), "error": f"{type(exc).__name__}: {exc}"})
        result = {"dry_run": scope.dry_run, "busy": False, "at": scope.now.isoformat(),
                  **scope.stamp.as_dict(), "steps": reports}
        counts = {r["step"]: {k: len(r[k]) for k in ("done", "ambiguous", "raced")} for r in reports}
        # Changes are worth a warning; anything else stays at debug (the
        # returned report carries it in full, and the startup check logs its
        # own summary).
        if not scope.dry_run and any(r["done"] or r.get("error") for r in reports):
            logger.warning("recovery sweep %s changed state: %s", scope.stamp.run_id, counts)
        else:
            logger.debug("recovery sweep %s: %s", scope.stamp.run_id, counts)
        return result


class StartupRecoveryCheck:
    """The dispatcher's ``StartupCheck``: every default step, once, at startup.

    Idempotent: every step re-checks under its own fence, so a second run
    finds only what is still stuck. It always leaves one INFO line, so every
    boot shows what the check found and changed."""

    ACTOR = "recovery_startup"

    def __init__(self, sweep: RecoverySweep):
        self.sweep = sweep

    async def run_at_startup(self) -> dict[str, Any]:
        result = await self.sweep.run(dry_run=False, actor=self.ACTOR)
        if result.get("busy"):
            logger.info("startup recovery check skipped: another pass holds the sweep")
            return result
        summary = {step["step"]: {key: len(step[key]) for key in ("found", "done", "ambiguous", "raced")}
                   | ({"error": step["error"]} if step.get("error") else {})
                   for step in result["steps"]}
        logger.info("startup recovery check %s: %s", result.get("sweep_run_id"), summary)
        return result
