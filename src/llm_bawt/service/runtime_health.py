"""Read-only capability health for the app-owned delivery and scheduling loops."""
from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from datetime import UTC, datetime
import logging
import time

from .health_checks import DEGRADED, DOWN, OK, _check
from ..utils.error_text import FailureLog, internal_error_detail, names_infrastructure

log = logging.getLogger(__name__)


class LoopHealth:
    """One background loop: its task, its last sweep and its outage log.

    Records actual completed sweeps, not a timer claiming the worker is alive.
    """

    def __init__(self, name: str = "Background sweep"):
        self.name = name
        self.last_success = time.monotonic()
        self.error: str | None = None
        self.task: asyncio.Task | None = None
        self.off: str | None = None
        self._failures = FailureLog(name, log)

    def succeeded(self):
        self.last_success = time.monotonic()
        self.error = None
        self._failures.succeeded()

    def failed(self, exc: Exception):
        """Record a failed sweep and log it, once per outage."""
        ref = self._failures.failed(exc)
        # Shown in /v1/health/checks: a DB/Redis driver error stays in the log.
        self.error = f"{type(exc).__name__}: " + (
            internal_error_detail(exc, "Sweep failed", ref) if names_infrastructure(exc) else str(exc))

    def _ended(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        if (exc := task.exception()) is not None:
            log.error("Background loop %s stopped", self.name, exc_info=exc)
            self.error = f"stopped on {type(exc).__name__}"
        elif isinstance(result := task.result(), str):
            self.off = result
            log.info("Background loop %s is off: %s", self.name, result)
        else:
            log.error("Background loop %s ended without a reason", self.name)

    def problem(self) -> tuple[str, str] | None:
        """This loop's (status, reason), or None while it runs or is off on purpose."""
        if self.off is not None:
            return None
        if self.task is None or self.task.done():
            return DOWN, self.error or "not running"
        return (DEGRADED, f"last pass failed: {self.error}") if self.error else None

    def check(self, name, task, *, stale_seconds):
        if task is None or task.done():
            return _check(name, DOWN, "worker task is not running")
        if self.error:
            return _check(name, DEGRADED, f"last sweep failed: {self.error}")
        age = time.monotonic() - self.last_success
        if age > stale_seconds:
            return _check(name, DEGRADED, f"no completed sweep for {int(age)}s (busy or stalled)")
        return _check(name, OK)


_loops: dict[str, LoopHealth] = {}


def start_loop(name: str, loop: Coroutine, health: LoopHealth | None = None) -> asyncio.Task:
    """Start one of the app's endless loops; /v1/health/checks reports it from then on.

    A loop that has nothing to do here returns the reason as text. Any other
    end is logged and reported as down. Pass ``health`` to a loop that records
    its own passes.
    """
    health = _loops[name] = health or LoopHealth(name)
    health.task = asyncio.create_task(loop, name=name)
    health.task.add_done_callback(health._ended)
    return health.task


def this_loop() -> LoopHealth:
    """The record of the loop now running, for noting its passes.

    A loop run directly (a test, a one-off) gets one that nothing reports.
    """
    task = asyncio.current_task()
    return next((health for health in _loops.values() if health.task is task), None) or LoopHealth()


async def stop_loops() -> None:
    """Cancel every started loop and wait for each to unwind."""
    tasks = [health.task for health in _loops.values() if health.task is not None]
    _loops.clear()
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def check_loops() -> dict:
    problems = [(name, *problem) for name, health in _loops.items() if (problem := health.problem())]
    if not problems:
        off = [name for name, health in _loops.items() if health.off is not None]
        return _check("background.loops", OK, f"{len(_loops) - len(off)} running"
                      + (f"; off: {', '.join(off)}" if off else ""))
    status = DOWN if any(status == DOWN for _, status, _ in problems) else DEGRADED
    return _check("background.loops", status, "; ".join(f"{name}: {reason}" for name, _, reason in problems))


class RuntimeHealthChecks:
    def __init__(self, service):
        self.service = service

    def deliveries(self, now=None):
        dispatcher = getattr(self.service, "_inter_bot_dispatcher", None)
        if dispatcher is None or dispatcher.store.engine is None:
            return _check("deliveries.queue", DOWN, "delivery dispatcher/database unavailable")
        leader = dispatcher._leader_task
        if leader is None or leader.done():
            return _check("deliveries.queue", DOWN, "delivery leadership task is not running")
        # Health describes live work, not historical terminal request failures.
        # Failed deliveries remain available in delivery history for diagnosis.
        # The whole queue is read, not the newest page. Future backoffs are
        # intentional waits; active work is only suspect after its lease expires.
        from .delivery_queue_health import DeliveryQueueHealth

        return DeliveryQueueHealth(dispatcher.store.engine).check(now or datetime.now(UTC))

    def scheduler(self):
        if not self.service.config.SCHEDULER_ENABLED:
            return [_check("scheduler", OK, "disabled by configuration")]
        scheduler = getattr(self.service, "_scheduler", None)
        if scheduler is None or not scheduler._running:
            return [_check("scheduler", DOWN, "enabled but scheduler is not running")]
        # Maintenance intentionally awaits model work; a delayed full sweep is
        # degradation, not proof the task is dead. Prompt cadence is independent.
        checks = [scheduler.maintenance_health.check(
            "scheduler.maintenance", scheduler._task,
            stale_seconds=max(900, scheduler.check_interval * 4),
        )]
        if scheduler._prompt_sweep is not None:
            checks.append(scheduler.prompt_health.check(
                "scheduler.prompts", scheduler._prompt_task, stale_seconds=120,
            ))
        return checks
