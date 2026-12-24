"""Independent DB reconciliation/queued-dispatch pump.

Run in its own container using the app image and configuration; one-shot action
workers never load this module or receive database credentials. Multiple pumps
are safe (conditional claims), though a single configured replica is sufficient.

It also admits approved MCP ``ops_run`` requests into durable jobs
(TASK-1220, :mod:`.approved_admission`); the app only records the decision.
It makes quiesce jobs terminal; their receipts are pushed by the app, which
owns the delivery dispatcher (TASK-1233 (f), service/ops_receipt_outbox.py).

It is also the only dispatcher (TASK-1169 S3): the app admits a job QUEUED and
its commit notifies ``ops_job_created``, which wakes this loop at once; the
interval is the fallback when the listener is down.
"""
from __future__ import annotations

import logging
import math
import os
import select
import time
from functools import partial
from threading import Event

from .approved_admission import ApprovedOpsAdmission
from .health_state import ExecutorModeSample, HealthSample
from .service import OpsService
from .store import JOB_CREATED_CHANNEL

# Fixed, credential-free readiness reason; the fix is docs/OPERATIONS_RUNNER.md step 3.
SCHEMA_STALE_REASON = "database schema is newer than this reconciler image; rebuild and repin it"
SCHEMA_PROBE_TIMEOUT_MS = 2000

logger = logging.getLogger(__name__)


class IntervalWaiter:
    """Waits the full interval (or until stop)."""

    def wait(self, stop: Event, timeout: float) -> bool:
        stop.wait(timeout)
        return False

    def close(self):
        pass


class JobCreatedWaiter:
    """Returns early when a job is created (``LISTEN ops_job_created``).

    The listen connection is its own, detached from the pool and autocommit,
    so it never holds a pool slot or a transaction open. Any listener failure
    is logged, the connection dropped and the rest of the interval waited out;
    the next wait reconnects. A missed notify costs at most one interval.
    """

    SLICE_SECONDS = 0.5

    def __init__(self, engine, *, channel: str = JOB_CREATED_CHANNEL):
        self.engine = engine
        self.channel = channel
        self._conn = None
        #: Payloads (job ids) drained so far, newest last; bounded, for tests.
        self.received: list[str] = []

    def _connect(self):
        raw = self.engine.raw_connection()
        # Take the driver connection first: detach() clears the pool's handle.
        conn = raw.driver_connection
        raw.detach()
        conn.autocommit = True
        with conn.cursor() as cursor:
            cursor.execute(f"LISTEN {self.channel}")
        return conn

    def _drain(self) -> bool:
        self._conn.poll()
        woke = False
        while self._conn.notifies:
            self.received.append(self._conn.notifies.pop(0).payload)
            woke = True
        del self.received[:-100]
        return woke

    def wait(self, stop: Event, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        try:
            if self._conn is None:
                self._conn = self._connect()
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
        except Exception:  # noqa: BLE001 - the interval is the fallback
            logger.exception("ops job-created listener failed; falling back to the reconcile interval")
            self.close()
            stop.wait(max(0.0, deadline - time.monotonic()))
            return False

    def close(self):
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001 - already broken
                pass


class OpsReconciler:
    def __init__(self, service: OpsService, *, interval=5.0, batch_size=100,
                 admission: ApprovedOpsAdmission | None = None, waiter=None):
        self.service = service
        self.interval = interval
        self.batch_size = batch_size
        self.offset = 0
        self.admission = admission
        self.waiter = waiter or IntervalWaiter()
        self._observed_revision = None
        self._schema_verdict = False

    def _schema_stale(self) -> bool:
        """True when the database is at an Alembic revision this baked source
        does not know (the app applied a newer migration). Checked every cycle,
        not only when a job path happens to read it, so readiness stays down
        until the reconciler is rebuilt and repinned (TASK-3073)."""
        engine = getattr(getattr(self.service, "store", None), "engine", None)
        if engine is None or engine.dialect.name != "postgresql":
            return False
        from sqlalchemy import text
        from ..utils.alembic_state import VERSION_TABLE, AlembicStateError, read_revision
        try:
            with engine.connect() as conn, conn.begin():
                # Bounded so a lock on the version table (schema maintenance)
                # can't hold the job pump for the engine's long statement timeout.
                conn.execute(text(f"SET LOCAL lock_timeout = '{SCHEMA_PROBE_TIMEOUT_MS}ms'"))
                conn.execute(text(f"SET LOCAL statement_timeout = '{SCHEMA_PROBE_TIMEOUT_MS}ms'"))
                observed = tuple(r[0] for r in conn.execute(text(f"SELECT version_num FROM {VERSION_TABLE}")))
                if observed == self._observed_revision:
                    return self._schema_verdict
                try:
                    read_revision(conn)
                    verdict = False
                except AlembicStateError:
                    verdict = True
                self._observed_revision, self._schema_verdict = observed, verdict
                return verdict
        except Exception:  # noqa: BLE001 - DB liveness has its own health check
            # Probe unavailable (timeout, lock, outage): keep the last verdict.
            return self._schema_verdict

    def tick(self, progress=None):
        # Each half runs even when the other fails; the cycle reports the first
        # failure afterwards so the loop's health sample turns degraded.
        failure = None
        count = 0
        try:
            count = self.service.reconcile_active_jobs(limit=self.batch_size, offset=self.offset, progress=progress)
            # Jobs may leave the active set while paginating. Cycle back to zero
            # after the final page; skipped shifted rows are seen on the next cycle.
            self.offset = self.offset + count if count == self.batch_size else 0
        except Exception as exc:
            failure = exc
        if self.admission is not None:
            try:
                self.admission.admit_due()
            except Exception as exc:
                failure = failure or exc
        if failure is not None:
            raise failure
        return count

    def _publish_process_health(self, health, sampled):
        """Only this pump owns the live child table; collectors do not."""
        try:
            executor = self.service.executors().get("docker")
            if executor is None:
                return
            live, bound, oldest, pinned = executor.process_health()
            health.publish_mode("process", ExecutorModeSample(
                sampled, "ok" if pinned else "down",
                None if pinned else "process interpreter image is not pinned",
                live_children=live, bound=bound, oldest_started=oldest))
        except Exception:
            health.publish_mode("process", ExecutorModeSample(
                sampled, "down", "process worker observation unavailable"))

    def run(self, stop=None, health=None):
        stop = stop or Event()
        try:
            while not stop.is_set():
                sampled = health.sample_time() if health else None
                try:
                    self.tick(partial(health.confirm, "reconciler.loop") if health else None)
                    stale = self._schema_stale()
                    if health:
                        health.publish("reconciler.loop", HealthSample(
                            sampled, "degraded" if stale else "ok", SCHEMA_STALE_REASON if stale else None))
                except Exception:
                    logger.exception("ops reconciliation cycle failed; durable jobs remain pending")
                    if health:
                        reason = SCHEMA_STALE_REASON if self._schema_stale() else "reconciliation cycle failed"
                        health.publish("reconciler.loop", HealthSample(sampled, "degraded", reason))
                finally:
                    if health:
                        self._publish_process_health(health, sampled)
                self.waiter.wait(stop, self.interval)
        finally:
            self.waiter.close()


def main():
    from .control_protocol import CONTROL_PORT
    from .health_http import OpsHealthServer
    from .health_runtime import OpsHealthRuntime

    from ..shared.logfmt import configure_logging

    configure_logging("ops")  # standard one-line format (TASK-2225)
    from . import secret_exports
    from ..service.providers import crypto

    if secret_exports.read_dir() is not None:
        # TASK-2386: this process reads the app's exports and holds no master
        # key; it must never mint one of its own.
        crypto.refuse_generation_when(lambda: True)
    # Bound a connect to an unreachable database (no RST) so the storage
    # producer keeps publishing "down" instead of going silent for ~2 minutes
    # and tripping the wedge watchdog through an outage (TASK-1991).
    os.environ.setdefault("PGCONNECT_TIMEOUT", "10")
    interval = float(os.getenv("LLM_BAWT_OPS_RECONCILE_INTERVAL", "5"))
    if not math.isfinite(interval) or interval < 1:
        raise ValueError("LLM_BAWT_OPS_RECONCILE_INTERVAL must be finite and at least 1 second")
    runtime = OpsHealthRuntime(interval=interval, control_address=("0.0.0.0", CONTROL_PORT))
    # Uvicorn owns SIGTERM/SIGINT in the main thread. Its FastAPI lifespan
    # starts and closes the fixed producers plus the separate control listener.
    try:
        OpsHealthServer(runtime.state, lifespan=runtime.lifespan).run()
    finally:
        runtime.close()  # also release the control socket if health bind fails


if __name__ == "__main__":
    main()
