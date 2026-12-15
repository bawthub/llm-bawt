"""Tell people once when a test run has waited too long for memory (TASK-3262).

A test run admitted by free host memory can sit for many minutes before any
container starts. Its worker publishes why (``progress`` on the job row, see
:func:`.test_run.describe_wait`); this sender, from the app's ops outbox loop,
sends one notice to the job's caller and one to the first coordinator once any
of its units has waited :data:`NOTICE_AFTER_SECONDS`, naming the test runs
holding memory and the RAM held by tmpfs files (``Shmem``).

Exactly once: each delivery's idempotency key is ``ops-wait:<job>:<bot>``, so
a repeat pass enqueues nothing new.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable

from sqlalchemy import text

from ..bot_identities import SYSTEM_BOT_ID
from .models import JOB_RUNNING

logger = logging.getLogger(__name__)

NOTICE_AFTER_SECONDS = 300

MESSAGE = (
    "[Ops notice: a test run has been waiting for host memory for {minutes} min and has not "
    "started. {message}. Test runs holding memory: {holders}. RAM held by tmpfs files "
    "(echo /tmp is RAM): {shmem}. If any of that is yours (scratch under /tmp, leftover "
    "processes), free it; the run starts on its own when memory frees. Do not resubmit it.]"
)


class WaitNoticeSender:
    def __init__(self, engine, deliveries, *, coordinators: Callable[[], list[str]], on_enqueued=None):
        self.engine = engine
        self.deliveries = deliveries
        self.coordinators = coordinators
        self.on_enqueued = on_enqueued
        self._sent: set[str] = set()

    def deliver_due(self) -> list[str]:
        with self.engine.connect() as conn:
            rows = conn.execute(text(
                "SELECT id, caller_bot_id, progress_json FROM ops_jobs"
                " WHERE state = :running AND progress_json IS NOT NULL"), {"running": JOB_RUNNING}).all()
        sent = []
        for job_id, caller, raw in rows:
            if job_id in self._sent:
                continue
            try:
                waits = (json.loads(raw) or {}).get("waits") or []
            except ValueError:
                continue
            # Only memory waits: a CPU or queue wait gets no memory-cleanup advice.
            due = [w for w in waits if w.get("reason") == "memory"
                   and (w.get("waited_s") or 0) >= NOTICE_AFTER_SECONDS]
            if not due:
                continue
            wait = max(due, key=lambda w: w.get("waited_s") or 0)
            message = notice_text(wait)
            targets = [b for b in [caller, *self.coordinators()[:1]] if b]
            complete = True
            for bot_id in dict.fromkeys(targets):
                try:
                    sent.append(self._send(job_id, bot_id, message))
                except Exception:  # retried next pass; the durable key stops repeats
                    complete = False
                    logger.exception("ops wait notice failed for job %s -> %s", job_id, bot_id)
            if complete:
                self._sent.add(job_id)
        return sent

    def _send(self, job_id: str, bot_id: str, message: str) -> str:
        record, duplicate = self.deliveries.enqueue(
            sender_bot_id=SYSTEM_BOT_ID, target_bot_id=bot_id, message=message,
            idempotency_key=f"ops-wait:{job_id}:{bot_id}", message_kind="OPS_WAIT",
            on_gate="hold", metadata={"ops_job_id": job_id, "ops_wait": True},
            payload={"bot_id": bot_id, "user": None, "session_id": None,
                     "messages": [{"role": "user", "content": message}],
                     "prefer_steer": False, "reply_mode": "async",
                     "augment_memory": False, "stream": True})
        if self.on_enqueued is not None and not duplicate:
            try:
                self.on_enqueued(record, duplicate)
            except Exception:
                logger.exception("ops wait notice announce failed for job %s", job_id)
        return record.id


def notice_text(wait: dict) -> str:
    from .test_run import describe_wait

    holders = ", ".join(f"{h.get('job')} {h.get('mb')} MB" for h in wait.get("holders") or []) or "none"
    shmem = f"{wait['shmem_mb']} MB" if wait.get("shmem_mb") is not None else "unknown"
    return MESSAGE.format(minutes=int(wait.get("waited_s") or 0) // 60,
                          message=wait.get("message") or describe_wait(wait), holders=holders, shmem=shmem)


__all__ = ["NOTICE_AFTER_SECONDS", "WaitNoticeSender", "notice_text"]
