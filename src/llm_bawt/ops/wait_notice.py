"""Tell people once when a test run has waited too long for memory (TASK-3262).

A test run admitted by free host memory can sit for many minutes before any
container starts. Its worker publishes why (``progress`` on the job row, see
:func:`.test_run.describe_wait`); this sender, from the app's ops outbox loop,
sends one notice to the job's caller and one to the first coordinator once any
of its units has waited :data:`NOTICE_AFTER_SECONDS`, naming the test runs
holding memory and the RAM held by tmpfs files (``Shmem``). A run waiting on
another machine (:mod:`.test_host`) gets its own notice: only a test run
finishing there makes room, so it asks for nothing.

Exactly once: each delivery's idempotency key is ``ops-wait:<job>:<bot>``, so
a repeat pass enqueues nothing new.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable

from sqlalchemy import text

from ..delivery.notice import send_system_notice
from .models import JOB_RUNNING
from ..prompts.text import prompt_text

logger = logging.getLogger(__name__)

#: Ordinary waits clear by themselves well inside this; a shorter threshold
#: woke two bots per wait with nothing to do (TASK-4820).
NOTICE_AFTER_SECONDS = 1800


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
        record, _ = send_system_notice(
            self.deliveries, bot_id, message, key=f"ops-wait:{job_id}:{bot_id}", kind="OPS_WAIT",
            user=None, metadata={"ops_job_id": job_id, "ops_wait": True}, announce=self.on_enqueued)
        return record.id


def notice_text(wait: dict) -> str:
    from .test_run import describe_wait

    holders = ", ".join(f"{h.get('job')} {h.get('mb')} MB" for h in wait.get("holders") or []) or "none"
    known = {"minutes": int(wait.get("waited_s") or 0) // 60, "holders": holders,
             "message": wait.get("message") or describe_wait(wait)}
    if wait.get("host"):
        return prompt_text("ops.test_host_wait_notice", variables={**known, "host": wait["host"]})
    shmem = f"{wait['shmem_mb']} MB" if wait.get("shmem_mb") is not None else "unknown"
    return prompt_text("ops.memory_wait_notice", variables={**known, "shmem": shmem})


__all__ = ["NOTICE_AFTER_SECONDS", "WaitNoticeSender", "notice_text"]
