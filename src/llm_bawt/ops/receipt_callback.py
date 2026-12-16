"""Push a direct quiesce job's terminal receipt to the caller it held (TASK-1233 e).

A quiesce job whose scope covers its own caller tells that caller to end its
turn (:func:`.quiesce.caller_instruction`). An approved job's continuation then
delivers the terminal receipt as a new turn; a direct job has no approval row,
so nothing would ever start the turn that reads its result. Such a job records
a receipt callback at creation (:meth:`.service.OpsService.dispatch_job`), and
this sender delivers it once the job is terminal. It runs in the app process
(:mod:`llm_bawt.service.ops_receipt_outbox`), which owns the inter-bot
dispatcher, so each new delivery is announced QUEUED at once (review r2 N1):

* through the existing durable inter-bot delivery FIFO, from ``system``, as a
  new turn (never a steer) in the caller's current active session;
* ``on_gate="hold"``: a system receipt is never refused by a gate; under a
  hold it waits at the claim and is delivered after release;
* exactly once per job: the delivery's idempotency key is the job id, and the
  job is stamped with the delivery id afterwards, so a crash between the two
  re-reads the same delivery rather than sending a second.

Pre-dispatch failures (``quiesce_timeout``, ``quiesce_lost``, a disabled
operation) are terminal too, so the caller always learns how its job ended.
The framing text is the prompt-registry key :data:`PROMPT_KEY`.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from sqlalchemy import text

from ..bot_identities import SYSTEM_BOT_ID
from .models import JOB_TERMINAL_STATES
from .quiesce_prompts import DEFAULT_RECEIPT, RECEIPT_KEY, resolve

logger = logging.getLogger(__name__)

PROMPT_KEY = RECEIPT_KEY
DEFAULT_QUIESCE_RECEIPT = DEFAULT_RECEIPT
OUTPUT_TAIL_BYTES = 4096


def receipt_prompt(bot_id: str) -> str:
    """The live framing text for ``bot_id``, or the seed if the registry fails."""
    return resolve(RECEIPT_KEY, bot_id)


class QuiesceReceiptSender:
    """Deliver due receipt callbacks; one job's failure never stops the rest."""

    def __init__(self, ops, deliveries, *, on_enqueued=None):
        self.ops = ops
        self.deliveries = deliveries
        # ``on_enqueued(record, duplicate)``: the app announces a new row to its
        # dispatcher (QUEUED event + wake) and only wakes it for a duplicate.
        self.on_enqueued = on_enqueued

    @property
    def engine(self):
        return self.ops.store.engine

    def deliver_due(self, *, limit: int = 20) -> list[str]:
        with self.engine.connect() as conn:
            due = [row[0] for row in conn.execute(text(
                "SELECT id FROM ops_jobs WHERE receipt_callback_json IS NOT NULL"
                " AND receipt_callback_delivery_id IS NULL AND state = ANY(:terminal)"
                " ORDER BY finished_at NULLS FIRST, id LIMIT :limit"
            ), {"terminal": list(JOB_TERMINAL_STATES), "limit": int(limit)}).all()]
        sent = []
        for job_id in due:
            try:
                self.deliver(job_id)
                sent.append(job_id)
            except Exception:
                logger.exception("ops receipt callback failed for job %s; retrying next cycle", job_id)
        return sent

    def _caller_task(self, turn_id: str | None) -> str | None:
        if not turn_id:
            return None
        try:
            with self.engine.connect() as conn:
                ref = conn.execute(text("SELECT task_ref FROM turn_logs WHERE id = :id"),
                                   {"id": turn_id}).scalar()
            return str(ref) if ref else None
        except Exception:
            logger.debug("no caller task for turn %s", turn_id, exc_info=True)
            return None

    def deliver(self, job_id: str) -> str | None:
        job = self.ops.store.get_job(job_id)
        if job is None or not job.receipt_callback_json or job.state not in JOB_TERMINAL_STATES:
            return None
        callback: dict[str, Any] = json.loads(job.receipt_callback_json)
        bot_id = callback["bot_id"]
        # A read only: the reconciler already recorded the terminal state.
        receipt = self.ops.get_job_status(job_id, output_tail_bytes=OUTPUT_TAIL_BYTES,
                                          reconcile_if_active=False)
        prefix = receipt_prompt(bot_id)
        message = (prefix + "\n"
                   + json.dumps(receipt, ensure_ascii=False, sort_keys=True, default=str))
        record, duplicate = self.deliveries.enqueue(
            sender_bot_id=SYSTEM_BOT_ID, target_bot_id=bot_id, message=message,
            idempotency_key=f"ops-receipt:{job_id}", message_kind="OPS_RECEIPT",
            # TASK-3261: the card the submitting turn worked, so the receipt
            # can run in that card's session.
            task_id=self._caller_task(getattr(job, "caller_turn_id", None)),
            on_gate="hold",
            metadata={"ops_job_id": job_id, "ops_receipt": True},
            payload={
                "bot_id": bot_id, "user": callback.get("user_id"),
                # Like the cancel notice (TASK-2021): never pin the caller's
                # session, which /new, reset or rotation may have archived
                # since. The normal delivery path targets the active session.
                "session_id": None,
                "messages": [{"role": "user", "content": message}],
                "prefer_steer": False, "reply_mode": "async",
                "augment_memory": False, "stream": True,
            },
        )
        if self.on_enqueued is not None:
            try:
                self.on_enqueued(record, duplicate)
            except Exception:  # the row is durable; the dispatcher sweep still finds it
                logger.exception("ops receipt announce failed for job %s", job_id)
        with self.engine.begin() as conn:
            conn.execute(text(
                "UPDATE ops_jobs SET receipt_callback_delivery_id=:delivery"
                " WHERE id=:id AND receipt_callback_delivery_id IS NULL"
            ), {"delivery": record.id, "id": job_id})
        return record.id


__all__ = ["DEFAULT_QUIESCE_RECEIPT", "PROMPT_KEY", "QuiesceReceiptSender", "receipt_prompt"]
