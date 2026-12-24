"""App-side loop that pushes direct quiesce jobs' terminal receipts (TASK-1233 (f) N1).

The receipt is enqueued here, in the process that owns the inter-bot delivery
dispatcher, so the new row is announced at once: QUEUED is published and the
dispatcher woken, the same as :class:`OpsBlockedNotifier`. (Enqueued from the
ops-reconciler, which has no dispatcher, a receipt waited for the recovery
sweep and never showed QUEUED.) The ops-reconciler still makes the job
terminal; this loop only reads terminal rows.

Exactly-once is the sender's: idempotency key ``ops-receipt:<job_id>`` plus a
conditional stamp, so several app processes, or an old reconciler image still
sending during rollout, only ever produce one delivery row.

TASK-1798: the same pass resumes the bots each terminal quiesce job held
(:class:`QuiesceResumeSender`), with the same announce hook.
"""
from __future__ import annotations

import asyncio
import logging

from ..ops.catalog_decision_wake import CatalogDecisionSender
from ..ops.receipt_callback import QuiesceReceiptSender
from ..ops.resume_sender import COORDINATOR_CAPABILITY_SETTING, QuiesceResumeSender
from .dependencies import get_ops_service, get_runtime_settings_store

log = logging.getLogger(__name__)


def announce(dispatcher):
    """``on_enqueued`` hook: announce a new row, wake on a duplicate."""
    def on_enqueued(record, duplicate: bool) -> None:
        if duplicate:
            dispatcher.wake(record.target_bot_id)
        else:
            dispatcher.announce_admitted(record)
    return on_enqueued


def build_receipt_sender(service) -> QuiesceReceiptSender | None:
    """The sender for this app, or None where receipts cannot be sent (no
    dispatcher, or a non-PostgreSQL ops store)."""
    dispatcher = getattr(service, "_inter_bot_dispatcher", None)
    if dispatcher is None or getattr(dispatcher.store, "engine", None) is None:
        return None
    ops = get_ops_service(service.config)
    engine = getattr(ops.store, "engine", None)
    if getattr(getattr(engine, "dialect", None), "name", None) != "postgresql":
        return None
    return QuiesceReceiptSender(ops, dispatcher.store, on_enqueued=announce(dispatcher))


def build_resume_sender(service, receipts: QuiesceReceiptSender) -> QuiesceResumeSender:
    """The resume sender beside ``receipts``, reading the coordinator setting live."""
    store = get_runtime_settings_store(service.config)

    def coordinator_capability() -> str | None:
        value = store.get_scope_settings("global", "*").get(COORDINATOR_CAPABILITY_SETTING)
        return value if isinstance(value, str) else None

    return QuiesceResumeSender(receipts.ops, receipts.deliveries,
                               coordinator_capability=coordinator_capability,
                               on_enqueued=receipts.on_enqueued)


async def run_ops_receipt_outbox(service, *, idle_seconds: float = 2.0) -> str:
    """Lifespan loop; a DB outage logs and retries, it never kills the loop.

    TASK-2108: woken when an ops job's terminal row commits; the timer is a
    backstop that only repairs a missed notification.
    """
    from .commit_wake import backstop, subscribe, wait_for_wake
    from .runtime_health import this_loop

    health = this_loop()

    sender = resumes = decisions = waits = None
    wake = subscribe(service)
    interval = backstop(service, idle_seconds)
    while True:
        try:
            sender = sender or build_receipt_sender(service)
            if sender is None:
                return "no dispatcher or no PostgreSQL ops store"
            await asyncio.to_thread(sender.deliver_due)
            resumes = resumes or build_resume_sender(service, sender)
            await asyncio.to_thread(resumes.deliver_due)
            # TASK-2719: a decided catalog edit wakes the bot that proposed it.
            decisions = decisions or CatalogDecisionSender(
                sender.engine, sender.deliveries, on_enqueued=sender.on_enqueued)
            await asyncio.to_thread(decisions.deliver_due)
            # TASK-3262: one notice when a test run waits long for memory.
            if waits is None:
                from ..ops.wait_notice import WaitNoticeSender
                waits = WaitNoticeSender(sender.engine, sender.deliveries,
                                         coordinators=resumes._coordinators,
                                         on_enqueued=sender.on_enqueued)
            await asyncio.to_thread(waits.deliver_due)
            health.succeeded()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            health.failed(exc)
        await wait_for_wake(wake, interval)


__all__ = ["announce", "build_receipt_sender", "build_resume_sender", "run_ops_receipt_outbox"]
