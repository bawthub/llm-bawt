"""Wake the bot that proposed an ops catalog edit once a person decides it (TASK-2719).

:func:`.catalog_proposals.decide` only records the decision, so a proposer
waiting on it sat until someone happened to look. This sender runs in the ops
receipt loop (the app process, which owns the inter-bot dispatcher) and sends
each decided batch's outcome to ``proposed_by``:

* through the durable inter-bot delivery FIFO, from ``system``, as a new turn
  in the proposer's active session, tagged with the proposing turn's card;
* exactly once per batch: idempotency key ``ops-catalog-decision:<batch>``,
  then every row is stamped with the delivery id, so a crash between the two
  re-reads the same delivery;
* only for decisions in the last :data:`RECENT`, so the first deploy does not
  replay old decisions nobody is waiting on.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import text

from ..bot_identities import SYSTEM_BOT_ID
from ..turn_task import resolve_turn_tasks
from .catalog_proposals import PENDING, ensure_schema

logger = logging.getLogger(__name__)

RECENT = timedelta(hours=1)
MESSAGE_KIND = "OPS_CATALOG_DECISION"
NOTICE = ("[Ops catalog decision] A person decided the catalog edit batch you proposed. "
          "Approved edits are already applied at the versions shown; nothing to apply yourself. "
          "If it was rejected or went stale, read the operations again before proposing anew. "
          "Continue the card the batch was waiting on.")

_DUE = text("""
    SELECT batch_id FROM ops_catalog_proposals
    WHERE status <> :pending AND wake_delivery_id IS NULL AND decided_at > :since
    GROUP BY batch_id ORDER BY min(decided_at) LIMIT :limit
""")
_BATCH = text("""
    SELECT operation_slug, status, result_version, reason, proposed_by, proposer_turn_id,
           decided_by, decided_at
    FROM ops_catalog_proposals WHERE batch_id = :batch ORDER BY position
""")


class CatalogDecisionSender:
    """Deliver due decision wakes; one batch's failure never stops the rest."""

    def __init__(self, engine, deliveries, *, on_enqueued=None):
        self.engine = engine
        self.deliveries = deliveries
        self.on_enqueued = on_enqueued

    def deliver_due(self, *, limit: int = 20, now: datetime | None = None) -> list[str]:
        ensure_schema(self.engine)
        since = (now or datetime.now(timezone.utc)) - RECENT
        with self.engine.connect() as conn:
            due = [row[0] for row in conn.execute(
                _DUE, {"pending": PENDING, "since": since, "limit": int(limit)}).all()]
        sent = []
        for batch_id in due:
            try:
                if self.deliver(batch_id):
                    sent.append(batch_id)
            except Exception:
                logger.exception("catalog decision wake failed for batch %s; retrying next cycle", batch_id)
        return sent

    def deliver(self, batch_id: str) -> str | None:
        with self.engine.connect() as conn:
            rows = conn.execute(_BATCH, {"batch": batch_id}).mappings().all()
            first = rows[0] if rows else None
            if first is None or first["status"] == PENDING:
                return None
            turn = first["proposer_turn_id"]
            tasks = resolve_turn_tasks(conn, turn_ids=[turn]) if turn else []
        task_ref = tasks[0].task_ref if tasks else None
        bot_id = first["proposed_by"]
        facts: dict[str, Any] = {
            "batch_id": batch_id, "decision": first["status"], "decided_by": first["decided_by"],
            "decided_at": first["decided_at"], "reason": first["reason"], "task": task_ref,
            "operations": [{"slug": r["operation_slug"], "result_version": r["result_version"]}
                           for r in rows],
        }
        message = NOTICE + "\n" + json.dumps(facts, ensure_ascii=False, sort_keys=True, default=str)
        record, duplicate = self.deliveries.enqueue(
            sender_bot_id=SYSTEM_BOT_ID, target_bot_id=bot_id, message=message,
            idempotency_key=f"ops-catalog-decision:{batch_id}", message_kind=MESSAGE_KIND,
            task_id=task_ref, on_gate="hold",  # a system notice: held behind a gate, never refused
            metadata={"ops_catalog_batch_id": batch_id},
            payload={
                "bot_id": bot_id, "user": None, "session_id": None,
                "messages": [{"role": "user", "content": message}],
                "prefer_steer": False, "reply_mode": "async",
                "extract_memory": False, "augment_memory": False, "stream": True,
            },
        )
        if self.on_enqueued is not None:
            try:
                self.on_enqueued(record, duplicate)
            except Exception:  # the row is durable; the dispatcher sweep still finds it
                logger.exception("catalog decision announce failed for batch %s", batch_id)
        with self.engine.begin() as conn:
            conn.execute(text(
                "UPDATE ops_catalog_proposals SET wake_delivery_id = :delivery"
                " WHERE batch_id = :batch AND wake_delivery_id IS NULL"),
                {"delivery": record.id, "batch": batch_id})
        return record.id


__all__ = ["CatalogDecisionSender", "MESSAGE_KIND", "RECENT"]
