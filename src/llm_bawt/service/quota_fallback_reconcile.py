"""Durable reconcile for quota-fallback path C (TASK-2836, review finding 4).

The finalizer enqueues the follow-up and writes its digest right after each
terminal commits, but a process that dies in between leaves only the committed
rows. This pass runs on the leader sweep beside the failure notices and redoes
both from those rows: it is idempotent because the enqueue is keyed
``fallback:<turn id>`` and the digest write is first-write-wins.

It also admits the late case: a quota terminal committed before its exit proof
landed is not admitted by the finalizer, and is picked up here once the proof
is on the row. Only recent terminals are considered, never a history backfill.
"""
from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import text as sa_text

from ..utils.db import is_postgresql, prefer_indexes
from .quota_fallback import METADATA_KEY, USAGE_EXHAUSTED, enqueue_for_turn
from .quota_fallback_digest import write_digest
from ..statuses import TURN_SUCCEEDED

log = logging.getLogger(__name__)
_WINDOW = "6 hours"
_BATCH = 20

# Failed Codex quota terminals with no follow-up admitted yet. A stopped turn
# carries abort_request and is never eligible.
_PENDING_FOLLOWUPS = f"""
    SELECT t.id FROM turn_logs t
    WHERE t.error_code = :code AND t.status = 'error' AND t.agent_backend = 'codex'
      AND t.ended_at IS NOT NULL AND t.ended_at > now() - interval '{_WINDOW}'
      AND COALESCE(t.request_json, '') NOT LIKE '%"abort_request"%'
      AND NOT EXISTS (SELECT 1 FROM inter_bot_deliveries d
                      WHERE d.idempotency_key = 'fallback:' || t.id)
    ORDER BY t.ended_at LIMIT :lim
"""
_IS_FOLLOWUP = f"d.metadata_json ? '{METADATA_KEY}'"  # ix_inter_bot_delivery_quota_fallback
# Finished follow-ups whose failed primary turn still has no digest.
_PENDING_DIGESTS = f"""
    SELECT d.metadata_json->>'{METADATA_KEY}' AS failed_id, c.id AS followup_id
    FROM inter_bot_deliveries d
    JOIN turn_logs c ON c.id = d.turn_id
    JOIN turn_logs f ON f.id = d.metadata_json->>'{METADATA_KEY}'
    WHERE {_IS_FOLLOWUP}
      AND c.ended_at IS NOT NULL AND c.ended_at > now() - interval '{_WINDOW}'
      AND c.status = ANY(:succeeded) AND f.fallback_digest_json IS NULL
    ORDER BY c.ended_at LIMIT :lim
"""


class QuotaFallbackReconcile:
    def __init__(self, service: Any) -> None:
        self.service = service

    def run_pass(self) -> tuple[int, int]:
        """(follow-ups admitted, digests written); each row is best effort."""
        store = getattr(self.service, "_turn_log_store", None)
        dispatcher = getattr(self.service, "_inter_bot_dispatcher", None)
        engine = getattr(store, "engine", None)
        if engine is None or not is_postgresql(engine):
            return 0, 0
        with engine.connect() as conn:
            prefer_indexes(conn)
            followups = conn.execute(sa_text(_PENDING_FOLLOWUPS),
                                     {"code": USAGE_EXHAUSTED, "lim": _BATCH}).scalars().all()
            digests = conn.execute(sa_text(_PENDING_DIGESTS),
                                   {"succeeded": list(TURN_SUCCEEDED), "lim": _BATCH}).all()
        admitted = written = 0
        for turn_id in followups:
            try:
                if enqueue_for_turn(store.get_turn(turn_id), dispatcher=dispatcher,
                                    config=self.service.config, engine=engine) is not None:
                    admitted += 1
            except Exception:
                log.warning("Quota fallback reconcile deferred for %s", turn_id, exc_info=True)
        for failed_id, followup_id in digests:
            try:
                written += int(write_digest(store, failed_turn_id=failed_id,
                                            followup_row=store.get_turn(followup_id)))
            except Exception:
                log.warning("Quota fallback digest reconcile deferred for %s", failed_id,
                            exc_info=True)
        return admitted, written
