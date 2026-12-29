"""One durable notice to the initiating bot per failed delegation (TASK-1946).

The signed origin authenticates the initiator; the notice goes to that bot/user's
current active session; it is not pinned to the origin session (TASK-2021).

Reconciles canonical delivery/turn terminal state on the existing leader sweep;
no new detector or scheduler. A DELIVERED steer is not a failed delegation just
because the shared turn failed: command lifecycle does not prove that. Only a
delivery that owns the turn's trigger can inherit that turn's failure.

The source decision and idempotent notice commit together under sorted target
locks then the delivery row lock. Failure rolls back both; a restarted pump can
resume. Prospective signed origins only, never a broadcast/backfill of history.
"""
from __future__ import annotations

import json
import re

from sqlalchemy import text as sa_text

from ..bot_tags import BehaviorTag, sql_allowed
from ..bot_types import normalize_bot_type
from .notice import NoticePump, PassResult, send_system_notice
from .record import DeliveryRecord
from .failure import DECISION, NOTICE_KEY_PREFIX, NOTICE_KIND, ORIGIN, FailureOrigin, failure_code
from ..memory.postgresql import _sanitize_table_name
from ..ops.quiesce import ABORT_MARKER
from ..ops.resume_sender import resume_of_turn
from ..task_refs import task_ref
from ..utils.db import prefer_indexes

PROMPT_KEY = "deliveries.failure_notice"


def _failed(d: str, t: str) -> str:
    """SQL: delivery ``d`` (own turn ``t``) failed, or owned a turn that did."""
    return f"""({d}.status='FAILED' OR (
        {d}.status='DELIVERED' AND {d}.delivery_mode='turn'
        AND {t}.id={d}.turn_id AND {t}.bot_id={d}.target_bot_id
        AND {t}.trigger_message_id={d}.user_message_id
        AND {t}.user_id={d}.payload_json->>'user'
        AND {t}.ended_at IS NOT NULL AND {t}.status IN ('error','timeout')))"""


# TASK-4706: a batched message whose restart retry carries it (``delivery.batch``)
# is FAILED on its own row, but its outcome is the carrying delivery's. Nothing
# is decided until that one ends. Only a server-made carrier that lists the row
# counts: the same metadata from a caller changes nothing.
_CARRIER = """
    LEFT JOIN LATERAL (
        SELECT k.* FROM inter_bot_deliveries k
        WHERE k.id=d.metadata_json->>'batch_carried_by' AND k.target_bot_id=d.target_bot_id
          AND k.metadata_json->>'_request_identity_producer'='retry'
          AND k.metadata_json->'batch_carried_ids' ? d.id) c ON true
    LEFT JOIN turn_logs ct ON ct.id=c.turn_id
"""
# TASK-4706: a quiesce ends the turn a message was read in, then the bot is
# resumed in the same session, so nothing failed. ``h.resume`` says where that
# stands for the turn the message rode (see ``resume_of_turn``). It counts only
# with STARTED evidence for that turn: a message the bot never read is lost
# with it. A steer's failure is its own send's, never its target turn's.
_RIDES = """CASE COALESCE(c.delivery_mode, d.delivery_mode)
        WHEN 'turn' THEN COALESCE(c.turn_id, d.turn_id)
        WHEN 'batched' THEN CASE WHEN c.id IS NULL THEN d.target_turn_id ELSE c.target_turn_id END END"""
_HEAD = """CASE WHEN c.id IS NULL THEN COALESCE(d.batch_head_id, d.id)
        ELSE COALESCE(c.batch_head_id, c.id) END"""
_RESUME = f"""
    LEFT JOIN LATERAL ({resume_of_turn(_RIDES)}) h ON EXISTS (
        SELECT 1 FROM delivery_events se WHERE se.kind='STARTED' AND se.delivery_id={_HEAD})
"""
# Fixed SQL identifiers only; caller-shaped values remain bound parameters.
# A row whose restart retry is undecided waits for that decision, unless the
# retry already errored and is backing off (TASK-3758).
_PENDING = f"""
    d.metadata_json ? '{ORIGIN}' AND NOT (d.metadata_json ? '{DECISION}')
    AND d.author_entity_type='bot' AND d.sender_bot_id <> d.target_bot_id
    AND d.message_kind IS DISTINCT FROM '{NOTICE_KIND}'
    AND d.message_kind IS DISTINCT FROM 'DELIVERY_CANCELLED'
    AND NOT (d.metadata_json ? 'prompt_schedule')
    AND NOT (d.metadata_json ? 'restart_retry_pending'
             AND NOT (d.metadata_json ? 'restart_retry_deferred_until'))
    AND CASE WHEN c.id IS NULL THEN {_failed("d", "t")}
        ELSE d.status='FAILED' AND (c.status='CANCELLED' OR ({_failed("c", "ct")}
             AND NOT (c.metadata_json ? 'restart_retry_pending'
                      AND NOT (c.metadata_json ? 'restart_retry_deferred_until')))) END
    AND h.resume IS DISTINCT FROM 'waiting'
"""
_SENDER_ALLOWED, _SENDER_PARAMS = sql_allowed(
    "d.sender_bot_id", {BehaviorTag.PRIVATE}, prefix="failure_sender")
_TARGET_ALLOWED, _TARGET_PARAMS = sql_allowed(
    "d.target_bot_id", {BehaviorTag.PRIVATE}, prefix="failure_target")
_ALLOWED = f"{_SENDER_ALLOWED} AND {_TARGET_ALLOWED}"
_PARAMS = {**_SENDER_PARAMS, **_TARGET_PARAMS}
# TASK-2886: an origin row with no decision is either still undecided or has
# settled without failing. Settled rows used to stay in that set forever (tens
# of thousands), so every pass scanned the whole table. They are stamped
# ``settled`` instead, which leaves a small set the partial index serves.
_UNDECIDED = f"metadata_json ? '{ORIGIN}' AND NOT (metadata_json ? '{DECISION}')"
_D_UNDECIDED = f"d.metadata_json ? '{ORIGIN}' AND NOT (d.metadata_json ? '{DECISION}')"
# Terminal and never a failed delegation. Rows _PENDING excludes on fixed
# fields never qualify; CANCELLED rows get the cancel notice instead; a steer
# or batched delivery is only notified when FAILED; a turn delivery is
# notified only when its own turn ended in error or timeout. The turn is read
# per row (OFFSET 0 keeps the lateral unflattened): the planner misjudges the
# jsonb predicate's size and would otherwise hash all of turn_logs.
# A delivered reset command can still become FAILED until its reset receipt
# is written (session_lifecycle/recovery.py), so it settles only after that.
# A delivered steer can be reopened by a late not-run proof or conflict
# (delivery/steer_fence.py), so it settles only a day later.
# Like a notice decision, a private or unprofiled bot's row is never stamped.
def _delivered_for_good(d: str, t: str) -> str:
    return f"""({d}.status='DELIVERED'
        AND ({d}.metadata_json ? 'new_session_receipt' OR (
            COALESCE({d}.session_policy, 'continue')='continue'
            AND NOT ({d}.metadata_json ? 'new_session_intent')))
        AND (({d}.delivery_mode IS DISTINCT FROM 'turn' AND {d}.updated_at < now() - interval '1 day')
            OR ({d}.delivery_mode='turn'
                AND {t}.ended_at IS NOT NULL AND {t}.status NOT IN ('error','timeout'))))"""


_SETTLED_IDS = f"""
    SELECT d.id FROM inter_bot_deliveries d
    LEFT JOIN LATERAL (SELECT t.status, t.ended_at FROM turn_logs t
                       WHERE t.id=d.turn_id OFFSET 0) t ON true
    {_CARRIER}
    WHERE {_D_UNDECIDED} AND (
        d.author_entity_type IS DISTINCT FROM 'bot' OR d.sender_bot_id = d.target_bot_id
        OR d.message_kind IN ('{NOTICE_KIND}', 'DELIVERY_CANCELLED')
        OR d.metadata_json ? 'prompt_schedule'
        OR d.status='CANCELLED'
        OR {_delivered_for_good("d", "t")}
        OR (d.status='FAILED' AND {_delivered_for_good("c", "ct")}))
      AND {_ALLOWED}
    ORDER BY d.updated_at, d.ordinal LIMIT :limit
    FOR UPDATE OF d SKIP LOCKED
"""
_SETTLE_BATCH = 500

# Never select the request message, payload or response/tool body.
_SELECT = f"""
    SELECT d.id, c.id AS carrier_id, h.resume, d.sender_bot_id, d.target_bot_id, d.author_entity_type,
           d.author_entity_id, d.sender_turn_id, d.turn_id, d.target_turn_id,
           d.user_message_id, d.delivery_mode, d.status, d.metadata_json,
           d.task_id, d.project_id, d.last_error, d.payload_json->>'user' AS delivery_user,
           t.id AS execution_turn_id, t.status AS execution_status,
           t.bot_id AS execution_bot_id, t.user_id AS execution_user_id,
           t.trigger_message_id AS execution_trigger_id, t.ended_at AS execution_ended_at,
           t.error_text AS execution_error, t.request_json AS execution_request
    FROM inter_bot_deliveries d
    LEFT JOIN turn_logs t ON t.id=CASE WHEN d.delivery_mode IN ('steer','batched')
                                     THEN d.target_turn_id ELSE d.turn_id END
    {_CARRIER} {_RESUME}
"""
_SAFE_DELIVERY = re.compile(r"delivery-[0-9a-f]{32}\Z")


class FailureNoticePump(NoticePump):
    label = "failure notices"

    def decide_rows(self, result: PassResult) -> None:
        self._settle()
        with self.engine.connect() as conn:
            prefer_indexes(conn)
            candidates = conn.execute(sa_text(f"""
                SELECT d.id, d.sender_bot_id, d.target_bot_id FROM inter_bot_deliveries d
                LEFT JOIN turn_logs t ON t.id=d.turn_id
                {_CARRIER} {_RESUME}
                WHERE {_PENDING} AND {_ALLOWED} AND d.id <> ALL(:waiting)
                ORDER BY d.updated_at, d.ordinal LIMIT :limit
            """), {**_PARAMS, "waiting": self.backing_off(), "limit": self.batch_size}).mappings().all()
        for candidate in candidates:
            self.attempt(result, candidate["id"], self._decide, candidate)

    def _settle(self) -> int:
        """Stamp a bounded batch of settled origin rows so they leave the set.

        Rows are selected and locked in one statement (SKIP LOCKED leaves a row
        a notice decision holds to that decision). Only final states settle:
        CANCELLED, a turn whose ended_at is set, and the DELIVERED exceptions
        noted at _SETTLED_IDS.
        """
        with self.store.engine.begin() as conn:
            prefer_indexes(conn)
            return conn.execute(sa_text(f"""
                UPDATE inter_bot_deliveries d
                SET metadata_json=d.metadata_json || jsonb_build_object(
                    '{DECISION}', jsonb_build_object('outcome', 'settled'))
                WHERE d.id IN ({_SETTLED_IDS}) AND {_D_UNDECIDED}
            """), {**_PARAMS, "limit": _SETTLE_BATCH}).rowcount

    def _decide(self, candidate) -> DeliveryRecord | bool:
        from ..utils.bot_lock import lock_target

        with self.store.engine.begin() as conn:
            for bot in sorted({candidate["sender_bot_id"], candidate["target_bot_id"]}):
                lock_target(conn, bot)
            row = conn.execute(sa_text(
                f"{_SELECT} WHERE d.id=:id AND {_PENDING} AND {_ALLOWED} FOR UPDATE OF d"
            ), {**_PARAMS, "id": candidate["id"]}).mappings().first()
            if row is None:
                return False
            # What failed: the row itself, or the delivery that carried it.
            failed = row if row["carrier_id"] is None else conn.execute(
                sa_text(f"{_SELECT} WHERE d.id=:id"), {"id": row["carrier_id"]}).mappings().one()
            origin = FailureOrigin.from_row(row)
            if origin is None or not self._owned_origin(conn, origin) or self._user_stopped(failed):
                self._stamp(conn, row["id"], "ineligible")
                return True
            if row["resume"] == "resumed":
                self._stamp(conn, row["id"], "resumed")
                return True
            # A shared turn's terminal state does not confer failure on every
            # accepted steer. FAILED here is this delivery's own send failure.
            variables = self._variables(row, failed, origin)
            # Retry markers in caller metadata are not authority. Only an
            # actual server-produced child with its deterministic key counts.
            existing_retry = conn.execute(sa_text("""
                SELECT id, idempotency_key=:restart AS is_restart FROM inter_bot_deliveries
                WHERE sender_bot_id=ANY(:senders) AND target_bot_id=:target
                  AND metadata_json->>'_request_identity_producer'='retry'
                  AND ((idempotency_key=:manual AND metadata_json->>'manual_retry_of'=:id)
                    OR (idempotency_key=:carrier_manual AND metadata_json->>'manual_retry_of'=:carrier)
                    OR (idempotency_key=:restart AND metadata_json->>'restart_retry_of'=:id))
                ORDER BY ordinal LIMIT 1
            """), {"senders": [row["sender_bot_id"], failed["sender_bot_id"]],
                   "target": row["target_bot_id"], "id": row["id"],
                   "carrier": failed["id"], "carrier_manual": f"manual-retry:{failed['id']}",
                   "manual": f"manual-retry:{row['id']}", "restart": f"restart-retry:{row['id']}"}).mappings().first()
            if existing_retry is not None and existing_retry["is_restart"]:
                # TASK-3758: the server already resent it, so the initiator has
                # nothing to do. The child keeps this origin and sends its own
                # notice if it fails.
                self._stamp(conn, row["id"], "restart_retried")
                return True
            variables["existing_retry_delivery_id"] = existing_retry["id"] if existing_retry else "none"
            from ..prompts.text import prompt_text

            message = prompt_text(PROMPT_KEY, origin.bot_id, variables, connection=conn)
            notice, _ = send_system_notice(
                self.store, origin.bot_id, message, key=f"{NOTICE_KEY_PREFIX}{row['id']}",
                kind=NOTICE_KIND, user=origin.user_id,
                project_id=row["project_id"], task_id=row["task_id"],
                metadata={"failed_delivery_id": row["id"], **variables}, connection=conn,
            )
            self._stamp(conn, row["id"], "enqueued", notice.id)
            return notice

    @staticmethod
    def _stamp(conn, delivery_id, outcome, notice_id=None):
        conn.execute(sa_text(f"""
            UPDATE inter_bot_deliveries
            SET metadata_json=metadata_json || jsonb_build_object('{DECISION}', CAST(:decision AS jsonb))
            WHERE id=:id
        """), {"id": delivery_id, "decision": json.dumps({"outcome": outcome, "notice_delivery_id": notice_id})})

    @staticmethod
    def _owned_origin(conn, origin: FailureOrigin) -> bool:
        # Revalidate against the actual initiating turn + trigger + session, not
        # a callback's caller-shaped metadata, target user, or current default.
        # This authenticates the origin only; the notice is not routed to it.
        row = conn.execute(sa_text("""
            SELECT p.bot_type, p.agent_backend
            FROM sessions s
            JOIN turn_logs t ON t.id=:turn AND t.bot_id=s.bot_id AND t.user_id=s.user_id
            JOIN messages m ON m.bot_id=:partition AND m.id=t.trigger_message_id AND m.session_id=s.id
            JOIN bot_profiles p ON p.slug=s.bot_id
            WHERE s.id=:session AND s.bot_id=:bot AND s.user_id=:user
              AND s.status IN ('active','archived') AND t.trigger_message_id=:trigger
        """), {"session": origin.session_id, "bot": origin.bot_id, "user": origin.user_id,
               "partition": _sanitize_table_name(origin.bot_id), "turn": origin.turn_id,
               "trigger": origin.trigger_message_id}).mappings().first()
        return row is not None and normalize_bot_type(row["bot_type"], row["agent_backend"]) == "agent"

    @staticmethod
    def _user_stopped(row) -> bool:
        if (row["metadata_json"] or {}).get("stopped_after_start") is True:
            return True
        raw = row.get("execution_request")
        try:
            request = json.loads(raw) if isinstance(raw, str) else raw
        except (TypeError, ValueError):
            request = None
        # Any explicit abort request is conservative Stop evidence; do not turn
        # it into a failure/restart request, regardless of final status spelling.
        # Only a quiesce's own abort is nobody's Stop: its resume decides.
        audit = request.get("abort_request") if isinstance(request, dict) else None
        return bool(audit) and not (isinstance(audit, dict) and audit.get("source") == ABORT_MARKER)

    @staticmethod
    def _variables(row, failed, origin):
        """``row`` names the initiator's own message; ``failed`` is what ended it."""
        owns_turn = (failed["delivery_mode"] == "turn" and failed.get("execution_turn_id") == failed["turn_id"]
                     and failed.get("execution_bot_id") == failed["target_bot_id"]
                     and failed.get("execution_user_id") == failed.get("delivery_user")
                     and failed.get("execution_trigger_id") == failed["user_message_id"])
        metadata = row["metadata_json"] or {}
        original = ((metadata.get("manual_retry_of") or metadata.get("restart_retry_of"))
                    if metadata.get("_request_identity_producer") == "retry" else None)
        return {
            "worker_bot_id": row["target_bot_id"],
            "task_id": task_ref(row["task_id"]) or "unavailable",
            "delivery_id": row["id"],
            "original_delivery_id": original if isinstance(original, str) and _SAFE_DELIVERY.fullmatch(original) else row["id"],
            # Stable fallback identity remains inspectable even before a turn
            # was reserved. A steer has only a shared target, not a failed
            # command-specific turn, and is explicitly labelled unattributed.
            "failed_turn_id": (failed.get("target_turn_id") or "unavailable") if failed["delivery_mode"] in ("steer", "batched") else failed["turn_id"],
            "initiating_turn_id": origin.turn_id,
            "delivery_status": failed["status"],
            "turn_status": failed["execution_status"] if owns_turn else "unattributed",
            "error_code": failure_code(failed["last_error"] or (failed["execution_error"] if owns_turn else None)),
            "existing_retry_delivery_id": "none",
        }
