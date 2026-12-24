"""Durable, ordered inter-bot message delivery.

The delivery row is the canonical outbox record.  Normal chat turns remain the
execution mechanism: the dispatcher claims one FIFO head per target, invokes the
usual ``BackgroundService.chat_completion`` path, and correlates that turn by a
stable user-message/turn identity.  PostgreSQL owns durability and arbitration;
Redis is used only for best-effort lifecycle fanout.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import replace
from contextlib import nullcontext
from datetime import datetime
from collections.abc import Iterable, Mapping
from typing import Any

from sqlalchemy import text as sa_text
from sqlalchemy.engine import Connection, Engine

from .agent_context import SessionPolicy
from .message_authorship import AuthorReference
from .maintenance_delivery import MaintenanceBarrier
from .inter_bot_delivery_schema import bootstrap_delivery_schema
from .service.dispatcher_leadership import (
    LOCK_NAME_INFO_KEY,
    build_lock_engine,
    close_quietly,
    probe_lock_session,
    release_lock_session,
)
from .service.approval_fanout import ensure_fanout_schema
from .service.delivery_cancel_notice import ensure_cancel_notice_schema
from .service.delivery_failure_notice import ensure_failure_notice_schema
from .service.turn_gates import ensure_gate_schema
from .delivery.events import kinds_for, record_event
from .delivery.state import EventKind
from .inter_bot_delivery_query import DeliveryListFilter, parse_statuses
from .inter_bot_delivery_ledger import DeliveryTransitionEvents
from .inter_bot_delivery_record import DeliveryRecord
from .inter_bot_delivery_steer_fence import (
    fail_conflict, fail_not_run_exhausted, has_conflict, not_run_exhausted, pending_rejection,
    record_not_run, rejection_error, rejection_merge,
)
from .inter_bot_delivery_user import resolve_delivery_user
from .inter_bot_inbox_claim import INBOX, InboxRunBinding, inbox_marker
from .utils.config import Config
from .utils.db import get_shared_engine
from .utils.schema import SchemaBootstrapGuard

logger = logging.getLogger(__name__)

QUEUED = "QUEUED"
STEERING = "STEERING"
DISPATCHING = "DISPATCHING"
DELIVERED = "DELIVERED"
FAILED = "FAILED"
CANCELLED = "CANCELLED"
TERMINAL_STATES = frozenset({DELIVERED, FAILED, CANCELLED})
ACTIVE_STATES = frozenset({QUEUED, STEERING, DISPATCHING})
# A requeued delivery whose /new reset already rotated (or completed) keeps
# its reservation row; every other requeue releases it.
RESERVATION_KEPT_RESET_STATUSES = frozenset({"ROTATED", "COMPLETED"})


def submission_result(
    record: "DeliveryRecord",
    *,
    duplicate: bool,
    target_exists: bool,
    requested_delivery: str = "steer_or_idle",
) -> tuple[int, dict[str, Any]]:
    """Return HTTP status + public enqueue result for one durable row."""
    accepted = record.status in {QUEUED, STEERING, DISPATCHING, DELIVERED}
    mode = requested_delivery if requested_delivery in ("when_idle", "auto") else "steer_or_idle"
    notes = {
        "when_idle": "Delivery is durable and will start one normal target turn when that bot is idle.",
        "auto": ("Delivery is durable. It steers the target's running turn only if that turn "
                 "is on the same task; otherwise it starts the target's next turn."),
        "steer_or_idle": "Delivery is durable and will steer an active Claude turn or start one safe idle fallback turn.",
    }
    result = record.to_api(duplicate=duplicate)
    result.update({
        "success": accepted,
        "queued": record.status == QUEUED,
        "delivery": mode,
        "note": (
            notes[mode]
            if accepted
            else f"Delivery was recorded but is already in terminal {record.status} state; inspect last_error."
        ),
    })
    status_code = 202 if accepted else (404 if not target_exists else 422)
    return status_code, result




EXPIRED_ACCEPTED_ERROR = (
    "accepted bridge run exceeded the seven-day recovery window; "
    "outcome is ambiguous and was not replayed"
)


def settle_expired_accepted(conn, row) -> None:
    """Close and charge the turn of a delivery just failed for the 7-day window.

    Shared by the queued sweep and lease recovery so both expiry paths leave
    the same turn_logs state.
    """
    from .service.session_lifecycle.recovery import NewSessionRecovery
    from .service.turn_terminal_reservations import interrupt_protocol_reservation
    from .service.usage.balance import charge_settled_turns

    if NewSessionRecovery.is_reset(row):
        conn.execute(sa_text("""
            UPDATE inter_bot_deliveries
            SET metadata_json=jsonb_set(metadata_json, '{new_session_ambiguous}', 'true'::jsonb)
            WHERE id=:id
        """), {"id": row["id"]})
    interrupt_protocol_reservation(conn, row["turn_id"], status="error",
                                   error_text=row["last_error"],
                                   audit={"cause": "recovery_window_expired"})
    charge_settled_turns(conn, conn.execute(sa_text("""
        UPDATE turn_logs SET status='error', end_reason='error',
            error_text=:error, ended_at=COALESCE(ended_at, now())
        WHERE id=:turn_id AND ended_at IS NULL
          AND terminal_protocol_state IS NULL
        RETURNING id, created_at, token_usage_json
    """), {"turn_id": row["turn_id"], "error": row["last_error"]}))


class InterBotDeliveryStore:
    """PostgreSQL outbox with FIFO-per-target claims and durable recovery."""

    _schema_guard = SchemaBootstrapGuard()

    def __init__(self, config: Config, *, provision_schema: bool = True):
        self.config = config
        self.engine = get_shared_engine(config)
        if self.engine is not None:
            DeliveryTransitionEvents.install(self.engine)  # TASK-1745 receipts
        # TASK-1311: the leadership session gets its own one-connection engine
        # (libpq keepalives, bounded probes) instead of pinning a pool slot.
        self._lock_engine: Engine | None = None
        if self.engine is not None and provision_schema:
            self._ensure_schema()

    def _ensure_schema(self) -> None:
        if self.engine is None:
            return
        self._schema_guard.run(self.engine, "inter-bot-deliveries", bootstrap_delivery_schema)
        # The delivery claim asks the system gate under the target lock (TASK-1233).
        ensure_gate_schema(self.engine)
        ensure_cancel_notice_schema(self.engine)  # TASK-1327 sender notices
        ensure_fanout_schema(self.engine)  # TASK-1661 approver notices
        ensure_failure_notice_schema(self.engine)  # TASK-2886 undecided-origin index

    def acquire_dispatcher_lock(
        self, lock_name: str = "inter-bot-dispatcher"
    ) -> Connection | None:
        """Acquire the process-wide dispatcher singleton fence.

        A session-level advisory lock lives for the lifetime of the returned
        connection and is released automatically if the process/connection dies.
        ``lock_name`` exists so integration tests can verify the primitive beside
        a live dispatcher without contending for production leadership.
        """
        if self.engine is None:
            return None
        if self._lock_engine is None:
            self._lock_engine = build_lock_engine(self.config)
        if self._lock_engine is None:
            return None
        # DB errors here (PostgreSQL down or restarting) propagate: the
        # dispatcher's leadership loop retries them on its passive cadence.
        conn = self._lock_engine.connect()
        try:
            acquired = conn.execute(
                sa_text("SELECT pg_try_advisory_lock(hashtext(:lock_name))"),
                {"lock_name": lock_name},
            ).scalar_one()
            # Session-level advisory locks survive COMMIT. End SQLAlchemy's
            # autobegun transaction so the leadership connection is not idle-in-tx.
            conn.commit()
        except Exception:
            close_quietly(conn)
            raise
        if not acquired:
            conn.close()
            return None
        conn.info[LOCK_NAME_INFO_KEY] = lock_name
        return conn

    @staticmethod
    def probe_dispatcher_lock(conn: Connection) -> bool:
        """Whether the leadership session still answers (TASK-1311).

        False means the session, and the lock with it, is gone; the
        connection is closed. Runs a round trip: call it off the event loop.
        """
        return probe_lock_session(conn)

    @staticmethod
    def release_dispatcher_lock(conn: Connection | None) -> None:
        """Unlock and close the leadership session.

        TASK-1311: a session that died (PostgreSQL restarted under it) has
        already released its lock; that case logs a WARNING and never raises,
        so shutdown continues past it.
        """
        if conn is None:
            return
        release_lock_session(conn)

    @staticmethod
    def stable_ids() -> tuple[str, str, str]:
        # Compatibility for test fixtures; production admission mints in the resolver.
        from .request_identity import stable_ids
        return stable_ids(uuid.uuid4())

    def enqueue(
        self,
        *,
        sender_bot_id: str,
        target_bot_id: str,
        message: str,
        payload: dict[str, Any],
        author: AuthorReference | None = None,
        idempotency_key: str | None = None,
        project_id: str | None = None,
        task_id: str | None = None,
        message_kind: str | None = None,
        metadata: dict[str, Any] | None = None,
        max_attempts: int = 5,
        session_policy: SessionPolicy | str = SessionPolicy.CONTINUE,
        reset_reason: str | None = None,
        user_message_id: str | None = None,
        assistant_message_id: str | None = None,
        connection: Connection | None = None,
        producer: str = "bot",
        on_gate: str = "deny",
        sender_turn_id: str | None = None,
        allow_media_only: bool = False,
        refusal: str | None = None,
    ) -> tuple[DeliveryRecord, bool]:
        """``refusal``: a known admission refusal; a new row commits FAILED with it.

        ``allow_media_only``: an ordinary chat turn whose payload carries
        attachments may have empty text (TASK-425); the replayed request's own
        user-turn guard still refuses it if no attachment loads.

        ``on_gate``: under a deny gate (freeze) a new ``deny`` row raises
        ``SystemGateRefused``; ``hold`` rows are admitted and wait at the claim
        (TASK-1233). A caller passing ``connection`` must let that refusal
        propagate out of its transaction.

        ``sender_turn_id`` is the sender's turn from its verified signed turn
        context, never a request field (TASK-1249). A keyed replay keeps the
        first admission's value."""
        if self.engine is None:
            raise RuntimeError("Inter-bot delivery database unavailable")
        if connection is not None and connection.engine is not self.engine:
            raise ValueError("delivery enqueue requires the shared admission engine")
        sender = sender_bot_id.strip().lower() or "unknown"
        resolved_author = author or AuthorReference.bot(sender)
        if resolved_author.entity_type not in {"user", "bot"} or not resolved_author.entity_id:
            raise ValueError("delivery author must identify a user or bot")
        target = target_bot_id.strip().lower()
        body = message.strip()
        if not target:
            raise ValueError("target_bot_id is required")
        if not body and not allow_media_only:
            raise ValueError("message is required")
        idem = idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None
        policy = SessionPolicy(str(session_policy))
        from .inter_bot_delivery_retry import RETRY_PRODUCER
        from .request_identity import RequestIdentityResolver
        from .sessions.private_prompts import PLACEHOLDER, PRIVATE_PROMPTS, PROMPT_KEY, session_is_private

        values = {
            "sender": sender, "author_type": resolved_author.entity_type,
            "author_id": resolved_author.entity_id, "target": target,
            "message": body, "idem": idem, "project": project_id,
            "task": task_id, "kind": message_kind.upper() if message_kind else None,
            "max_attempts": max(1, min(int(max_attempts), 20)),
            "session_policy": policy.value,
            "reset_reason": (reset_reason or "").strip() or None,
            "sender_turn": (sender_turn_id or "").strip() or None,
        }
        with (nullcontext(connection) if connection is not None else self.engine.begin()) as conn:
            from .service.turn_admission import lock_target

            # Enqueue and idle context rotation share the target lock. Otherwise
            # a queued delivery could appear between the reset's queue check
            # and its durable thread rotation.
            lock_target(conn, target)
            original, private = payload, False
            if producer != RETRY_PRODUCER:  # _retry copies only an already hidden private row
                payload = {name: value for name, value in payload.items() if name != PROMPT_KEY}
                private = session_is_private(conn, payload.get("session_id"))
            if private:
                # TASK-3968: a private message's words never enter the row.
                payload = PRIVATE_PROMPTS.hide(payload, identity=(
                    target, idem or user_message_id or uuid.uuid4().hex, sender,
                    resolved_author.entity_type, resolved_author.entity_id, body,
                ))
                values["message"] = PLACEHOLDER
            # Inbox ownership is server execution state, never caller metadata
            # (including on a new retry child).
            submitted_metadata = {key: value for key, value in (metadata or {}).items() if key != INBOX}
            stamped = MaintenanceBarrier(conn, target).stamp_enqueue(submitted_metadata)
            record, duplicate = RequestIdentityResolver(conn).admit(
                values=values, payload=payload, metadata=json.loads(stamped),
                producer=producer, explicit_user=user_message_id,
                explicit_assistant=assistant_message_id,
            )
            if private and not duplicate:
                # Only an admitted request supplies words, never a refused resend.
                PRIVATE_PROMPTS.hold(payload, original)
                record = replace(record, private_text=PRIVATE_PROMPTS.text(payload))
            if not duplicate:
                # After the identity check, so a retried key already accepted
                # before the gate still gets its receipt. A refusal raises out
                # of this transaction, so the new row never commits.
                from .service.system_gate_admission import admit_enqueue

                admit_enqueue(conn, target, on_gate=on_gate)
                if payload.get("reply_mode") == "waited":
                    # One waiter per target, no 2-cycles (TASK-1253); same lock.
                    from .inter_bot_wait_admission import refuse_waited_conflict

                    refuse_waited_conflict(conn, sender=sender, target=target, delivery_id=record.id)
                DeliveryTransitionEvents.stage(conn, record)
                if refusal:
                    # A known refusal commits FAILED with the row, so it is never
                    # dispatchable nor left QUEUED for a keyed replay (TASK-2552).
                    record = self._fail_queued(conn, record.id, refusal) or record
            return record, duplicate

    def get(self, delivery_id: str, *, allowed_bot_ids: frozenset[str] | None = None) -> DeliveryRecord | None:
        if self.engine is None:
            return None
        where, params = DeliveryListFilter(allowed_bot_ids=allowed_bot_ids).where(self.engine.dialect.name)
        with self.engine.connect() as conn:
            row = conn.execute(
                sa_text(f"SELECT * FROM inter_bot_deliveries WHERE id=:id AND ({where})"),
                {"id": delivery_id, **params},
            ).mappings().first()
        return DeliveryRecord.from_mapping(row) if row else None

    def is_call_message(self, user_message_id: str) -> bool:
        """Whether this message was spoken in a voice call."""
        if self.engine is None:
            return False
        with self.engine.connect() as conn:
            metadata = conn.execute(
                sa_text("SELECT metadata_json FROM inter_bot_deliveries WHERE user_message_id=:id"),
                {"id": user_message_id},
            ).scalar_one_or_none()
        chat = metadata.get("ordinary_chat") if isinstance(metadata, dict) else None
        return bool(isinstance(chat, dict) and chat.get("voice_input"))

    def payload(self, delivery_id: str) -> dict[str, Any] | None:
        if self.engine is None:
            return None
        with self.engine.connect() as conn:
            value = conn.execute(
                sa_text("SELECT payload_json FROM inter_bot_deliveries WHERE id=:id"),
                {"id": delivery_id},
            ).scalar_one_or_none()
        return dict(value) if isinstance(value, dict) else None

    def list(
        self,
        *,
        sender_bot_id: str | None = None,
        target_bot_id: str | None = None,
        bot_id: str | None = None,
        status: str | Iterable[str] | None = None,
        idempotency_key: str | None = None,
        task_id: str | None = None,
        since: datetime | None = None,
        limit: int = 50,
        exclude_prompt_origin: bool = False,
        exclude_user_chat: bool = False,
        allowed_bot_ids: frozenset[str] | None = None,
    ) -> list[DeliveryRecord]:
        """List newest-first; ``status`` accepts one, comma-separated, or many.

        Filters run in SQL before LIMIT so private receipts neither leak nor
        crowd out selected deliveries. Internal scheduling/transport reads
        leave the exclusion flags off.
        """
        if self.engine is None:
            return []
        where, params = DeliveryListFilter(
            sender_bot_id=sender_bot_id,
            target_bot_id=target_bot_id,
            bot_id=bot_id,
            statuses=parse_statuses(status),
            idempotency_key=idempotency_key,
            task_id=task_id,
            since=since,
            exclude_prompt_origin=exclude_prompt_origin,
            exclude_user_chat=exclude_user_chat,
            allowed_bot_ids=allowed_bot_ids,
        ).where(self.engine.dialect.name)
        params["limit"] = max(1, min(int(limit), 200))
        sql = "SELECT * FROM inter_bot_deliveries WHERE " + where + " ORDER BY ordinal DESC LIMIT :limit"
        with self.engine.connect() as conn:
            rows = conn.execute(sa_text(sql), params).mappings().all()
        return [DeliveryRecord.from_mapping(row) for row in rows]

    def fail_expired_accepted_queued(self) -> list[DeliveryRecord]:
        """Dead-letter accepted queued runs outside Redis's recovery horizon."""
        if self.engine is None:
            return []
        with self.engine.begin() as conn:
            rows = conn.execute(sa_text("""
                UPDATE inter_bot_deliveries SET
                    status='FAILED', next_retry_at=NULL, available_at=now(),
                    last_error=:error, updated_at=now()
                WHERE status='QUEUED' AND transport_accepted_at IS NOT NULL
                  AND transport_accepted_at < now() - interval '7 days'
                RETURNING *
            """), {"error": EXPIRED_ACCEPTED_ERROR}).mappings().all()
            DeliveryTransitionEvents.stage(conn, *rows, reason_code="recovery_window_expired")
            for row in rows:
                settle_expired_accepted(conn, row)
        return [DeliveryRecord.from_mapping(row) for row in rows]

    def eligible_targets(self, limit: int = 100) -> list[str]:
        if self.engine is None:
            return []
        self.fail_expired_accepted_queued()
        with self.engine.connect() as conn:
            rows = conn.execute(sa_text("""
                SELECT target_bot_id, min(ordinal) AS first_ordinal
                FROM inter_bot_deliveries
                WHERE status='QUEUED' AND available_at <= now()
                GROUP BY target_bot_id
                ORDER BY first_ordinal
                LIMIT :limit
            """), {"limit": limit}).all()
            # TASK-1308: now() is the transaction time, so it is the exact
            # cutoff the scan above used, empty result included.
            scan_at = conn.execute(sa_text("SELECT now()")).scalar_one()
        self.last_scan_at = scan_at
        return [row[0] for row in rows]

    #: TASK-1308: DB time of the last successful eligibility scan. Only a scan
    #: moves it; deadline queries never do.
    last_scan_at: datetime | None = None

    def next_due_after(self, watermark: datetime) -> tuple[datetime | None, datetime]:
        """``(earliest QUEUED available_at after watermark, DB now)``.

        Read only. A row that became due since the last scan is still found
        (the scan never saw it ripe), while a row already ripe at the last
        scan but unclaimable is excluded, so it can't shorten the wait again.
        """
        if self.engine is None:
            raise RuntimeError("delivery store has no engine")
        with self.engine.connect() as conn:
            row = conn.execute(sa_text("""
                SELECT min(available_at), now()
                FROM inter_bot_deliveries
                WHERE status='QUEUED' AND available_at > :watermark
            """), {"watermark": watermark}).one()
        return row[0], row[1]

    @staticmethod
    def _explicit_stop_requested(conn, turn_id: str) -> bool:
        """Only a human Stop of this delivery's own turn ends its retry chain."""
        raw = conn.execute(sa_text(
            "SELECT request_json FROM turn_logs WHERE id=:turn_id"
        ), {"turn_id": turn_id}).scalar_one_or_none()
        try:
            request = json.loads(raw) if raw else {}
        except (TypeError, ValueError):
            return False
        audit = request.get("abort_request") if isinstance(request, dict) else None
        from .service.user_stop_hold import USER_STOP_SOURCES

        return isinstance(audit, dict) and audit.get("source") in USER_STOP_SOURCES

    @staticmethod
    def _stopped_turn_settlement(conn, turn_id: str) -> tuple[str, str]:
        """A started run was delivered, even when the user stopped it mid-work.

        Transport acceptance alone is not evidence of a run: it is stamped
        before the stream generator starts. A bound agent request or saved
        response proves the target actually began work; an unstarted
        reservation remains cancellable with the original notice semantics.
        """
        started = conn.execute(sa_text("""
            SELECT agent_request_id IS NOT NULL OR NULLIF(response_text, '') IS NOT NULL
            FROM turn_logs WHERE id=:turn_id
        """), {"turn_id": turn_id}).scalar_one_or_none()
        if started:
            return (
                "status='DELIVERED', delivered_at=COALESCE(delivered_at, now()), "
                "metadata_json=jsonb_set(COALESCE(metadata_json, '{}'::jsonb), "
                "'{stopped_after_start}', 'true'::jsonb), "
                "last_error='Stopped by user after it ran'",
                "user_stop_after_start",
            )
        return "status='CANCELLED', last_error='Stopped by user'", "user_stop"

    def cancel_stopped_claim(self, delivery_id: str, claim_token: str) -> DeliveryRecord | None:
        """Fence an explicitly stopped delivery, but never an unrelated steer."""
        if self.engine is None or not claim_token:
            return None
        with self.engine.begin() as conn:
            row = conn.execute(sa_text("""
                SELECT turn_id, delivery_mode FROM inter_bot_deliveries
                WHERE id=:id AND status='DISPATCHING' AND claim_token=:claim
                FOR UPDATE
            """), {"id": delivery_id, "claim": claim_token}).mappings().first()
            if not row or row["delivery_mode"] != "turn" or not self._explicit_stop_requested(conn, row["turn_id"]):
                return None
            settlement, reason_code = self._stopped_turn_settlement(conn, row["turn_id"])
            stopped = conn.execute(sa_text(f"""
                UPDATE inter_bot_deliveries SET {settlement},
                    lease_expires_at=NULL, claim_token=NULL, claim_owner=NULL,
                    next_retry_at=NULL, updated_at=now()
                WHERE id=:id AND status='DISPATCHING' AND claim_token=:claim
                RETURNING *
            """), {"id": delivery_id, "claim": claim_token}).mappings().first()
            DeliveryTransitionEvents.stage(conn, stopped, reason_code=reason_code)
        return DeliveryRecord.from_mapping(stopped) if stopped else None

    def claim_next(
        self, target_bot_id: str, *, claim_owner: str, steer_capable: bool | frozenset[str],
        lease_seconds: int = 300,
        inbox_run: InboxRunBinding | None = None,
    ) -> DeliveryRecord | None:
        from .inter_bot_delivery_claim import DeliveryClaim

        return DeliveryClaim.claim_next(
            self, target_bot_id, claim_owner=claim_owner,
            steer_capable=steer_capable, lease_seconds=lease_seconds, inbox_run=inbox_run,
        )

    def mark_transport_accepted(self, delivery_id: str, claim_token: str) -> bool:
        if self.engine is None or not claim_token:
            return False
        with self.engine.begin() as conn:
            target = conn.execute(sa_text(
                "SELECT target_bot_id FROM inter_bot_deliveries WHERE id=:id"
            ), {"id": delivery_id}).scalar_one_or_none()
            if target is None:
                return False
            from .service.turn_admission import lock_target

            lock_target(conn, target)
            row = conn.execute(sa_text(
                "SELECT * FROM inter_bot_deliveries WHERE id=:id FOR UPDATE"
            ), {"id": delivery_id}).mappings().first()
            if not row or row["claim_token"] != claim_token or row["status"] not in {"STEERING", "DISPATCHING"}:
                return False
            if inbox_marker(row) is not None:
                # Inbox acceptance requires the original write/run proof,
                # not the legacy transport-only receipt.
                return False
            if (row.get("metadata_json") or {}).get("message_route") and row["transport_accepted_at"] is None:
                from .route_dispatch_gate import check_route_claim

                if check_route_claim(conn, row, self.config) is None:
                    return False
            result = conn.execute(sa_text("""
                UPDATE inter_bot_deliveries
                SET transport_accepted_at=COALESCE(transport_accepted_at, now()), updated_at=now()
                WHERE id=:id AND status IN ('STEERING','DISPATCHING') AND claim_token=:claim_token
            """), {"id": delivery_id, "claim_token": claim_token})
            if result.rowcount:
                record_event(conn, row, EventKind.ACCEPTED, {"turn_id": row.get("target_turn_id")})
        return bool(result.rowcount)

    def retract_transport_accepted(self, delivery_id: str, claim_token: str) -> None:
        """Undo this claim's acceptance when its stream never started (TASK-3736)."""
        if self.engine is None or not claim_token:
            return
        with self.engine.begin() as conn:
            conn.exec_driver_sql("SET LOCAL lock_timeout = '2s'")
            conn.execute(sa_text("""
                UPDATE inter_bot_deliveries SET transport_accepted_at=NULL, updated_at=now()
                WHERE id=:id AND status='DISPATCHING' AND claim_token=:claim_token
            """), {"id": delivery_id, "claim_token": claim_token})

    def note_start_started(self, delivery_id: str, claim_token: str) -> bool:
        """TASK-2480: a START's run produced its first frame; its attempt RAN."""
        if self.engine is None or not claim_token:
            return False
        with self.engine.begin() as conn:
            row = conn.execute(sa_text("""
                SELECT * FROM inter_bot_deliveries
                WHERE id=:id AND status='DISPATCHING' AND claim_token=:claim_token
            """), {"id": delivery_id, "claim_token": claim_token}).mappings().first()
            if row is None:
                return False
            return record_event(conn, row, EventKind.STARTED, {"turn_id": row.get("turn_id")})

    def renew_lease(
        self, delivery_id: str, claim_token: str, *, lease_seconds: int = 300
    ) -> bool:
        if self.engine is None or not claim_token:
            return False
        with self.engine.begin() as conn:
            result = conn.execute(sa_text("""
                UPDATE inter_bot_deliveries
                SET lease_expires_at=now() + (:lease * interval '1 second'), updated_at=now()
                WHERE id=:id AND status IN ('STEERING','DISPATCHING') AND claim_token=:claim_token
            """), {
                "id": delivery_id,
                "claim_token": claim_token,
                "lease": max(60, lease_seconds),
            })
        return bool(result.rowcount)

    def park_accepted_steer(self, delivery_id: str, claim_token: str) -> DeliveryRecord | None:
        """TASK-2480: an accepted bot steer waits STEERING for its STARTED."""
        from .inter_bot_delivery_steer_fence import SteerLifecycleFence

        return SteerLifecycleFence(self).park_accepted(delivery_id, claim_token)

    def mark_delivered(
        self,
        delivery_id: str,
        claim_token: str,
        *,
        response_model: str | None,
        response_chars: int,
    ) -> DeliveryRecord | None:
        """Settle a claim DELIVERED, fenced by its claim token.

        TASK-1300: a steer claim whose own command was already reported
        rejected (``steer_rejected_pending``) settles as a re-queue instead.
        The marker check and the DELIVERED write share one transaction and row
        lock, so a rejection either lands first (re-queue here) or waits for
        DELIVERED and reopens it; it can never fall between them.
        """
        if self.engine is None or not claim_token:
            return None
        values = {"id": delivery_id, "claim_token": claim_token,
                  "model": response_model, "chars": response_chars}
        with self.engine.begin() as conn:
            claim = conn.execute(sa_text("""
                SELECT * FROM inter_bot_deliveries
                WHERE id=:id AND status IN ('STEERING','DISPATCHING') AND claim_token=:claim_token
                FOR UPDATE
            """), values).mappings().first()
            if claim is None:
                return None
            if inbox_marker(claim) is not None:
                # Dedicated inbox ack must prove acceptance AND persistence.
                return None
            if claim["status"] == "DISPATCHING" and has_conflict(claim):
                # TASK-2480: an earlier rejected attempt turned out to have run.
                return fail_conflict(conn, claim, "completed_with_conflict")
            if claim["status"] == "STEERING" and (
                    pending_rejection(claim) is not None or has_conflict(claim)):
                return self.requeue_claim(conn, delivery_id, claim_token, "", delay_seconds=1)
            if claim["status"] == "DISPATCHING":
                # TASK-2480: the START ran to completion; one terminal per attempt.
                record_event(conn, claim, EventKind.DONE, {"chars": response_chars})
            row = conn.execute(sa_text("""
                UPDATE inter_bot_deliveries SET
                    status='DELIVERED', delivered_at=now(), lease_expires_at=NULL,
                    claim_token=NULL, claim_owner=NULL, next_retry_at=NULL, last_error=NULL,
                    outcome=CASE WHEN status='DISPATCHING' THEN 'done' ELSE outcome END,
                    response_model=:model, response_chars=:chars, updated_at=now()
                WHERE id=:id AND status IN ('STEERING','DISPATCHING') AND claim_token=:claim_token
                RETURNING *
            """), values).mappings().first()
            DeliveryTransitionEvents.stage(conn, row)
        return DeliveryRecord.from_mapping(row) if row else None

    def requeue(
        self,
        delivery_id: str,
        claim_token: str,
        error: str,
        *,
        delay_seconds: float,
        clear_delivery_mode: bool = False,
        reject_steer_target: bool = False,
        refund_attempt: bool = False,
        metadata_merge: Mapping[str, Any] | None = None,
    ) -> DeliveryRecord | None:
        """Return a claimed delivery to QUEUED, fenced by its claim token.

        ``metadata_merge`` is shallow-merged (jsonb ``||``) into metadata_json
        in the same UPDATE as the QUEUED transition, so the caller's state
        advances atomically with the requeue (TASK-1251). The explicit-Stop
        CANCELLED branch never applies it.
        """
        if self.engine is None or not claim_token:
            return None
        with self.engine.begin() as conn:
            return self.requeue_claim(
                conn, delivery_id, claim_token, error, delay_seconds=delay_seconds,
                clear_delivery_mode=clear_delivery_mode, reject_steer_target=reject_steer_target,
                refund_attempt=refund_attempt, metadata_merge=metadata_merge,
            )

    @classmethod
    def requeue_claim(
        cls,
        conn: Connection,
        delivery_id: str,
        claim_token: str,
        error: str,
        *,
        delay_seconds: float,
        clear_delivery_mode: bool = False,
        reject_steer_target: bool = False,
        refund_attempt: bool = False,
        metadata_merge: Mapping[str, Any] | None = None,
    ) -> DeliveryRecord | None:
        """``requeue`` inside the caller's transaction (TASK-1233 hold revoke).

        The one QUEUED-return authority for a claimed delivery: the caller
        supplies the transaction and its locks; the claim token fences it.
        """
        if not claim_token:
            return None
        values = {
            "id": delivery_id,
            "claim_token": claim_token,
            "delay": max(0.0, float(delay_seconds)),
            "error": error[:4000],
            "metadata_merge": json.dumps(dict(metadata_merge or {})),
        }
        if clear_delivery_mode and reject_steer_target:
            raise ValueError("clear_delivery_mode and reject_steer_target are mutually exclusive")
        steering = conn.execute(sa_text("""
            SELECT * FROM inter_bot_deliveries
            WHERE id=:id AND status='STEERING' AND claim_token=:claim_token FOR UPDATE
        """), values).mappings().first()
        if steering is not None:
            if has_conflict(steering):
                return fail_conflict(conn, steering, "settled_with_conflict")
        proof = pending_rejection(steering) if steering is not None else None
        marker = inbox_marker(steering) if steering is not None else None
        if marker is not None:
            if marker.get("phase") != "claimed":
                # WRITING may have crossed SDK admission. No generic requeue,
                # even on timeout, Stop, teardown or a local not_written.
                return None
            clear_delivery_mode, reject_steer_target, refund_attempt = True, False, True
            metadata_merge = {**dict(metadata_merge or {}), INBOX: None}
            values["metadata_merge"] = json.dumps(metadata_merge)
        if proof is not None:
            # TASK-1300: this claim's own command is proven not to have run, so
            # whatever the caller saw, the row leaves its target at k+1 rather
            # than replaying the frozen k.
            # TASK-2480: NOT_RUN at max attempts is FAILED, never re-queued.
            if not_run_exhausted(steering):
                return fail_not_run_exhausted(conn, steering, proof)
            record_not_run(conn, steering, proof)
            metadata = steering.get("metadata_json") or {}
            clear_delivery_mode, reject_steer_target, refund_attempt = False, True, True
            metadata_merge = {**dict(metadata_merge or {}), **rejection_merge(metadata, proof, steering)}
            values["metadata_merge"] = json.dumps(metadata_merge)
            values["error"] = rejection_error(proof, int(metadata.get("steer_generation") or 0))
        claim = conn.execute(sa_text("""
            SELECT turn_id, delivery_mode FROM inter_bot_deliveries
            WHERE id=:id AND status='DISPATCHING' AND claim_token=:claim_token FOR UPDATE
        """), values).mappings().first()
        if claim and claim["delivery_mode"] == "turn" and cls._explicit_stop_requested(conn, claim["turn_id"]):
            settlement, reason_code = cls._stopped_turn_settlement(conn, claim["turn_id"])
            row = conn.execute(sa_text(f"""
                UPDATE inter_bot_deliveries SET {settlement}, lease_expires_at=NULL,
                    claim_token=NULL, claim_owner=NULL, next_retry_at=NULL, updated_at=now()
                WHERE id=:id AND status='DISPATCHING' AND claim_token=:claim_token RETURNING *
            """), values).mappings().first()
            DeliveryTransitionEvents.stage(conn, row, reason_code=reason_code)
            return DeliveryRecord.from_mapping(row) if row else None
        if claim and claim["delivery_mode"] == "turn":
            protocol_state = conn.execute(sa_text(
                "SELECT terminal_protocol_state FROM turn_logs WHERE id=:turn_id"
            ), {"turn_id": claim["turn_id"]}).scalar_one_or_none()
            if protocol_state is not None and protocol_state != "reserved":
                # All live requeue callers share this authority. A consumed
                # protocol ID cannot run again after a transient stream error.
                # Keep the claim, but make it eligible for delivery recovery;
                # the terminal owner first observes/commits, then expiry settles.
                row = conn.execute(sa_text("""
                    UPDATE inter_bot_deliveries SET lease_expires_at=now(),
                        last_error=:error, updated_at=now()
                    WHERE id=:id AND status='DISPATCHING' AND claim_token=:claim_token
                    RETURNING *
                """), values).mappings().first()
                DeliveryTransitionEvents.stage(conn, row, reason_code="terminal_recovery_pending")
                return DeliveryRecord.from_mapping(row) if row else None
        mode_reset = (
            ", delivery_mode=NULL, target_turn_id=NULL, transport_accepted_at=NULL"
            if clear_delivery_mode else ""
        )
        steer_rejected = (
            ", delivery_mode='steer_rejected', transport_accepted_at=NULL"
            + (", attempt_no=attempt_no + 1" if proof is not None else "")
            if reject_steer_target else ""
        )
        attempt_refund = ", attempt_count=GREATEST(attempt_count - 1, 0)" if refund_attempt else ""
        metadata = (
            ", metadata_json=metadata_json || CAST(:metadata_merge AS jsonb)"
            if metadata_merge else ""
        )
        row = conn.execute(sa_text(f"""
            UPDATE inter_bot_deliveries SET
                status='QUEUED', available_at=now() + (:delay * interval '1 second'),
                next_retry_at=now() + (:delay * interval '1 second'),
                lease_expires_at=NULL, claim_token=NULL, claim_owner=NULL,
                last_error=:error, updated_at=now(){mode_reset}{steer_rejected}{attempt_refund}{metadata}
            WHERE id=:id AND status IN ('STEERING','DISPATCHING') AND claim_token=:claim_token
            RETURNING *
        """), values).mappings().first()
        DeliveryTransitionEvents.stage(conn, row)
        if row and row.get("reset_status") not in RESERVATION_KEPT_RESET_STATUSES:
            conn.execute(sa_text(
                "DELETE FROM turn_logs WHERE id=:turn_id AND status='reserved'"
            ), {"turn_id": row["turn_id"]})
        return DeliveryRecord.from_mapping(row) if row else None

    def recover_context_overflow(
        self,
        delivery_id: str,
        claim_token: str,
        *,
        backend: str | None,
        error: str,
    ) -> DeliveryRecord | None:
        if self.engine is None or not claim_token:
            return None
        from .agent_context import recover_delivery_after_overflow

        with self.engine.begin() as conn:
            # Follow claim_next's lock order: target first, then delivery row.
            # The preliminary read is not authority; status, claim and target
            # are checked again under the row lock before any mutation.
            target = conn.execute(sa_text("""
                SELECT target_bot_id FROM inter_bot_deliveries WHERE id=:id
            """), {"id": delivery_id}).scalar_one_or_none()
            if not target:
                return None
            from .service.turn_admission import lock_target

            lock_target(conn, target)
            head = conn.execute(sa_text("""
                SELECT * FROM inter_bot_deliveries
                WHERE id=:id AND status='DISPATCHING' AND claim_token=:claim
                FOR UPDATE
            """), {"id": delivery_id, "claim": claim_token}).mappings().first()
            if not head or head["target_bot_id"] != target:
                return None
            # Legacy overflow retry deletes and replaces the same TurnLog ID.
            # A marked outcome must survive; explicit retries use a new delivery.
            if conn.execute(sa_text(
                "SELECT terminal_protocol_state FROM turn_logs WHERE id=:turn"
            ), {"turn": head["turn_id"]}).scalar_one_or_none() is not None:
                return None
            # Generic overflow recovery rotates the active personal thread and
            # changes the logical RPC. Automation must never take that path.
            if (head.get("metadata_json") or {}).get("prompt_schedule"):
                return None
            payload = head["payload_json"] if isinstance(head["payload_json"], dict) else {}
            user_id = resolve_delivery_user(self.config, payload.get("user"))
            row = recover_delivery_after_overflow(
                conn,
                head=head,
                backend=backend,
                user_id=user_id,
                error=error,
            )
        return DeliveryRecord.from_mapping(row) if row else None

    def fail_claim(
        self, delivery_id: str, claim_token: str, error: str, *,
        connection: Connection | None = None,
    ) -> DeliveryRecord | None:
        """Fail a claimed row; ``connection`` joins the caller's transaction
        (TASK-1231B: fail the claim and insert its restart retry atomically)."""
        if self.engine is None or not claim_token:
            return None
        with (nullcontext(connection) if connection is not None else self.engine.begin()) as conn:
            row = conn.execute(sa_text("""
                UPDATE inter_bot_deliveries SET status='FAILED',
                    lease_expires_at=NULL, claim_token=NULL, claim_owner=NULL, next_retry_at=NULL,
                    last_error=:error, updated_at=now()
                WHERE id=:id AND status IN ('STEERING','DISPATCHING') AND claim_token=:claim_token
                  AND jsonb_typeof(metadata_json->'_inbox') IS DISTINCT FROM 'object'
                RETURNING *
            """), {
                "id": delivery_id,
                "claim_token": claim_token,
                "error": error[:4000],
            }).mappings().first()
            DeliveryTransitionEvents.stage(conn, row)
            if row and has_conflict(row):
                # TASK-2480: conflict precedence holds on failure settlement
                # too: visible UNKNOWN, and no automatic resend (see retry).
                failed = fail_conflict(conn, row, "failed_with_conflict")
                row = conn.execute(sa_text(
                    "SELECT * FROM inter_bot_deliveries WHERE id=:id"
                ), {"id": failed.id}).mappings().first() if failed else row
            elif row and EventKind.STARTED in kinds_for(conn, row["id"], int(row.get("attempt_no") or 1)):
                # TASK-2480: it started and did not finish -> UNCERTAIN, shown as
                # UNKNOWN unless the §4.4 resend (restart retry) replaces it.
                record_event(conn, row, EventKind.UNCERTAIN, {"error": error[:200]})
                row = conn.execute(sa_text(
                    "UPDATE inter_bot_deliveries SET outcome='unknown' WHERE id=:id RETURNING *"
                ), {"id": row["id"]}).mappings().first()
            if row:
                from .service.turn_terminal_reservations import interrupt_protocol_reservation
                interrupt_protocol_reservation(conn, row["turn_id"], status="error",
                                               error_text=error[:4000], audit={"cause": "delivery_failed"})
                conn.execute(sa_text("""
                    UPDATE turn_logs SET status='error', end_reason='error',
                        error_text=:error, ended_at=now()
                    WHERE id=:turn_id AND status='reserved'
                      AND terminal_protocol_state IS NULL
                """), {"turn_id": row["turn_id"], "error": error[:4000]})
        return DeliveryRecord.from_mapping(row) if row else None

    def mark_failed(self, delivery_id: str, error: str) -> DeliveryRecord | None:
        """Terminally fail a non-dispatching row (validation/dead-letter setup)."""
        if self.engine is None:
            return None
        with self.engine.begin() as conn:
            return self._fail_queued(conn, delivery_id, error)

    @staticmethod
    def _fail_queued(conn, delivery_id: str, error: str) -> DeliveryRecord | None:
        row = conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET status='FAILED',
                lease_expires_at=NULL, claim_token=NULL, claim_owner=NULL, next_retry_at=NULL,
                last_error=:error, updated_at=now()
            WHERE id=:id AND status = 'QUEUED' RETURNING *
        """), {"id": delivery_id, "error": error[:4000]}).mappings().first()
        DeliveryTransitionEvents.stage(conn, row)
        if row:
            from .service.turn_terminal_reservations import interrupt_protocol_reservation
            interrupt_protocol_reservation(conn, row["turn_id"], status="error",
                                           error_text=error[:4000], audit={"cause": "delivery_failed"})
        return DeliveryRecord.from_mapping(row) if row else None

    @staticmethod
    def cancel_unaccepted_locked(
        conn, candidate: dict, reason: str | None = None, *,
        allow_accepted_queued: bool = False,
    ) -> dict | None:
        """Cancel a target-locked, unaccepted delivery without leaving a FIFO head.

        QUEUED rows may keep delivery_mode='turn' after their reservation was
        removed during requeue; absence of that row is not ambiguous evidence.
        An actual DISPATCHING claim must prove its reservation is unstarted.
        """
        if candidate.get("transport_accepted_at") is not None and not (
            allow_accepted_queued and candidate["status"] == QUEUED
        ):
            return None
        if candidate["status"] == "DISPATCHING":
            from .service.turn_admission import release_reservation

            if not release_reservation(
                None, candidate["turn_id"], connection=conn,
                delivery_id=candidate["id"], bot_id=candidate["target_bot_id"],
                trigger_message_id=candidate["user_message_id"],
            ):
                return None
        elif candidate["status"] != QUEUED:
            return None
        row = conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET status='CANCELLED',
                last_error=COALESCE(:reason, last_error),
                lease_expires_at=NULL, claim_token=NULL, claim_owner=NULL,
                next_retry_at=NULL, updated_at=now()
            WHERE id=:id AND status IN ('QUEUED','DISPATCHING')
              AND (:allow_accepted OR transport_accepted_at IS NULL) RETURNING *
        """), {"id": candidate["id"], "reason": reason,
               "allow_accepted": allow_accepted_queued}).mappings().first()
        DeliveryTransitionEvents.stage(conn, row)
        if row and candidate["status"] == QUEUED:
            conn.execute(sa_text(
                "DELETE FROM turn_logs WHERE id=:turn_id AND status='reserved'"
            ), {"turn_id": row["turn_id"]})
        return row

    def cancel(self, delivery_id: str) -> DeliveryRecord | None:
        if self.engine is None:
            return None
        with self.engine.begin() as conn:
            target = conn.execute(sa_text(
                "SELECT target_bot_id FROM inter_bot_deliveries WHERE id=:id"
            ), {"id": delivery_id}).scalar_one_or_none()
            if not target:
                return None
            # Same lock order as claim_next: target advisory lock, then row lock.
            from .service.turn_admission import lock_target
            lock_target(conn, target)
            current = conn.execute(sa_text("""
                SELECT * FROM inter_bot_deliveries WHERE id=:id FOR UPDATE
            """), {"id": delivery_id}).mappings().first()
            row = self.cancel_queued_locked(conn, current) if current else None
        return DeliveryRecord.from_mapping(row) if row else None

    @classmethod
    def cancel_queued_locked(cls, conn, current: dict, reason: str | None = None) -> dict | None:
        """The one rule for cancelling a QUEUED delivery on request.

        ``current`` is locked under its target lock. Shared by ``cancel`` and
        the user-Stop hold's Cancel all (TASK-1327). Accepted, queued
        *ordinary* callbacks may still be cancelled (legacy); routed and
        scheduled work keep the no-abort-after-acceptance invariant.
        """
        if current["status"] != QUEUED:
            return None
        origin = current.get("metadata_json") or {}
        return cls.cancel_unaccepted_locked(
            conn, current, reason,
            allow_accepted_queued=not (origin.get("prompt_schedule") or origin.get("message_route")),
        )

    def turn_state(self, delivery_id: str) -> tuple[str | None, datetime | None]:
        if self.engine is None:
            return None, None
        with self.engine.connect() as conn:
            row = conn.execute(sa_text("""
                SELECT t.status, t.ended_at
                FROM inter_bot_deliveries d
                LEFT JOIN turn_logs t ON t.id=d.turn_id
                WHERE d.id=:id
            """), {"id": delivery_id}).first()
        return (row[0], row[1]) if row else (None, None)

    def validate_claim(
        self,
        *,
        delivery_id: str,
        claim_token: str,
        target_bot_id: str,
        turn_id: str,
        user_message_id: str,
        bridge_request_id: str,
    ) -> bool:
        if self.engine is None:
            return False
        from .inter_bot_claim_validation import validate_delivery_claim

        with self.engine.connect() as conn:
            return validate_delivery_claim(
                conn, delivery_id=delivery_id, claim_token=claim_token,
                target_bot_id=target_bot_id, turn_id=turn_id,
                user_message_id=user_message_id, bridge_request_id=bridge_request_id,
            )

    def bind_new_session_seed(self, delivery_id: str, seed: Mapping[str, Any]) -> bool:
        """Record the seed a reset delivery's provider ack must match (TASK-1579).

        A re-dispatch before any ack replaces the record, so a late ack from a
        superseded attempt cannot complete the reset; an acknowledged
        delivery's record is final.
        """
        if self.engine is None:
            return False
        with self.engine.begin() as conn:
            return conn.execute(sa_text("""
                UPDATE inter_bot_deliveries
                SET metadata_json=jsonb_set(COALESCE(metadata_json, '{}'::jsonb),
                                           '{new_session_seed}', CAST(:seed AS jsonb)),
                    updated_at=now()
                WHERE id=:id AND status='DISPATCHING'
                  AND metadata_json->'new_session_provider_ack' IS NULL
            """), {"id": delivery_id, "seed": json.dumps(dict(seed))}).rowcount == 1

    def recover_expired(self, *, live_owner: str | None = None) -> list[DeliveryRecord]:
        """Recover expired claims; singleton fencing excludes live peers.

        Body lives in ``inter_bot_delivery_recovery`` (TASK-1286 D0).
        """
        from .inter_bot_delivery_recovery import DeliveryLeaseRecovery

        return DeliveryLeaseRecovery.recover_expired(self, live_owner=live_owner)

    def expire_own_claims(self, *, claim_owner: str, turn_ids: list[str]) -> list[str]:
        """Release confirmed-stopped turn claims at shutdown (TASK-1286)."""
        from .inter_bot_delivery_recovery import DeliveryLeaseRecovery

        return DeliveryLeaseRecovery.expire_own_claims(self, claim_owner=claim_owner, turn_ids=turn_ids)
