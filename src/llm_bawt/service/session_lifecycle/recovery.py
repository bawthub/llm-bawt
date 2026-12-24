"""Fail closed on accepted reset commands without replaying provider side effects."""
from __future__ import annotations

from sqlalchemy import text

from agent_bridge.maintenance import is_new_command

from ...inter_bot_delivery_ledger import DeliveryTransitionEvents
from ...inter_bot_delivery_record import DeliveryRecord
from ..turn_terminal_protocol import OBSERVATION_STATES


class NewSessionRecovery:
    @staticmethod
    def fail_missing_typed_receipt(engine, delivery_id: str, reason: str) -> DeliveryRecord | None:
        """Never advertise a completed typed reset without an exact receipt."""
        with engine.begin() as conn:
            row = conn.execute(text("""
                UPDATE inter_bot_deliveries SET status='FAILED',
                    next_retry_at=NULL, last_error=:reason,
                    metadata_json=jsonb_set(metadata_json, '{new_session_ambiguous}',
                                            'true'::jsonb), updated_at=now()
                WHERE id=:id AND status='DELIVERED'
                  AND transport_accepted_at IS NOT NULL
                  AND metadata_json->'new_session_intent'->>'origin' IN ('chat_command', 'scheduler')
                  AND session_policy='continue'
                  AND metadata_json->'new_session_receipt' IS NULL
                  AND NOT (metadata_json @>
                      '{"stopped_after_start": true, "new_session_ambiguous": true}'::jsonb)
                RETURNING *
            """), {"id": delivery_id, "reason": reason[:4000]}).mappings().one_or_none()
            DeliveryTransitionEvents.stage(conn, row, reason_code="reset_receipt_missing")
        return DeliveryRecord.from_mapping(row) if row else None

    @staticmethod
    def fail_missing_policy_receipt(engine, delivery_id: str, reason: str) -> DeliveryRecord | None:
        """Terminalize a delivered follow-up with no verified provider reset."""
        with engine.begin() as conn:
            row = conn.execute(text("""
                UPDATE inter_bot_deliveries SET status='FAILED',
                    next_retry_at=NULL, last_error=:reason,
                    metadata_json=jsonb_set(metadata_json, '{new_session_ambiguous}',
                                            'true'::jsonb), updated_at=now()
                WHERE id=:id AND status='DELIVERED'
                  AND transport_accepted_at IS NOT NULL AND delivery_mode='turn'
                  AND session_policy IN ('reset_retain_history', 'reset_without_history')
                  AND metadata_json->'new_session_receipt' IS NULL
                  AND NOT (metadata_json @>
                      '{"stopped_after_start": true, "new_session_ambiguous": true}'::jsonb)
                RETURNING *
            """), {"id": delivery_id, "reason": reason[:4000]}).mappings().one_or_none()
            DeliveryTransitionEvents.stage(conn, row, reason_code="reset_receipt_missing")
        return DeliveryRecord.from_mapping(row) if row else None

    @classmethod
    def refuse_accepted_replay(cls, conn, head) -> bool:
        """A queued accepted reset has no proven cross-restart bridge dedupe."""
        if head.get("transport_accepted_at") is None or not cls.is_reset(head):
            return False
        reason = "accepted reset was requeued; outcome ambiguous without replay proof"
        DeliveryTransitionEvents.stage(conn, conn.execute(text("""
            UPDATE inter_bot_deliveries SET status='FAILED',
                next_retry_at=NULL, last_error=:reason,
                metadata_json=jsonb_set(metadata_json, '{new_session_ambiguous}',
                                        'true'::jsonb), updated_at=now()
            WHERE id=:id AND status='QUEUED' RETURNING *
        """), {"id": head["id"], "reason": reason}).mappings().first(), reason_code="reset_ambiguous")
        conn.execute(text("""
            UPDATE turn_logs SET status='error', end_reason='error',
                error_text=:reason, ended_at=COALESCE(ended_at, now())
            WHERE id=:turn AND ended_at IS NULL
              AND terminal_protocol_state IS NULL
        """), {"turn": head["turn_id"], "reason": reason})
        return True

    @staticmethod
    def is_reset(row) -> bool:
        if row.get("session_policy") not in (None, "continue"):
            return True
        metadata = row.get("metadata_json") or {}
        if metadata.get("new_session_intent"):
            return True
        payload = row.get("payload_json") or {}
        messages = payload.get("messages") or []
        if messages and isinstance(messages[-1], dict):
            content = messages[-1].get("content")
            return is_new_command(content if isinstance(content, str) else None)
        return False

    @staticmethod
    def mark_ambiguous(conn, *, delivery_id: str, claim_token: str | None,
                       reason: str, status: str = "DISPATCHING") -> DeliveryRecord | None:
        """Settle a single claim, preserving ambiguous acceptance evidence.

        A turn its terminal owner still holds open keeps its claim: its outcome
        is not known yet. The lease expires now, so delivery recovery settles
        the claim from whatever that owner commits.
        """
        params = {"id": delivery_id, "token": claim_token or "",
                  "status": status, "reason": reason[:4000]}
        row = conn.execute(text("""
            SELECT * FROM inter_bot_deliveries
            WHERE id=:id AND status=:status AND claim_token=:token
              AND transport_accepted_at IS NOT NULL FOR UPDATE
        """), params).mappings().one_or_none()
        if row is None:
            return None
        from ...inter_bot_delivery import InterBotDeliveryStore
        from ...inter_bot_delivery_recovery import DeliveryLeaseRecovery

        # Hold the delivery fence, then serialize with Stop's audit writer.
        # Choose once before writing: a transient FAILED would also fire the
        # batch-head settlement trigger and need its own misleading event.
        turn = conn.execute(text("""
            SELECT terminal_protocol_state FROM turn_logs
            WHERE id=:turn FOR NO KEY UPDATE
        """), {"turn": row["turn_id"]}).mappings().one_or_none()
        user_stopped = (row["delivery_mode"] == "turn"
                        and InterBotDeliveryStore._explicit_stop_requested(conn, row["turn_id"]))
        if (not user_stopped and turn is not None
                and turn["terminal_protocol_state"] in OBSERVATION_STATES):
            pending = conn.execute(text("""
                UPDATE inter_bot_deliveries SET lease_expires_at=now(),
                    last_error=:reason, updated_at=now()
                WHERE id=:id RETURNING *
            """), params).mappings().one()
            DeliveryTransitionEvents.stage(conn, pending, reason_code="terminal_recovery_pending")
            return DeliveryRecord.from_mapping(pending)
        settlement = "status='FAILED', last_error=:reason"
        reason_code = "reset_ambiguous"
        if user_stopped:
            settlement, reason_code = InterBotDeliveryStore._stopped_turn_settlement(conn, row["turn_id"])
        # Evidence is metadata-only, not a second terminal transition. Keep it
        # separate because the shared started-Stop settlement also merges metadata.
        conn.execute(text("""
            UPDATE inter_bot_deliveries SET metadata_json=jsonb_set(
                jsonb_set(metadata_json, '{new_session_ambiguous}', 'true'::jsonb),
                '{new_session_ambiguous_reason}', to_jsonb(CAST(:reason AS text)))
            WHERE id=:id
        """), params)
        row = conn.execute(text(f"""
            UPDATE inter_bot_deliveries SET {settlement},
                claim_token=NULL, claim_owner=NULL, lease_expires_at=NULL,
                next_retry_at=NULL, updated_at=now()
            WHERE id=:id AND status=:status AND claim_token=:token
              AND transport_accepted_at IS NOT NULL RETURNING *
        """), params).mappings().one()
        DeliveryTransitionEvents.stage(conn, row, reason_code=reason_code)
        if user_stopped:
            # Active protocol turns belong to their immutable terminal owner.
            if turn and turn["terminal_protocol_state"] in (None, "reserved"):
                DeliveryLeaseRecovery._settle_stopped_turn(conn, row["turn_id"])
        else:
            conn.execute(text("""
                UPDATE turn_logs SET status='error', end_reason='error',
                    error_text=:reason, ended_at=COALESCE(ended_at, now())
                WHERE id=:turn AND ended_at IS NULL
                  AND terminal_protocol_state IS NULL
            """), {"turn": row["turn_id"], "reason": reason[:4000]})
        return DeliveryRecord.from_mapping(row)
