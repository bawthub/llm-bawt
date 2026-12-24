"""Fail closed on accepted reset commands without replaying provider side effects."""
from __future__ import annotations

from sqlalchemy import text

from agent_bridge.maintenance import is_new_command

from ...delivery.settle import FAILED, QUEUED, settle, settle_stopped, settle_where
from ...inter_bot_delivery_ledger import DeliveryTransitionEvents
from ...inter_bot_delivery_record import DeliveryRecord
from ..turn_terminal_protocol import OBSERVATION_STATES
from ..turn_terminal_reservations import interrupt_protocol_reservation


def _fail_without_receipt(conn, delivery_id: str, reason: str, which: str):
    """Fail one accepted, DELIVERED reset (``which`` kind) that has no receipt."""
    rows = settle_where(
        conn, FAILED,
        "d.id=:id AND d.status='DELIVERED' AND d.transport_accepted_at IS NOT NULL"
        f" AND {which} AND d.metadata_json->'new_session_receipt' IS NULL"
        " AND NOT (d.metadata_json @>"
        """ '{"stopped_after_start": true, "new_session_ambiguous": true}'::jsonb)""",
        {"id": delivery_id}, error=reason, metadata={"new_session_ambiguous": True},
        reason_code="reset_receipt_missing")
    return rows[0] if rows else None


class NewSessionRecovery:
    @staticmethod
    def fail_missing_typed_receipt(engine, delivery_id: str, reason: str) -> DeliveryRecord | None:
        """Never advertise a completed typed reset without an exact receipt."""
        with engine.begin() as conn:
            row = _fail_without_receipt(
                conn, delivery_id, reason,
                "d.metadata_json->'new_session_intent'->>'origin' IN ('chat_command', 'scheduler')"
                " AND d.session_policy='continue'")
        return DeliveryRecord.from_mapping(row) if row else None

    @staticmethod
    def fail_missing_policy_receipt(engine, delivery_id: str, reason: str) -> DeliveryRecord | None:
        """Terminalize a delivered follow-up with no verified provider reset."""
        with engine.begin() as conn:
            row = _fail_without_receipt(
                conn, delivery_id, reason,
                "d.delivery_mode='turn'"
                " AND d.session_policy IN ('reset_retain_history', 'reset_without_history')")
        return DeliveryRecord.from_mapping(row) if row else None

    @classmethod
    def refuse_accepted_replay(cls, conn, head) -> bool:
        """A queued accepted reset has no proven cross-restart bridge dedupe."""
        if head.get("transport_accepted_at") is None or not cls.is_reset(head):
            return False
        reason = "accepted reset was requeued; outcome ambiguous without replay proof"
        settle(conn, head["id"], FAILED, expect=QUEUED, error=reason,
               metadata={"new_session_ambiguous": True}, reason_code="reset_ambiguous")
        interrupt_protocol_reservation(conn, head["turn_id"], status="error", error_text=reason,
                                       audit={"cause": "reset_ambiguous"})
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
        # Evidence is metadata-only, not a second terminal transition. Keep it
        # separate because the shared started-Stop settlement also merges metadata.
        conn.execute(text("""
            UPDATE inter_bot_deliveries SET metadata_json=jsonb_set(
                jsonb_set(metadata_json, '{new_session_ambiguous}', 'true'::jsonb),
                '{new_session_ambiguous_reason}', to_jsonb(CAST(:reason AS text)))
            WHERE id=:id
        """), params)
        fence = {"expect": status, "claim_token": claim_token}
        row = (settle_stopped(conn, delivery_id, row["turn_id"], **fence) if user_stopped else
               settle(conn, delivery_id, FAILED, error=reason, reason_code="reset_ambiguous", **fence))
        # A turn that is already running belongs to its terminal owner.
        if user_stopped:
            interrupt_protocol_reservation(
                conn, row["turn_id"], audit_key="user_stop", audit={"cause": "delivery_stopped"})
        else:
            interrupt_protocol_reservation(conn, row["turn_id"], status="error", error_text=reason[:4000],
                                           audit={"cause": "reset_ambiguous"})
        return DeliveryRecord.from_mapping(row)
