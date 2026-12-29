"""The one proof that a delivered reset really happened (TASK-3996).

Every kind of reset loads the same evidence under its delivery's row lock and
runs the same checks. The first check that fails raises :class:`ResetUnproven`
naming it, so a failed reset says what was wrong. ``receipt`` and
``policy_receipt`` add only what their own kind of reset must also show.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import text

from agent_bridge.continuity import RESET_CONFIRMATION, format_reset_receipt

from ...memory.session_reset_lineage import SessionResetLineage
from ...message_authorship import BAWTHUB_AUTHOR_ID
from ..system_prompt_pin import RESET_SKILLS_KEY
from .intent import NewSessionResult, Outcome, Stage
from ...statuses import TURN_SUCCEEDED


class ReceiptPending(Exception):
    """The reset's turn has committed but its history row is not written yet."""


class ResetUnproven(Exception):
    """A delivered reset failed a check; the text names the check."""


def require(passed, check: str) -> None:
    if not passed:
        raise ResetUnproven(check)


def reset_confirmation(session_metadata) -> str:
    """App-authored receipt text citing only bridge-acknowledged continuity.

    Bridge ack prose is never authority. The successor's continuity manifest
    is app-captured and becomes ``restored`` only through the digest-bound
    bridge receipt, so it is the one record this text may describe. No seed,
    an empty selection, or an unacknowledged/failed restore keeps the plain
    confirmation (plus any recorded injected skills).
    """
    metadata = session_metadata if isinstance(session_metadata, dict) else {}
    continuity = metadata.get("continuity")
    restored = isinstance(continuity, dict) and continuity.get("status") == "restored"
    # TASK-851: an app-selected seed with no prior context restores nothing
    # whatever the bridge acknowledged, so its recorded reason is citable.
    empty_reason = continuity.get("empty_reason") if isinstance(continuity, dict) else None
    seed = ({"empty_reason": empty_reason} if empty_reason
            else continuity if restored else None)
    # TASK-1750: skills the reset turn's own render carried, recorded on this
    # session by the pin step; absent (unknown backend, failed resolve) says nothing.
    return format_reset_receipt(seed, metadata.get(RESET_SKILLS_KEY))


def receipt_content(receipt: dict) -> str:
    """Exact text a committed receipt wrote; legacy receipts predate the field."""
    content = receipt.get("content", RESET_CONFIRMATION)
    return content if isinstance(content, str) else ""


def is_saved_reply(stored, reply) -> bool:
    """Whether a history row holds ``reply``, whole or cut to what was heard aloud."""
    from ...memory.heard_cut import heard_segments

    return isinstance(stored, str) and (stored == reply or heard_segments(stored, reply) is not None)


class ResetProof:
    """One delivered reset's evidence, locked and checked as far as every kind shares.

    ``user_id=None`` takes the turn's own user: a bot's delivery names no other.
    """

    def __init__(self, conn, record, *, bot_id: str, author, ack, user_id: str | None = None):
        from ...memory.postgresql import _sanitize_table_name

        self.conn, self.record, self.bot_id = conn, record, bot_id
        self.storage_bot = _sanitize_table_name(bot_id)
        row = self._one("""
            SELECT d.*, t.status AS turn_status, t.ended_at AS turn_ended_at,
                   t.error_text AS turn_error, t.user_id AS turn_user_id,
                   t.response_text AS turn_response_text,
                   t.trigger_message_id AS turn_trigger_id,
                   t.assistant_message_id AS turn_assistant_id,
                   t.terminal_protocol_state AS turn_protocol_state,
                   t.terminal_history_projected_at AS turn_history_projected_at
            FROM inter_bot_deliveries d JOIN turn_logs t ON t.id=d.turn_id
            WHERE d.id=:id FOR UPDATE OF d
        """, id=record.id)
        require(row is not None, "the delivery has no turn")
        self.row = row
        self.user_id = user_id or row["turn_user_id"]
        self.delivery_metadata = row["metadata_json"] or {}
        self.payload = row["payload_json"] or {}
        require(row["status"] == "DELIVERED", "the delivery is not marked delivered")
        require(row["turn_ended_at"] is not None, "the turn has not ended")
        require(row["turn_status"] in TURN_SUCCEEDED and not row["turn_error"], "the turn failed")
        require(row["target_bot_id"] == bot_id, "the delivery went to another bot")
        require(row["turn_user_id"] == self.user_id, "the turn belongs to another user")
        require((row["turn_id"], row["user_message_id"]) == (record.turn_id, record.user_message_id)
                and row["turn_trigger_id"] == record.user_message_id,
                "the turn answered another message")
        require(self.delivery_metadata.get("new_session_provider_ack") == ack,
                "the bridge's acknowledgement changed")
        # A receipt cites saved history; the terminal projector may still owe it.
        if row["turn_protocol_state"] is not None and row["turn_history_projected_at"] is None:
            raise ReceiptPending("reset reply is committed but not yet in history")

        self.command = self._message(record.user_message_id, role="user")
        require(self.command is not None and isinstance(self.command["content"], str),
                "the command is not in history")
        require((self.command["author_entity_type"], self.command["author_entity_id"])
                == (author.entity_type, author.entity_id), "the command has another author")
        self.new_session_id = self.command["session_id"]
        require(row["turn_assistant_id"], "the turn has no reply")
        self.answer = self._message(row["turn_assistant_id"], role="assistant")
        require(self.answer is not None, "the reply is not in history")
        require(self.answer["session_id"] == self.new_session_id,
                "the command and its reply are in different sessions")
        self.metadata = self._owned_session(self.new_session_id, "the new session")

    def _one(self, sql: str, **params):
        return self.conn.execute(text(sql), params).mappings().one_or_none()

    def _message(self, message_id: str, *, role: str):
        return self._one("""
            SELECT session_id, content, timestamp, author_entity_type, author_entity_id
            FROM messages WHERE bot_id=:bot AND id=:id AND role=:role
        """, bot=self.storage_bot, id=message_id, role=role)

    def _owned_session(self, session_id: str, name: str) -> dict:
        session = self._one("SELECT bot_id, user_id, session_metadata FROM sessions WHERE id=:id",
                            id=session_id)
        require(session is not None, f"{name} does not exist")
        require((session["bot_id"], session["user_id"]) == (self.bot_id, self.user_id),
                f"{name} belongs to someone else")
        return SessionResetLineage.metadata(session["session_metadata"])

    def require_lineage(self, predecessors: list[str]) -> None:
        """This delivery made the new session, from exactly these old ones."""
        require(self.metadata.get("rotation_delivery_id") == self.record.id,
                "another reset made the new session")
        require(self.metadata.get("reset_predecessor_ids") == predecessors,
                "the new session names another previous session")
        for predecessor in predecessors:
            prior = self._owned_session(predecessor, "the previous session")
            require(prior.get("reset_successor_id") == self.new_session_id,
                    "the previous session does not lead to the new one")

    @property
    def replayed(self) -> bool:
        return self.delivery_metadata.get("new_session_receipt") is not None

    def bound_key(self, provider: str):
        """The provider session the new session is bound to, if any."""
        return (self.metadata.get("agent_session_keys") or {}).get(provider.replace("-", "_"))

    def require_bot_reply(self) -> None:
        require((self.answer["author_entity_type"], self.answer["author_entity_id"])
                == ("bot", self.bot_id), "the reply has another author")

    def complete(self, *, receipt_id: str, bubble_id: str | None, provider_key: str | None,
                 old_session_id: str | None, rotation: bool) -> NewSessionResult:
        """Commit the receipt once; a replay only checks the committed one.

        ``bubble_id`` is the receipt's own message beside a task's answer.
        Without it the turn's reply is itself the confirmation. ``rotation``:
        the delivery tracks its rotation, which the receipt completes.
        """
        row, previous = self.row, self.delivery_metadata.get("new_session_receipt")
        message_id = bubble_id or row["turn_assistant_id"]
        if previous is not None:
            require(isinstance(previous, dict)
                    and (previous.get("id"), previous.get("message_id"),
                         previous.get("new_session_id"), previous.get("provider_session_id"))
                    == (receipt_id, message_id, self.new_session_id, provider_key),
                    "the saved receipt is for another reset")
        if rotation:
            require(row["reset_status"] == ("ROTATED" if previous is None else "COMPLETED"),
                    "the delivery's rotation is in the wrong state")
        confirmation = (reset_confirmation(self.metadata) if previous is None
                        else receipt_content(previous))
        if bubble_id is None:
            # The turn must have committed exactly the app's confirmation,
            # never bridge or model prose. The text is the proof: the row is
            # BawtHub's, or the bot's if the turn committed before TASK-4791.
            require((self.answer["author_entity_type"], self.answer["author_entity_id"])
                    in (("system", BAWTHUB_AUTHOR_ID), ("bot", self.bot_id)),
                    "the reply has another author")
            require(is_saved_reply(self.answer["content"], confirmation)
                    and (previous is not None or row["turn_response_text"] == confirmation),
                    "the reply is not the app's confirmation")
        else:
            require(is_saved_reply(self.answer["content"], row["turn_response_text"]),
                    "the saved answer is not the turn's answer")
            if previous is not None:
                bubble = self._message(bubble_id, role="assistant")
                require(bubble is not None and bubble["session_id"] == self.new_session_id
                        and bubble["content"] == confirmation, "the saved confirmation changed")
        if previous is None:
            self._commit(receipt_id, message_id, provider_key, confirmation,
                         bubble=bubble_id is not None, rotation=rotation)
        return NewSessionResult(
            outcome=Outcome.COMPLETED, stage=Stage.RECEIPT,
            delivery_id=self.record.id, turn_id=self.record.turn_id,
            old_session_id=old_session_id, new_session_id=self.new_session_id,
            receipt_message_id=message_id,
        )

    def _commit(self, receipt_id, message_id, provider_key, confirmation, *, bubble, rotation) -> None:
        from .outbox import NewSessionOutbox

        if bubble:
            self.conn.execute(text("""
                INSERT INTO messages (bot_id, id, role, content, timestamp,
                                      session_id, author_entity_type, author_entity_id)
                VALUES (:bot, :id, 'assistant', :content, :timestamp, :session, 'system', :author)
            """), {"bot": self.storage_bot, "id": message_id, "content": confirmation,
                   "timestamp": float(self.command["timestamp"]) - 0.0001,
                   "session": self.new_session_id, "author": BAWTHUB_AUTHOR_ID})
        self.conn.execute(text(f"""
            UPDATE inter_bot_deliveries SET
                metadata_json=jsonb_set(metadata_json, '{{new_session_receipt}}',
                                        CAST(:receipt AS jsonb)),
                {"reset_status='COMPLETED'," if rotation else ""} updated_at=now()
            WHERE id=:id
        """), {"id": self.record.id, "receipt": json.dumps({
            "id": receipt_id, "message_id": message_id, "new_session_id": self.new_session_id,
            "provider_session_id": provider_key, "content": confirmation,
            "confirmed_at": datetime.now(timezone.utc).isoformat(),
        })})
        NewSessionOutbox.enqueue(
            self.conn, delivery_id=self.record.id, bot_id=self.bot_id, user_id=self.user_id,
            new_session_id=self.new_session_id, message_id=message_id,
        )
