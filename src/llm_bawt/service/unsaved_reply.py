"""TASK-4223: delete a stopped reply that only its turn log holds.

A turn stopped before any answer text saves no reply row; the chat rebuilds its
thoughts and tool calls from the turn log. Deleting it leaves an empty marker
under the reply's id in ``forgotten_messages``, where other deletes go, and the
turn list flags such a turn ``reply_hidden``. Restoring forgotten messages drops
the marker, so an empty reply never reaches a model.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import text

from ..memory.message_store import FORGOTTEN_PARENT, MESSAGES_PARENT, UNSAVED_REPLY_MARK
from ..utils.bot_partition import sanitize_table_name


class ReplyNotSettled(RuntimeError):
    """The turn log has this message, but it is not saved yet: it would come back."""


def hide_unsaved_reply(engine: Any, bot_id: str, message_id: str, user_id: str | None) -> dict[str, Any] | None:
    """Hide the text-less reply ``message_id``; ``{turn_id, user_id}``, or None when no turn has it.

    Call it only after the message store had no such row. An already deleted
    message is None too.
    """
    params = {"id": message_id, "bot": bot_id, "partition": sanitize_table_name(bot_id), "user": user_id}
    with engine.begin() as conn:
        turn = conn.execute(text(
            "SELECT id, user_id, ended_at, response_text, trigger_message_id, assistant_message_id, "
            "history_session_id, created_at FROM turn_logs "
            "WHERE bot_id = :bot AND (assistant_message_id = :id OR trigger_message_id = :id) "
            "AND (CAST(:user AS TEXT) IS NULL OR user_id = :user) "
            "ORDER BY created_at DESC LIMIT 1 FOR UPDATE"), params).first()
        if turn is None or conn.execute(text(
                f"SELECT 1 FROM {FORGOTTEN_PARENT} WHERE bot_id = :partition AND id = :id"), params).first():
            return None
        if (turn.assistant_message_id != message_id or turn.ended_at is None
                or (turn.response_text or "").strip()):
            raise ReplyNotSettled(message_id)
        # The prompt's session is what makes the marker this user's to restore.
        conn.execute(text(
            f"INSERT INTO {FORGOTTEN_PARENT} (bot_id, id, role, content, timestamp, session_id, "
            "summary_metadata, author_entity_type, author_entity_id, created_at) "
            "VALUES (:partition, :id, 'assistant', '', :ts, COALESCE("
            f"(SELECT session_id FROM {MESSAGES_PARENT} WHERE bot_id = :partition AND id = :trigger), "
            f"(SELECT session_id FROM {FORGOTTEN_PARENT} WHERE bot_id = :partition AND id = :trigger), "
            ":session), jsonb_build_object(CAST(:mark AS text), true), 'bot', :bot, CURRENT_TIMESTAMP)"),
            {**params, "ts": turn.created_at.timestamp(), "trigger": turn.trigger_message_id,
             "session": turn.history_session_id, "mark": UNSAVED_REPLY_MARK})
    return {"turn_id": turn.id, "user_id": turn.user_id}
