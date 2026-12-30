"""A user's new send joins the one they still have waiting (TASK-4901).

Two messages sent while a bot is busy used to wait as two rows with a set of
buttons each. The new one is instead added to the waiting row as another
paragraph, with its attachments, so there is one message to edit, cancel or
send now and the bot reads it all at once.

:func:`join_waiting_send` runs under the target lock the claim also takes, so
the row is either still waiting and gets the text, or it has gone and the send
becomes its own message. Only the same person's plain typed sends for the same
conversation join. A command (``/new``, ``/compact``), a call, a private
conversation, Send anyway/Send now, inline media and a row being retried each
keep their own row.

``metadata.joined_message_ids`` lists the added messages' ids: a resend of one
finds the row it went into instead of being added twice.
"""
from __future__ import annotations

import json
from typing import Any

from agent_bridge.steer_contract import JOIN_ANY
from sqlalchemy import text

from ..delivery.images import MAX_IMAGES, payload_steer_attachment_ids
from ..delivery.record import DeliveryRecord
from ..sessions.private_prompts import PROMPT_KEY, session_is_private


def _last(payload: dict[str, Any]) -> dict[str, Any] | None:
    """The payload's final message when it is a plain-text user message."""
    messages = payload.get("messages") or []
    last = messages[-1] if messages else None
    if not isinstance(last, dict) or last.get("role") != "user":
        return None
    return last if isinstance(last.get("content"), str) else None


def _joinable(payload: dict[str, Any], message: str) -> bool:
    return (_last(payload) is not None and payload_steer_attachment_ids(payload) is not None
            and not message.lstrip().startswith("/")
            and not any(payload.get(key) for key in ("voice_input", "send_past_freeze", PROMPT_KEY)))


def already_joined(conn: Any, *, bot_id: str, user_id: str, message_id: str) -> DeliveryRecord | None:
    """The row this message was added to by an earlier attempt, whatever became of it."""
    row = conn.execute(text("""
        SELECT * FROM inter_bot_deliveries
        WHERE target_bot_id=:bot AND author_entity_type='user' AND author_entity_id=:user
          AND created_at > now() - interval '7 days'
          AND metadata_json->'joined_message_ids' @> to_jsonb(CAST(:id AS text))
        ORDER BY ordinal DESC LIMIT 1
    """), {"bot": bot_id, "user": user_id, "id": message_id}).mappings().first()
    return DeliveryRecord.from_mapping(row) if row else None


def join_waiting_send(
    conn: Any, *, bot_id: str, user_id: str, message_id: str, session_id: str | None,
    message: str, payload: dict[str, Any], join: str | None,
) -> DeliveryRecord | None:
    """Add this send to the user's waiting one; None when it needs its own row.

    ``join`` names the waiting message the sender's window shows it as part of,
    or is ``JOIN_ANY``. A window that drew it by itself names none, so a bubble
    already on screen never disappears into another.
    The caller holds the target lock and has not enqueued anything.
    """
    if conn.execute(text("SELECT 1 FROM inter_bot_deliveries WHERE user_message_id=:id"),
                    {"id": message_id}).first():
        return None  # a resend of a message that has its own row
    if (joined := already_joined(conn, bot_id=bot_id, user_id=user_id, message_id=message_id)) is not None:
        return joined
    if not join or not _joinable(payload, message) or session_is_private(conn, session_id):
        return None
    # The newest waiting send only: joining an older one would jump the queue.
    row = conn.execute(text("""
        SELECT * FROM inter_bot_deliveries
        WHERE target_bot_id=:bot AND lane='normal' AND status='QUEUED'
          AND author_entity_type='user' AND author_entity_id=:user
          AND metadata_json->'ordinary_chat' IS NOT NULL
        ORDER BY ordinal DESC LIMIT 1
        FOR UPDATE
    """), {"bot": bot_id, "user": user_id}).mappings().first()
    if row is None:
        return None
    waiting, metadata = dict(row["payload_json"] or {}), row["metadata_json"] or {}
    if (metadata["ordinary_chat"].get("session_id") != session_id
            or join not in (JOIN_ANY, row["user_message_id"])
            or not _joinable(waiting, row["message"] or "")
            or row["delivery_mode"] is not None or row["next_retry_at"] is not None
            or row["transport_accepted_at"] is not None
            or any(metadata.get(key) for key in (
                "new_session_intent", "send_now", "approval_continuation_id", "maintenance_user_queue"))
            # The waiting one may go into the running turn; this one must not.
            or (waiting.get("prefer_steer") and not payload.get("prefer_steer"))):
        return None
    attachments = list(dict.fromkeys(
        (payload_steer_attachment_ids(waiting) or []) + (payload_steer_attachment_ids(payload) or [])))
    if len(attachments) > MAX_IMAGES:
        return None  # more than one message may carry

    def added(before: str, after: str) -> str:
        return "\n\n".join(part for part in (before, after) if part.strip())

    last = {**_last(waiting), "content": added(_last(waiting)["content"], _last(payload)["content"])}
    if attachments:
        last["attachment_ids"] = attachments
        waiting.pop("attachment_ids", None)
    waiting["messages"] = [*waiting["messages"][:-1], last]
    return DeliveryRecord.from_mapping(conn.execute(text("""
        UPDATE inter_bot_deliveries
        SET message=:message, payload_json=CAST(:payload AS jsonb), updated_at=now(),
            metadata_json=metadata_json || jsonb_build_object('joined_message_ids',
                COALESCE(metadata_json->'joined_message_ids', '[]'::jsonb) || to_jsonb(CAST(:joined AS text)))
        WHERE id=:id
        RETURNING *
    """), {"id": row["id"], "message": added(row["message"] or "", message),
           "payload": json.dumps(waiting), "joined": message_id}).mappings().one())
