"""The wire shape of a delivery lifecycle event.

:func:`delivery_event` is a pure projection; :func:`lifecycle_event` adds the
reads a waiting message needs: its ``wait_reason`` (TASK-1676) and, for one a
bot or the system sent, the bubble to show meanwhile (TASK-4004).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from sqlalchemy import text as sa_text

from ..delivery.store import DELIVERED, DISPATCHING, FAILED, QUEUED, DeliveryRecord
from ..delivery.ledger import delivery_audience, proven_schedule
from ..delivery.steer_fence import steer_uncertain
from ..utils.bot_partition import sanitize_table_name

logger = logging.getLogger(__name__)

_MAINTENANCE_STATES = {QUEUED: "queued", DISPATCHING: "started", DELIVERED: "completed",
                       FAILED: "refused", "CANCELLED": "cancelled"}


async def lifecycle_event(engine, record: DeliveryRecord, *, default_user: str | None) -> dict[str, Any]:
    """:func:`delivery_event` plus a waiting row's ``wait_reason`` and ``held_message``,
    and a FAILED row's ``failed_after_start``.

    A failed read publishes the event without it: the UI keeps its turn
    wording, shows no waiting bubble, or calls the message not delivered.
    """
    from .delivery_wait_reason import record_wait_reason
    from .held_messages import held_messages

    try:
        reason = await asyncio.to_thread(record_wait_reason, engine, record)
    except Exception:  # noqa: BLE001 - the lifecycle event still goes out
        logger.warning("could not read a delivery wait reason", exc_info=True)
        reason = None
    event = delivery_event(record, default_user=default_user, wait_reason=reason)
    try:
        held = (await asyncio.to_thread(
            held_messages, engine, [record], default_user=default_user)).get(record.id)
    except Exception:  # noqa: BLE001 - the lifecycle event still goes out
        logger.warning("could not read a held message", exc_info=True)
        held = None
    # The words go only to the user whose conversation the message is in.
    if held and held["user_id"] == event["user_id"]:
        event["held_message"] = held
    if event.get("ordinary_chat") and record.status in (QUEUED, DISPATCHING):
        try:
            if joined := await asyncio.to_thread(_joined, engine, record):
                event["joined"] = joined
        except Exception:  # noqa: BLE001 - the lifecycle event still goes out
            logger.warning("could not read what joined a user's message", exc_info=True)
    if record.status == FAILED:
        try:
            event["failed_after_start"] = await asyncio.to_thread(_target_got_message, engine, record)
        except Exception:  # noqa: BLE001 - the lifecycle event still goes out
            logger.warning("could not read whether a failed delivery had started", exc_info=True)
    return event


def _joined(engine, record: DeliveryRecord) -> dict[str, Any] | None:
    """The user's whole message once others joined it, so every window shows its words in one bubble.

    While it waits, those added to its own row (TASK-4901). As its turn starts,
    also their other waiting messages that share the turn (TASK-5186).
    """
    from ..delivery.batch import riders
    from ..delivery.user_batch import is_user_chat
    from .attachments.shown import shown_attachments

    view, added = record.to_api(), []
    if record.status == DISPATCHING and record.metadata.get("batch_member_ids"):
        added = [DeliveryRecord.from_mapping(row) for row in riders(engine, record.id) if is_user_chat(row)]
    elif record.status != QUEUED:
        return None
    message_ids = [joined for one in (record, *added)
                   for joined in ((one.user_message_id,) if one is not record else ())
                   + tuple(one.metadata.get("joined_message_ids") or ())]
    if not message_ids:
        return None
    assets = dict.fromkeys(asset for one in (record, *added) for asset in one.user_attachment_ids)
    [attachments] = shown_attachments([{"asset_id": asset} for asset in assets])
    return {"message_ids": message_ids, "attachments": attachments,
            "text": record.metadata["batch_prompt"] if added else view["user_text"]}


def _target_got_message(engine, record: DeliveryRecord) -> bool:
    """Whether a FAILED delivery's target had the message before its turn failed.

    FAILED covers a message that never arrived and a turn that broke midway.
    The turn is bound to an agent run, or the message is in the conversation,
    only in the second case. Transport acceptance is stamped before either.
    """
    if engine is None:
        return False
    with engine.connect() as conn:
        return bool(conn.execute(sa_text("""
            SELECT EXISTS (SELECT 1 FROM turn_logs WHERE id=:turn AND agent_request_id IS NOT NULL)
                OR EXISTS (SELECT 1 FROM messages WHERE bot_id=:bot AND id=:message)
        """), {"turn": record.turn_id, "bot": sanitize_table_name(record.target_bot_id),
               "message": record.user_message_id}).scalar_one())


def delivery_event(record: DeliveryRecord, *, default_user: str | None,
                   wait_reason: dict[str, Any] | None = None) -> dict[str, Any]:
    """The ``inter_bot_delivery`` event for ``record``, routed to its owning user."""
    event = {
        "_type": "inter_bot_delivery",
        "delivery_id": record.id,
        "status": record.status,
        "sender_bot_id": record.sender_bot_id,
        "target_bot_id": record.target_bot_id,
        "bot_id": record.sender_bot_id,
        "user_id": default_user,
        "turn_id": record.turn_id,
        "target_turn_id": record.target_turn_id,
        "delivery_mode": record.delivery_mode,
        "reply_mode": record.reply_mode,
        "session_policy": record.session_policy,
        "reset_status": record.reset_status,
        "reset_reason": record.reset_reason,
        "old_session_id": record.old_session_id,
        "new_session_id": record.new_session_id,
        "reset_at": record.reset_at.isoformat() if record.reset_at else None,
        "overflow_recovery_count": record.overflow_recovery_count,
        "attempt_count": record.attempt_count,
        "next_retry_at": record.next_retry_at.isoformat() if record.next_retry_at else None,
        "last_error": record.last_error,
        "stopped_after_start": record.status == DELIVERED and record.metadata.get("stopped_after_start") is True,
        "project_id": record.project_id,
        "task_id": record.task_id,
        "message_kind": record.message_kind,
        "retry_of_delivery_id": (record.metadata.get("manual_retry_of")
                                 or record.metadata.get("restart_retry_of")),
        "steer_uncertain": steer_uncertain(record),
        # TASK-1300: publishing is async, so two events for one row can
        # arrive out of order; consumers drop a lower revision.
        "revision": record.revision,
        "ts": time.time(),
    }
    if wait_reason is not None:
        event["wait_reason"] = wait_reason
    if schedule := proven_schedule(record):
        event["prompt_schedule"] = record.metadata["prompt_schedule"]
        # TASK-1790: the relay graphic and bot-bar pulse read sender_bot_id; a
        # bot-created wake-up is that bot's message, not the scheduler's.
        event["sender_bot_id"] = schedule.origin
    # One audience rule for the live event and its durable receipt (TASK-1745):
    # ordinary sends belong to the selected user (a system restart child to
    # the user whose request it carries, TASK-1231B), not the default user.
    audience = delivery_audience(record, default_user=default_user)
    if audience.ordinary_chat_user:
        event.update(
            ordinary_chat=True, user_message_id=record.user_message_id,
            session_id=record.metadata["ordinary_chat"].get("session_id"),
            # Later sends never become part of a spoken message's own row (TASK-5186).
            **({"spoken": True} if record.metadata["ordinary_chat"].get("voice_input") else {}),
        )
    event.update(bot_id=audience.bot_id, user_id=audience.user_id)
    return event


def maintenance_steer_event(record: DeliveryRecord) -> dict[str, Any] | None:
    """The ``steer_lifecycle`` companion a maintenance user-queue row also publishes."""
    if not record.metadata.get("maintenance_user_queue"):
        return None
    state = _MAINTENANCE_STATES.get(record.status)
    if not state:
        return None
    return {"_type": "steer_lifecycle", "message_id": record.user_message_id,
            "bot_id": record.target_bot_id, "user_id": record.author_entity_id, "state": state}
