"""Which waiting deliveries the target's chat shows as a queued message (TASK-4004)."""

from __future__ import annotations

from .record import DeliveryRecord

WAITING_STATUSES = frozenset({"QUEUED", "STEERING"})


def is_held_message(record: DeliveryRecord) -> bool:
    """Is ``record`` a waiting message, other than the user's own chat, that becomes a bubble?

    Not a control-lane row (it is delivered or refused at once), not context
    maintenance (never a message), not a private conversation's, whose
    words stay in memory (``prompt_text`` is None), and not a reminder the user
    asked for, whose prompt the chat never shows (TASK-4087).
    """
    meta = record.metadata or {}
    return (record.status in WAITING_STATUSES and record.lane == "normal"
            and record.prompt_text is not None
            and record.message_kind != "CONTEXT_MAINTENANCE"
            and not (meta.get("prompt_schedule") or {}).get("for_user")
            and not any(meta.get(key) for key in ("ordinary_chat", "maintenance_user_queue", "context_action")))
