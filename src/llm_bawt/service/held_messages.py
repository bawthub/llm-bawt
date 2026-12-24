"""A bot or system message its target hasn't received yet, as the chat shows it (TASK-4004).

The user's own held send is rebuilt from the row's ``user_text``. Every other
delivery has no bubble in the target's chat until its turn starts, or one with
nothing to say it is still waiting when it is steered into a running command.
:func:`held_message` is what the chat needs to draw that bubble and its queued
label; the lifecycle event and the queue listing both carry it::

    {"message_id", "user_id", "session_id", "text", "author"}

``session_id`` is set only when the sender pinned one: any other row's session
is chosen when it is claimed.
"""

from __future__ import annotations

from typing import Any

from ..delivery.store import DeliveryRecord
from ..message_authorship import AuthorReference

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


def held_message(record: DeliveryRecord, *, default_user: str | None,
                 author: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The bubble for ``record``, or None when it has none waiting."""
    if not is_held_message(record):
        return None
    return {
        "message_id": record.user_message_id,
        "user_id": record.delivery_user_id or default_user,
        "session_id": record.pinned_session_id,
        "text": record.prompt_text,
        "author": author or record.author.to_dict(),
    }


def held_messages(engine, records: list[DeliveryRecord], *, default_user: str | None) -> dict[str, dict[str, Any]]:
    """:func:`held_message` by delivery id, with the authors' names and colors. Blocking."""
    held = [record for record in records if is_held_message(record)]
    if not held:
        return {}
    from ..entity_presentation import EntityPresentationResolver

    authors: list[AuthorReference] = [record.author for record in held]
    shown = EntityPresentationResolver(engine).resolve_many_safe(authors)
    return {
        record.id: held_message(record, default_user=default_user,
                                author=shown.get((record.author_entity_type, record.author_entity_id)))
        for record in held
    }
