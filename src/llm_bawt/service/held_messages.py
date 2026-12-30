"""A bot or system message its target hasn't received yet, as the chat shows it (TASK-4004).

The user's own held send is rebuilt from the row's ``user_text``. Every other
delivery has no bubble in the target's chat until its turn starts, or one with
nothing to say it is still waiting when it is steered into a running command.
:func:`held_message` is what the chat needs to draw that bubble and its queued
label; the lifecycle event and the queue listing both carry it::

    {"message_id", "user_id", "session_id", "text", "author", "join_key"}

Waiting neighbours from one sender with the same ``join_key`` are drawn as one
message (TASK-4901); null keeps a message by itself.
``session_id`` is set only when the sender pinned one: any other row's session
is chosen when it is claimed.
"""

from __future__ import annotations

from typing import Any

from ..delivery.batch import runs_alone
from ..delivery.held import is_held_message
from ..delivery.store import DeliveryRecord
from ..message_authorship import AuthorReference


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
        "join_key": _join_key(record),
    }


def _join_key(record: DeliveryRecord) -> str | None:
    """Null when a message must keep its own bubble and buttons: it runs as its own
    turn, its sender waits for the answer, or it is being retried."""
    if (record.reply_mode == "waited" or record.next_retry_at is not None
            or runs_alone(record.metadata, session_policy=record.session_policy, task_id=record.task_id,
                          message_kind=record.message_kind)):
        return None
    return f"{record.task_id or ''}:{record.pinned_session_id or ''}"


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
