"""When the user actually said or sent a message that then waited (TASK-4807).

A message is stored when its turn starts or takes it in, and that time places it
in the chat beside its answer. The time shown on it is when its delivery was
queued. History rows and the live events both read it here.
"""
from __future__ import annotations

from collections.abc import Iterable
from datetime import timezone
from typing import Any

from sqlalchemy import bindparam, text

from .inter_bot_claims import trigger_sent_at
from .logging import get_service_logger

log = get_service_logger(__name__)
BATCH_SIZE = 500

_SENT = text("""
    SELECT user_message_id AS id, created_at FROM inter_bot_deliveries
    WHERE user_message_id IN :ids AND author_entity_type = 'user'
      AND metadata_json->'prompt_schedule' IS NULL
""").bindparams(bindparam("ids", expanding=True))


def user_sent_at(record: Any) -> float | None:
    """When the user sent the message this delivery carries; None for any other author."""
    if getattr(record, "author_entity_type", None) != "user" or record.metadata.get("prompt_schedule"):
        return None
    return trigger_sent_at(record)


def sent_times(engine, message_ids: Iterable[str]) -> dict[str, float]:
    """Epoch seconds by message id, for the user's own messages. Never raises."""
    ids = list(dict.fromkeys(message_ids))
    if engine is None or not ids:
        return {}
    times: dict[str, float] = {}
    try:
        with engine.connect() as conn:
            for start in range(0, len(ids), BATCH_SIZE):
                for row in conn.execute(_SENT, {"ids": ids[start:start + BATCH_SIZE]}).mappings():
                    at = row["created_at"]
                    times[row["id"]] = (at if at.tzinfo else at.replace(tzinfo=timezone.utc)).timestamp()
    except Exception as exc:  # noqa: BLE001 - the stored time still shows
        log.warning("Could not read when messages were sent: %s", exc)
    return times
