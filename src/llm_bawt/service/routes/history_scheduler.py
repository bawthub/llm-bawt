"""Read-only, display-only scheduling origin enrichment (TASK-169).

No message text, message metadata or delivery metadata can confer scheduling
provenance. Only the durable occurrence -> delivery -> user-message join does.
This deliberately does not alter generic history filtering or model context.
"""
from datetime import datetime, timezone

from sqlalchemy import bindparam, text

from ...default_user import default_user_id
from ...utils.bot_partition import sanitize_table_name
from ..logging import get_service_logger

log = get_service_logger(__name__)
BATCH_SIZE = 500

_ORIGINS = text("""
    SELECT m.id AS message_id, o.job_id AS schedule_id,
           o.run_id AS occurrence_id, o.scheduled_for, p.for_user
    FROM prompt_occurrences o
    JOIN prompt_schedules p ON p.job_id = o.job_id
    JOIN inter_bot_deliveries d ON d.id = o.delivery_id
    JOIN messages m ON m.id = d.user_message_id AND d.target_bot_id = :bot_id
    JOIN sessions s ON s.id = m.session_id AND s.bot_id = :bot_id
    WHERE m.bot_id = :storage_bot AND m.id IN :message_ids AND m.role = 'user'
      AND p.owner_user_id = :owner AND s.user_id = :owner
      AND ((d.author_entity_type = 'user' AND d.author_entity_id = :owner)
           OR (d.author_entity_type = 'bot' AND d.author_entity_id = p.creator_bot_id))
      AND (o.session_id = m.session_id OR o.session_id IS NULL)
""").bindparams(bindparam("message_ids", expanding=True))


def scheduler_origin(schedule_id, occurrence_id, scheduled_for: str, for_user) -> dict:
    """The one envelope history rows and live turn starts carry."""
    return {"schedule_id": schedule_id, "occurrence_id": occurrence_id, "scheduled_for": scheduled_for,
            # A reminder the reader asked for: its prompt is hidden, its reply counts as theirs.
            "for_user": bool(for_user)}


def live_scheduler_origin(record) -> dict | None:
    """The same origin for a starting turn, from its delivery the scheduler produced."""
    from ...delivery.ledger import proven_schedule

    if record is None or proven_schedule(record) is None:
        return None
    meta = record.metadata["prompt_schedule"]
    return scheduler_origin(meta["schedule_id"], meta["occurrence_id"], meta["scheduled_for"],
                            meta.get("for_user"))


def hydrate_scheduler_for_page(service, bot_id: str, page_messages: list[dict],
                               user_id: str | None = None) -> dict[str, dict]:
    """Bounded batched trusted origins for the requested owner's user rows.

    Tables may not exist yet during a rolling upgrade. Failure omits badges,
    never the timeline. No schema creation, store bootstrap or writes on reads.
    """
    owner = user_id if isinstance(user_id, str) else default_user_id(getattr(service, "config", None))
    if not isinstance(owner, str) or not owner.strip():
        return {}
    owner = owner.strip()
    message_ids = list(dict.fromkeys(
        str(m["id"]) for m in page_messages if m.get("id") and m.get("role") == "user"
    ))
    if not message_ids:
        return {}
    try:
        from ...media.assets import _build_engine

        engine = _build_engine(service.config)
        if engine is None:
            return {}
        origins = {}
        with engine.connect() as conn:
            for start in range(0, len(message_ids), BATCH_SIZE):
                rows = conn.execute(_ORIGINS, {
                    "bot_id": bot_id, "storage_bot": sanitize_table_name(bot_id), "owner": owner,
                    "message_ids": message_ids[start:start + BATCH_SIZE],
                }).mappings().all()
                for row in rows:
                    scheduled = row["scheduled_for"]
                    if isinstance(scheduled, str):
                        scheduled = datetime.fromisoformat(scheduled.replace("Z", "+00:00"))
                    if scheduled.tzinfo is None:
                        scheduled = scheduled.replace(tzinfo=timezone.utc)
                    origins[str(row["message_id"])] = scheduler_origin(
                        row["schedule_id"], row["occurrence_id"], scheduled.isoformat(), row["for_user"])
        return origins
    except Exception as exc:
        log.warning("Failed to enrich scheduling origins for history page: %s", exc)
        return {}
