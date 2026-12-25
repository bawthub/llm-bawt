"""TASK-3893: a cut spoken reply stays readable, and the cut can be undone.

The message row keeps only what the user heard, so history, session seeds and
recall use that. The turn log keeps the whole reply; this module reads it back
for the chat and restores it into the row on request.
"""
from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import text

from ..memory.heard_cut import INTERRUPTION_MARK, PENDING_CUTS, HeardSegment, heard_segments

log = logging.getLogger(__name__)


def segments_for_page(service, bot_id: str, page_messages: list[dict]) -> dict[str, list[HeardSegment]]:
    """Heard and unheard pieces of each cut reply on a history page. Nonfatal."""
    cut = {str(m["id"]): m["content"] for m in page_messages
           if m.get("role") == "assistant" and m.get("id") and INTERRUPTION_MARK in (m.get("content") or "")}
    engine = getattr(getattr(service, "_turn_log_store", None), "engine", None)
    if not cut or engine is None:
        return {}
    try:
        with engine.connect() as conn:
            rows = conn.execute(text(
                "SELECT assistant_message_id, response_text FROM turn_logs "
                "WHERE bot_id = :bot AND assistant_message_id = ANY(:ids)"),
                {"bot": bot_id, "ids": list(cut)}).all()
        found = {str(mid): heard_segments(cut[str(mid)], logged) for mid, logged in rows}
        return {mid: segments for mid, segments in found.items() if segments}
    except Exception as e:
        log.warning("Interrupted reply lookup failed: %s", e)
        return {}


def keep_full_reply(engine, bot_id: str, message_id: str, user_id: str | None) -> dict[str, Any] | None:
    """Undo a cut: put the whole logged reply back in the message row.

    Returns ``{content, user_id}``, or None when there is no such cut reply
    (for this user) to restore. Undoing twice is harmless. The row's lock also
    covers dropping a held cut, so a reply still being saved can't re-apply it.
    """
    from ..memory.postgresql import MESSAGES_PARENT
    from ..utils.bot_partition import sanitize_table_name

    params = {"id": message_id, "bot": bot_id, "partition": sanitize_table_name(bot_id), "user": user_id}
    with engine.begin() as conn:
        row = conn.execute(text(
            f"SELECT m.content, t.response_text, t.user_id FROM {MESSAGES_PARENT} m "
            "JOIN turn_logs t ON t.assistant_message_id = m.id AND t.bot_id = :bot "
            "WHERE m.bot_id = :partition AND m.id = :id AND m.role = 'assistant' "
            "AND (CAST(:user AS TEXT) IS NULL OR t.user_id = :user) "
            "ORDER BY t.created_at DESC LIMIT 1 FOR UPDATE OF m"), params).first()
        if row is None:
            return None
        stored, logged, owner = row
        if stored != logged:
            if not heard_segments(stored, logged):
                return None
            conn.execute(text(
                f"UPDATE {MESSAGES_PARENT} SET content = :content WHERE bot_id = :partition AND id = :id"),
                {**params, "content": logged})
        PENDING_CUTS.take(message_id)
    return {"content": logged, "user_id": owner}
