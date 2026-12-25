"""Tell an agent what the app posted in its name: topic reports (TASK-4073) and the first offer (TASK-4077).

The app writes these into the chat, so an agent's own transcript has never seen
them. The first turn after one carries it. Nothing is recorded: a message counts
as unanswered while no turn of the bot finished in that thread since it was
posted, so a turn that failed simply gets it again.
"""
from __future__ import annotations

import logging

from sqlalchemy import text

from ..prompts.text import prompt_text
from ..utils.bot_partition import sanitize_table_name
from .first_run import OFFERS, offer_in

NOTICE_KEY = "agents.topic_report_notice"
OFFER_KEY = "setup.first_offer"
MAX_REPORTS = 3
log = logging.getLogger(__name__)

_UNANSWERED = """
    m.bot_id = :partition AND m.session_id = :session AND NOT EXISTS (
        SELECT 1 FROM messages later
        WHERE later.bot_id = :partition AND later.session_id = :session AND later.role = 'assistant'
          AND later.timestamp > m.timestamp
          AND NOT EXISTS (SELECT 1 FROM topic_reports other WHERE other.message_id = later.id))
"""
_REPORTS = text(f"""
    SELECT m.content FROM topic_reports r
    JOIN topic_watches w ON w.id = r.watch_id
    JOIN messages m ON m.id = r.message_id
    WHERE w.bot_id = :bot AND w.user_id = :user AND {_UNANSWERED}
    ORDER BY r.slot DESC LIMIT :limit
""")
_OFFER = text(f"""
    SELECT m.content FROM messages m
    WHERE m.role = 'assistant' AND m.content LIKE ANY(:endings) AND {_UNANSWERED}
    ORDER BY m.timestamp DESC LIMIT 1
""")


def add_app_messages(messages, engine, *, bot_id: str, user_id: str, session_id: str | None,
                     user_prompt: str | None):
    """``messages``, with what the bot hasn't answered yet appended to the user's turn."""
    from ..working_memory.turn import append_to_last_user, is_maintenance_command

    if engine is None or not session_id or is_maintenance_command(user_prompt):
        return messages
    who = {"partition": sanitize_table_name(bot_id), "session": session_id}
    try:
        with engine.connect() as conn:
            reports = conn.execute(_REPORTS, {
                **who, "bot": bot_id, "user": user_id, "limit": MAX_REPORTS}).scalars().all()
            hello = conn.execute(_OFFER, {**who, "endings": [f"%{line}" for line in OFFERS.values()]}).scalar()
    except Exception as error:  # noqa: BLE001 - the user's message matters more
        log.warning("App message notice unavailable: %s", type(error).__name__)
        return messages
    if reports:
        messages = append_to_last_user(messages, prompt_text(NOTICE_KEY, bot_id, {
            "reports": "\n\n---\n\n".join(reversed(reports))}))
    if hello:
        messages = append_to_last_user(messages, prompt_text(OFFER_KEY, bot_id, {"offer": offer_in(hello)}))
    return messages
