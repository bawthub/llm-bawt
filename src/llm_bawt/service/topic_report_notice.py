"""Tell an agent what the app posted in its name (TASK-4073).

A topic report is written into the chat by the app, so an agent's own
transcript has never seen it. The first turn after one carries it. Nothing is
recorded: a report counts as unread while no turn of the bot finished in that
thread since the message was posted, so a turn that failed simply gets it again.
"""
from __future__ import annotations

import logging

from sqlalchemy import text

from ..prompts.text import prompt_text
from ..utils.bot_partition import sanitize_table_name

NOTICE_KEY = "agents.topic_report_notice"
MAX_REPORTS = 3
log = logging.getLogger(__name__)

_UNREAD = text("""
    SELECT m.content FROM topic_reports r
    JOIN topic_watches w ON w.id = r.watch_id
    JOIN messages m ON m.bot_id = :partition AND m.id = r.message_id AND m.session_id = :session
    WHERE w.bot_id = :bot AND w.user_id = :user AND NOT EXISTS (
        SELECT 1 FROM messages later
        WHERE later.bot_id = :partition AND later.session_id = :session AND later.role = 'assistant'
          AND later.timestamp > m.timestamp
          AND NOT EXISTS (SELECT 1 FROM topic_reports other WHERE other.message_id = later.id))
    ORDER BY r.slot DESC LIMIT :limit
""")


def add_topic_reports(messages, engine, *, bot_id: str, user_id: str, session_id: str | None,
                      user_prompt: str | None):
    """``messages``, with any report the bot hasn't answered after appended to the user's turn."""
    from ..working_memory.turn import append_to_last_user, is_maintenance_command

    if engine is None or not session_id or is_maintenance_command(user_prompt):
        return messages
    try:
        with engine.connect() as conn:
            posted = conn.execute(_UNREAD, {
                "partition": sanitize_table_name(bot_id), "session": session_id, "bot": bot_id,
                "user": user_id, "limit": MAX_REPORTS}).scalars().all()
    except Exception as error:  # noqa: BLE001 - the user's message matters more
        log.warning("Topic report notice unavailable: %s", type(error).__name__)
        return messages
    if not posted:
        return messages
    return append_to_last_user(messages, prompt_text(NOTICE_KEY, bot_id, {
        "reports": "\n\n---\n\n".join(reversed(posted))}))
