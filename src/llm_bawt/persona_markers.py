"""Persona switch markers (TASK-2733).

A persona only replaces the base-prompt section of the system prompt, so after
a switch the bot still reads a long history in its old voice and the new
persona gets buried (Dash ignored "only cluck like a chicken"). When a bot's
persona is switched on, changed or turned off, one ``role='system'`` row is
appended to each of the bot's open conversations at that moment. It stays at
the switch point in history, is sent to the model at that place (as a user
turn, since every client hoists system rows into the system prompt), and the
chat shows it as a divider.

The first line is a code-owned header the UI reads; the rest comes from the
``chat.persona_change_marker`` / ``chat.persona_off_marker`` registry prompts.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from sqlalchemy import text

from .message_authorship import PERSONA_CHANGE_AUTHOR_ID
from .utils.bot_partition import sanitize_table_name

logger = logging.getLogger(__name__)

PERSONA_MARKER_PREFIX = "[Persona change: "
CHANGE_PROMPT_KEY = "chat.persona_change_marker"
OFF_PROMPT_KEY = "chat.persona_off_marker"
OFF_LABEL = "off"

_PERSONA_SQL = text(
    "SELECT key, title, category, body FROM prompt_templates WHERE id = :id")
_OPEN_SESSIONS_SQL = text(
    "SELECT id FROM sessions WHERE bot_id = :bot AND status = 'active' ORDER BY started_at")
_INSERT_SQL = text("""
    INSERT INTO messages (bot_id, id, role, content, timestamp, session_id,
                          author_entity_type, author_entity_id)
    VALUES (:bot, :id, 'system', :content, :ts, :session, 'system', :author)
""")


def is_persona_marker(message: Any) -> bool:
    """A stored persona-switch row (works on Message objects and dicts)."""
    get = message.get if isinstance(message, dict) else (lambda k, d=None: getattr(message, k, d))
    return get("role") == "system" and str(get("content") or "").startswith(PERSONA_MARKER_PREFIX)


def _persona(conn, persona_id: int | None) -> dict | None:
    """The persona a bot will actually speak as, or None for its own prompt.

    Mirrors ``BaseLLMBawt._resolve_base_prompt``: a missing, non-persona or
    empty template falls back to the bot's own prompt, so it counts as off.
    """
    if not persona_id:
        return None
    row = conn.execute(_PERSONA_SQL, {"id": int(persona_id)}).mappings().first()
    if row is None or row["category"] != "persona" or not str(row["body"] or "").strip():
        return None
    return {"title": str(row["title"] or row["key"]), "body": str(row["body"]).strip()}


def _template(key: str, bot_id: str) -> str:
    from .prompts.registry import get_prompt_resolver

    resolved = get_prompt_resolver().resolve(key, scope_type="bot", scope_id=bot_id)
    return str(resolved.body or "") if resolved is not None else ""


def render_marker(persona: dict | None, bot_id: str, template_for=_template) -> str | None:
    """The marker text, or None when the operator emptied the prompt."""
    if persona is None:
        body = template_for(OFF_PROMPT_KEY, bot_id).strip()
        label = OFF_LABEL
    else:
        # Plain replacement: persona text may contain braces.
        body = (template_for(CHANGE_PROMPT_KEY, bot_id)
                .replace("{persona_prompt}", persona["body"])
                .replace("{persona}", persona["title"])).strip()
        label = persona["title"].replace("\n", " ").replace("]", ")")
    if not body:
        return None
    return f"{PERSONA_MARKER_PREFIX}{label}]\n{body}"


def append_persona_markers(conn, *, bot_id: str, before_id: int | None,
                           after_id: int | None, template_for=_template) -> int:
    """Append one marker to each open conversation of ``bot_id``.

    Runs inside the profile write's transaction under a savepoint: a marker
    that cannot be written is logged and never blocks the persona change.
    Returns the number of conversations marked.
    """
    try:
        savepoint = conn.begin_nested()
    except Exception:
        logger.exception("Persona marker for %s was not written; the persona change stands", bot_id)
        return 0
    try:
        before, after = _persona(conn, before_id), _persona(conn, after_id)
        content = render_marker(after, bot_id, template_for) if before != after else None
        if content is None:
            savepoint.commit()
            return 0
        sessions = list(conn.execute(_OPEN_SESSIONS_SQL, {"bot": bot_id}).scalars())
        now = time.time()
        for session_id in sessions:
            conn.execute(_INSERT_SQL, {
                "bot": sanitize_table_name(bot_id), "id": str(uuid.uuid4()), "content": content,
                "ts": now, "session": session_id, "author": PERSONA_CHANGE_AUTHOR_ID,
            })
        savepoint.commit()
        return len(sessions)
    except Exception:
        savepoint.rollback()
        logger.exception("Persona marker for %s was not written; the persona change stands", bot_id)
        return 0
