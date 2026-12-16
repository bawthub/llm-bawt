"""Run a card's delivered turn in the session that last worked that card (TASK-3261 stage 2b).

A bot has one main session, the one its user's own messages land in. A
delivery tied to a card can instead run in the card's session: the session the
bot's latest turn on that card ran in. The delivery's ``metadata["session"]``
chooses:

- ``auto`` (default): the card's session for automatic card events (an
  assignment handoff, review findings, chain notices, ops receipts and
  decisions, and wake-ups tagged with the card) when that session is usable;
  everything else, including free-text bot messages, runs in the current
  session as before.
- ``task``: the card's session when usable, else a fresh session for the card.
- ``fresh``: always a fresh session for the card.
- ``current``: the current session, as before.

A card's session is usable when its latest turn is under ``MAX_AGE_HOURS``
old, it is the bot's active main session or a card session made here, and its
last resident context is under the auto-new limit (``agent_auto_new_percent``
of the model's compact threshold, TASK-3279). A main session archived by
``/new`` is never reused.

The user's own messages never route here: only bot and system deliveries do.
A delivered turn bound to a session that is not the active one stays in the
background (TASK-2144), so the main session pointer never moves.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping

from sqlalchemy import text

log = logging.getLogger(__name__)

MAX_AGE_HOURS = 12
MODES = ("auto", "task", "current", "fresh")
TASK_ORIGIN = "task"
# Automatic notices about a card; their turn is work on that card.
CARD_EVENT_KINDS = frozenset({
    "TASK_CHAIN_EVENT", "TASK_CHAIN_BREAK", "OPS_RECEIPT", "OPS_CATALOG_DECISION",
})


@dataclass(frozen=True)
class Delivery:
    task_ref: str | None
    message_kind: str | None
    author_type: str
    metadata: Mapping[str, Any]


def requested_mode(metadata: Mapping[str, Any] | None) -> str:
    value = str((metadata or {}).get("session") or "auto").strip().lower()
    return value if value in MODES else "auto"


def is_card_event(delivery: Delivery) -> bool:
    meta = delivery.metadata or {}
    return bool(
        (delivery.message_kind or "").upper() in CARD_EVENT_KINDS
        or meta.get("card_event")
        or meta.get("review_callback")
        or meta.get("prompt_schedule")
    )


def _card_session(conn, *, bot_id: str, user_id: str, task_ref: str) -> Mapping[str, Any] | None:
    """The latest turn on the card in the window, with its session's state."""
    return conn.execute(text("""
        SELECT s.id AS session_id,
               CASE WHEN t.token_usage_json IS NOT NULL
                    THEN (t.token_usage_json::jsonb->>'resident_tokens')::bigint END AS resident,
               s.status, COALESCE(s.session_metadata->>'origin', '') AS origin
        FROM turn_logs t
        LEFT JOIN messages m ON m.id = t.trigger_message_id
        JOIN sessions s ON s.id = COALESCE(t.history_session_id, m.session_id)
        WHERE t.bot_id = :bot AND t.user_id = :user AND upper(t.task_ref) = upper(:task)
          AND t.status <> 'reserved'
          AND t.created_at > now() - make_interval(hours => :hours)
        ORDER BY t.created_at DESC LIMIT 1
    """), {"bot": bot_id, "user": user_id, "task": task_ref,
           "hours": MAX_AGE_HOURS}).mappings().first()


def usable(row: Mapping[str, Any] | None, *, threshold: int, percent: int) -> bool:
    if not row or not row.get("session_id"):
        return False
    if row.get("status") == "deleted":
        return False
    if not (row.get("status") == "active" or row.get("origin") == TASK_ORIGIN):
        return False
    from .session_lifecycle.auto_new import trigger_ratio_reached

    return not trigger_ratio_reached(row.get("resident"), threshold, percent)


def fresh_session(conn, *, bot_id: str, user_id: str, task_ref: str) -> str:
    from ..memory.postgresql_short_term import PostgreSQLShortTermManager

    return PostgreSQLShortTermManager.create_inactive_session_row(
        conn, bot_id=bot_id, user_id=user_id,
        session_metadata={"created_inactive": True, "origin": TASK_ORIGIN,
                          "task_ref": task_ref, "title": task_ref,
                          "title_source": "task"},
    )


def choose(conn, delivery: Delivery, *, bot_id: str, user_id: str,
           threshold: int, percent: int) -> str | None:
    """The session id this delivered turn runs in, or None for the current one."""
    # The user's own chat (ordinary_chat rows) is filtered out by the caller;
    # a user-authored card handoff is card work like any other.
    task_ref = (delivery.task_ref or "").strip()
    if not task_ref:
        return None
    mode = requested_mode(delivery.metadata)
    if mode == "current" or (mode == "auto" and not is_card_event(delivery)):
        return None
    if mode == "fresh":
        return fresh_session(conn, bot_id=bot_id, user_id=user_id, task_ref=task_ref)
    row = _card_session(conn, bot_id=bot_id, user_id=user_id, task_ref=task_ref)
    if usable(row, threshold=threshold, percent=percent):
        return str(row["session_id"])
    if mode == "task":
        return fresh_session(conn, bot_id=bot_id, user_id=user_id, task_ref=task_ref)
    return None


def route_delivery(engine, *, delivery_id: str, bot_id: str, user_id: str,
                   threshold: int, percent: int, pinned: str | None = None) -> str | None:
    """Load the delivery row and choose; None (keep the request's session) on any failure.

    A caller-pinned ``session_id`` always wins, except a wake-up's own
    automation thread, which is where it would run when nothing better fits.
    """
    if engine is None or not delivery_id:
        return None
    try:
        with engine.begin() as conn:
            row = conn.execute(text("""
                SELECT task_id, message_kind, author_entity_type, metadata_json
                FROM inter_bot_deliveries WHERE id = :id AND target_bot_id = :bot
            """), {"id": delivery_id, "bot": bot_id}).mappings().first()
            if row is None:
                return None
            meta = row["metadata_json"] or {}
            if isinstance(meta, str):
                import json
                meta = json.loads(meta)
            if meta.get("ordinary_chat") is not None:
                return None
            if pinned and not meta.get("prompt_schedule"):
                return None
            if meta.get("prompt_schedule", {}).get("execution"):
                return None  # a chat-execution check-in runs in the owner's active chat
            delivery = Delivery(task_ref=row["task_id"], message_kind=row["message_kind"],
                                author_type=row["author_entity_type"], metadata=meta)
            return choose(conn, delivery, bot_id=bot_id, user_id=user_id,
                          threshold=threshold, percent=percent)
    except Exception:
        log.warning("task session routing failed for delivery %s; current session", delivery_id,
                    exc_info=True)
        return None


_SIDE_WORK_SQL = """
WITH t AS (
  SELECT t.created_at, t.task_ref, t.status, t.response_text,
         COALESCE(t.history_session_id, m.session_id) AS session_id
  FROM turn_logs t LEFT JOIN messages m ON m.id = t.trigger_message_id
  WHERE t.bot_id = :bot AND t.created_at > now() - make_interval(hours => :hours)
), mine AS (
  -- Finished turns only: the turn now being built is already logged as open.
  SELECT max(created_at) AS last FROM t
  WHERE session_id = :sid AND status NOT IN ('pending', 'streaming', 'reserved')
)
SELECT DISTINCT ON (upper(t.task_ref)) upper(t.task_ref) AS task_ref, t.created_at,
       t.response_text
FROM t JOIN sessions s ON s.id = t.session_id, mine
WHERE t.session_id <> :sid AND t.task_ref IS NOT NULL
  AND s.session_metadata->>'origin' = :origin
  AND t.status = 'ok'
  AND t.created_at > COALESCE(mine.last, now() - make_interval(hours => :hours))
ORDER BY upper(t.task_ref), t.created_at DESC
"""


def side_work_lines(engine, *, bot_id: str, session_id: str, limit: int = 5) -> str:
    """One line per card worked in a card session since this session's last turn.

    Empty for a card session itself, or when nothing ran elsewhere. Never raises.
    """
    if engine is None or not bot_id or not session_id:
        return ""
    try:
        with engine.connect() as conn:
            origin = conn.execute(text(
                "SELECT session_metadata->>'origin' FROM sessions WHERE id = :sid"
            ), {"sid": session_id}).scalar()
            if origin == TASK_ORIGIN:
                return ""
            rows = conn.execute(text(_SIDE_WORK_SQL), {
                "bot": bot_id, "sid": session_id, "origin": TASK_ORIGIN,
                "hours": MAX_AGE_HOURS,
            }).mappings().all()
    except Exception:
        log.debug("side work recap failed for %s", bot_id, exc_info=True)
        return ""
    if not rows:
        return ""
    rows = sorted(rows, key=lambda r: r["created_at"], reverse=True)[:limit]
    lines = []
    for row in rows:
        gist = " ".join(str(row["response_text"] or "").split())
        if len(gist) > 160:
            gist = gist[:157].rstrip() + "..."
        lines.append(f"- {row['task_ref']}: {gist or '(no reply text)'}")
    return ("[Since your last turn here, you worked on these cards in their own sessions:\n"
            + "\n".join(lines) + "]\n")
