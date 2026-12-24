"""What each bot worked on lately, and in which session (TASK-3261 stage 2a).

Coordinators read this through ``bots_list_available(recent_work=N)`` to pick
where a card's next turn should run. Per bot: ``main`` is its active chat
session (the one the user's own messages land in), and ``cards`` lists the
last N cards its turns worked on, newest first, each with the session its
latest turn ran in, when it last progressed, turns in the window, the
resident context of that latest turn (thousands of tokens) and the
compactions seen in that session (resident context dropping by more than
half between consecutive turns). Everything comes from ``turn_logs``,
``messages`` and ``sessions`` over the last ``WINDOW_HOURS``.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import text

from .utils.bot_partition import storage_id_sql

WINDOW_HOURS = 72
MAX_CARDS = 10

_SQL = f"""
WITH t AS (
  SELECT t.bot_id, t.created_at, NULLIF(t.task_ref, '') AS task_ref, m.session_id,
         CASE WHEN t.token_usage_json IS NOT NULL
                   AND t.token_usage_json::jsonb->>'resident_source' = 'claude_sdk_context'
              THEN (t.token_usage_json::jsonb->>'resident_tokens')::bigint END AS resident
  FROM turn_logs t LEFT JOIN messages m
    ON m.bot_id = {storage_id_sql('t.bot_id')} AND m.id = t.trigger_message_id
  WHERE t.bot_id = ANY(CAST(:slugs AS text[]))
    AND t.created_at > now() - make_interval(hours => :hours)
), s AS (
  SELECT *, lag(resident) OVER (PARTITION BY bot_id, session_id ORDER BY created_at) AS prev
  FROM t WHERE resident IS NOT NULL
), per_session AS (
  SELECT bot_id, session_id, count(*) FILTER (WHERE resident < prev / 2) AS compactions
  FROM s GROUP BY bot_id, session_id
), cards AS (
  SELECT DISTINCT ON (bot_id, task_ref) bot_id, task_ref, session_id, created_at, resident,
         count(*) OVER (PARTITION BY bot_id, task_ref) AS turns
  FROM t WHERE task_ref IS NOT NULL
  ORDER BY bot_id, task_ref, created_at DESC
), ranked AS (
  SELECT c.*, p.compactions,
         row_number() OVER (PARTITION BY c.bot_id ORDER BY c.created_at DESC) AS n
  FROM cards c LEFT JOIN per_session p
    ON p.bot_id = c.bot_id AND p.session_id IS NOT DISTINCT FROM c.session_id
)
SELECT bot_id, task_ref, session_id, created_at, resident, turns, compactions
FROM ranked WHERE n <= :limit ORDER BY bot_id, created_at DESC
"""

_MAIN_SQL = """
SELECT DISTINCT ON (bot_id) bot_id, id FROM sessions
WHERE bot_id = ANY(CAST(:slugs AS text[])) AND status = 'active'
  AND COALESCE(session_metadata->>'origin', '') <> 'automation'
ORDER BY bot_id, started_at DESC
"""


def recent_work(conn, slugs: list[str], limit: int) -> dict[str, dict[str, Any]]:
    """``{slug: {"main": session_id|None, "cards": [...]}}`` for ``slugs``.

    A card can be logged under its id or its short ref, so this reads three
    times ``limit`` rows; ``merge_cards`` folds the aliases and cuts to ``limit``.
    """
    limit = max(1, min(int(limit), MAX_CARDS)) * 3
    out: dict[str, dict[str, Any]] = {slug: {"main": None, "cards": []} for slug in slugs}
    for bot_id, session_id in conn.execute(text(_MAIN_SQL), {"slugs": slugs}).all():
        out[bot_id]["main"] = str(session_id)
    rows = conn.execute(text(_SQL), {"slugs": slugs, "hours": WINDOW_HOURS, "limit": limit}).all()
    for bot_id, task_ref, session_id, at, resident, turns, compactions in rows:
        card: dict[str, Any] = {"task": task_ref, "session": str(session_id) if session_id else None,
                                "last": at.isoformat(), "turns": int(turns)}
        if resident is not None:
            card["resident_k"] = round(resident / 1000)
        if compactions:
            card["compactions"] = int(compactions)
        out[bot_id]["cards"].append(card)
    return out


def merge_cards(work: dict[str, dict[str, Any]], aliases: dict[str, str], limit: int) -> None:
    """Fold each bot's cards logged under two refs into one row, newest first, cut to ``limit``.

    ``aliases`` maps any ref to the card's short ref. The newest row keeps its
    session, time and resident size; turns add up; compactions keep the max.
    """
    limit = max(1, min(int(limit), MAX_CARDS))
    for entry in work.values():
        merged: dict[str, dict[str, Any]] = {}
        for card in entry["cards"]:  # newest first
            ref = aliases.get(card["task"], card["task"])
            kept = merged.get(ref)
            if kept is None:
                merged[ref] = {**card, "task": ref}
                continue
            kept["turns"] += card["turns"]
            if card.get("compactions", 0) > kept.get("compactions", 0):
                kept["compactions"] = card["compactions"]
        entry["cards"] = list(merged.values())[:limit]
