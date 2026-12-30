"""What the bot is doing, from its own running turn (TASK-4747).

Narrator tells it on a call, at once when it is asked, while the bot works on.
"""
from __future__ import annotations

import json
import time
from typing import Any

from sqlalchemy import text

from ..narrator.steps import MAX_STEPS, Step

_STEPS = text("""
    SELECT call_id, tool_name, arguments_json, started_at, ended_at, is_error FROM (
        SELECT id, call_id, tool_name, arguments_json, started_at, ended_at, is_error FROM tool_call_records
        WHERE turn_id = :turn AND parent_tool_use_id IS NULL AND call_id IS NOT NULL
          AND (ended_at IS NULL OR is_error)
        ORDER BY (ended_at IS NULL) DESC, id DESC LIMIT :limit
    ) latest ORDER BY id
""")


def recorded_steps(engine: Any, turn_id: str) -> dict[str, Step]:
    """The turn's own steps that are running or failed, the latest ones. Times are by the wall clock."""
    with engine.connect() as conn:
        rows = conn.execute(_STEPS, {"turn": turn_id, "limit": MAX_STEPS}).all()
    return {row.call_id: Step(
        row.tool_name, _arguments(row.arguments_json), row.started_at or time.time(), ended=row.ended_at,
        error="failed" if row.is_error else None) for row in rows}


def _arguments(stored: str | None) -> dict[str, Any]:
    try:
        given = json.loads(stored or "{}")
    except ValueError:
        return {}
    return given if isinstance(given, dict) else {}


def running_turn(turns: Any, rows: list[Any], *, bot_id: str, user_id: str) -> Any | None:
    """The bot's running turn when it is this caller's and answers something in ``rows``,
    the chat the call is in. What it does in another chat is not told here."""
    turn = turns.active_turn_for_bot(bot_id)
    if turn is None or turn.user_id != user_id or not turn.trigger_message_id:
        return None
    ids = {(row.get("id") or row.get("db_id")) if isinstance(row, dict) else
           (getattr(row, "id", None) or getattr(row, "db_id", None)) for row in rows}
    return turn if turn.trigger_message_id in ids else None
