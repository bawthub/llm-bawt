"""What the bot is doing, from its own running turn (TASK-4747).

"What are you doing?" on a call is answered from the steps that turn really took,
without a message to the bot, which would have to stop and answer it. When no turn of
this chat is running, or the words want anything else, the bot gets them as usual.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from sqlalchemy import text

from agent_bridge.secret_scrub import scrub_text

from ..narrator.core import PROGRESS, QUIET, plain, spoken_line
from ..narrator.steps import MAX_STEPS, THINKING, Step, lines

PROMPT_KEY = "calls.doing"
MAX_SAID = 120  # longer is more than "what are you doing"
WROTE_CHARS = 400

#: Only words like these are worth a model's time; it still decides.
_MAY_ASK = re.compile(
    r"\bwhat('s|’s| is| are|'re|’re)?\s+(you|it|that|happening|going on|taking)\b"
    r"|\bhow('s|’s| is| are|'re|’re)?\s+(it|that|things|you|we|far|long|much\s+longer)\b"
    r"|\bwhere\s+(are|were)\s+(you|we)\b|\b(are\s+)?you\s+(still|done|finished|stuck|there)\b"
    r"|\bstill\s+(working|going|there|on it)\b|\b(any\s+)?(progress|update|status)\b", re.IGNORECASE)

_STEPS = text("""
    SELECT call_id, tool_name, arguments_json, started_at, ended_at, is_error FROM (
        SELECT id, call_id, tool_name, arguments_json, started_at, ended_at, is_error FROM tool_call_records
        WHERE turn_id = :turn AND parent_tool_use_id IS NULL AND call_id IS NOT NULL
        ORDER BY (ended_at IS NULL) DESC, id DESC LIMIT :limit
    ) latest ORDER BY id
""")


def may_ask(said: str) -> bool:
    said = said.strip()
    return 0 < len(said) <= MAX_SAID and bool(_MAY_ASK.search(said))


def recorded_steps(engine: Any, turn_id: str) -> dict[str, Step]:
    """The turn's latest own steps, and any still running. Times are by the wall clock."""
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


def _context(words: Any) -> str:
    """Whole before it is cut: half a secret isn't recognized as one."""
    return plain(scrub_text(str(words or ""))).strip()


def question(said: str, turn: Any, steps: dict[str, Step]) -> str:
    """The message the small model answers."""
    wrote = _context(turn.response_text)[-WROTE_CHARS:]
    told = "\n".join(lines(steps.values(), time.time()) or [THINKING])
    return (f"<asked>{_context(turn.user_prompt)[:WROTE_CHARS]}</asked>\n<steps>\n{told}\n</steps>\n"
            f"<wrote>{wrote}</wrote>\n<said>{_context(said)[:MAX_SAID]}</said>")


def parse(answer: str | None) -> str | None:
    """The line to say, or None when the words are the bot's to answer."""
    if not (answer or "").strip() or re.fullmatch(r"\W*bot\W*", answer or "", re.IGNORECASE):
        return None
    line = spoken_line(PROGRESS, scrub_text(answer or ""))
    return None if line == QUIET else line
