"""Replay past turns' tool calls as structured messages (TASK-3480).

A past turn's tool evidence is stored as one ``[Tool Results]`` text row and
reaches the outbound list as a user-role note tagged with the db id of the
reply it belongs to. In a native tool loop that note is replaced by the
turn's recorded calls: an assistant message with ``tool_calls`` and one
``tool`` message per call, round by round, so the model sees exactly what it
called and got. Rows with no recorded calls (older history, other paths)
keep the text note.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence

from ..memory.dreams import without_told
from ..tools.result_images import past_result

logger = logging.getLogger(__name__)

#: Characters kept from one past tool result.
RESULT_CHAR_CAP = 4000
#: Replies a tool's newest picture stays in view for, its own included. Without
#: it a bot asked about what it saw takes back a true answer (TASK-5194).
PICTURE_REPLIES = 3

_CALLS_SQL = """
    SELECT t.assistant_message_id, r.id, r.call_id, r.tool_use_id, r.tool_name,
           r.arguments_json, r.result_text, r.result_media_blocks, r.response_id, r.iteration
    FROM turn_logs t
    JOIN tool_call_records r ON r.turn_id = t.id AND r.bot_id = t.bot_id
    WHERE t.bot_id = :bot_id AND t.assistant_message_id = ANY(:ids)
      AND r.parent_tool_use_id IS NULL
    ORDER BY r.id
"""


def _cap(text: str | None) -> str:
    text = text or ""
    if len(text) <= RESULT_CHAR_CAP:
        return text
    return f"{text[:RESULT_CHAR_CAP]}\n[... {len(text) - RESULT_CHAR_CAP} more characters not kept]"


def _arguments(raw: str | None) -> str:
    try:
        return json.dumps(json.loads(raw or "{}"), ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps({"raw": raw}, ensure_ascii=False)


def load_recorded_calls(engine, bot_id: str, assistant_ids: Sequence[str]) -> dict[str, list[dict]]:
    """Recorded top-level calls per assistant reply id, in execution order."""
    from sqlalchemy import text

    calls: dict[str, list[dict]] = {}
    with engine.connect() as connection:
        rows = connection.execute(
            text(_CALLS_SQL), {"bot_id": bot_id, "ids": list(assistant_ids)},
        ).mappings()
        for row in rows:
            calls.setdefault(str(row["assistant_message_id"]), []).append(dict(row))
    return calls


def structured_replay(calls: list[dict], message_cls, picture: tuple | None = None) -> list:
    """Assistant tool_calls + tool results, one assistant message per round.

    ``picture`` is ``(call row id, message)``: that call's picture follows its
    round, as it did when the tool ran.
    """
    picture_id, picture_message = picture or (None, None)
    rounds: list[list[dict]] = []
    last_key = object()
    for call in calls:
        key = call.get("response_id") or call.get("iteration")
        if not rounds or key != last_key:
            rounds.append([])
        rounds[-1].append(call)
        last_key = key
    out = []
    for batch in rounds:
        ids = [str(c.get("call_id") or c.get("tool_use_id") or f"hist_{c['id']}") for c in batch]
        out.append(message_cls(
            role="assistant", content="",
            tool_calls=[
                {"id": call_id, "name": c["tool_name"], "arguments": _arguments(c.get("arguments_json"))}
                for call_id, c in zip(ids, batch)
            ],
        ))
        out.extend(
            message_cls(role="tool", tool_call_id=call_id, content=past_result(
                _cap(without_told(c.get("result_text") or "")),
                None if c["id"] == picture_id else c.get("result_media_blocks")))
            for call_id, c in zip(ids, batch)
        )
        if any(c["id"] == picture_id for c in batch):
            out.append(picture_message)
    return out


def _latest_picture(messages: list, recorded: dict[str, list[dict]], show: Callable) -> tuple | None:
    """The newest picture a tool returned in the last few replies, to send again."""
    replies = 0
    for msg in reversed(messages):
        replies += msg.role == "assistant"
        if replies > PICTURE_REPLIES:
            return None
        for call in reversed(recorded.get(getattr(msg, "replay_assistant_id", None) or "") or []):
            if call.get("result_media_blocks"):
                message = show(call)
                return (call["id"], message) if message else None
    return None


def replay_tool_history(messages: list, loader: Callable[[list[str]], dict[str, list[dict]]],
                        show: Callable[[dict], object | None] = lambda call: None) -> list:
    """Swap tagged tool-evidence notes for structured calls where recorded.

    ``show`` makes the message that carries a recorded call's picture.
    """
    from ..models.message import Message

    ids = [m.replay_assistant_id for m in messages if getattr(m, "replay_assistant_id", None)]
    if not ids:
        return messages
    try:
        recorded = loader(ids)
    except Exception:  # history replay must never fail the turn
        logger.warning("Tool history replay lookup failed; keeping text notes", exc_info=True)
        return messages
    picture = _latest_picture(messages, recorded, show)
    out: list = []
    for msg in messages:
        calls = recorded.get(getattr(msg, "replay_assistant_id", None) or "")
        out.extend(structured_replay(calls, Message, picture) if calls else [msg])
    return out
