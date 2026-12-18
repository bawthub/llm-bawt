"""Permanently wipe one turn and the messages it produced (TASK-3469).

Unlike ``DELETE /v1/history/{id}`` (which moves rows to the recoverable
``forgotten_messages`` archive), this hard-deletes. A turn's messages are its
trigger (user prompt) and its assistant reply; tool calls live in
``tool_call_records`` keyed by the turn. Any archived copies of those message
rows are removed too, then the turn log row itself, so nothing re-injects them.

Not touched: summaries, extracted profile traits or companion moments that were
derived from the messages earlier. Agent bots (Claude/Codex bridges) also keep
their own SDK transcript, which this does not rewrite.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import text

from ..utils.bot_partition import sanitize_table_name

# A turn still writing would re-create its reply after the wipe.
ACTIVE_STATUSES = frozenset({"streaming", "running", "pending"})


class TurnNotFound(LookupError):
    pass


class TurnStillRunning(RuntimeError):
    pass


def wipe_turn(engine: Any, turn_id: str) -> dict[str, Any]:
    """Delete the turn, its messages and its tool-call rows in one transaction."""
    with engine.begin() as conn:
        turn = conn.execute(text(
            "SELECT id, bot_id, status, trigger_message_id, assistant_message_id "
            "FROM turn_logs WHERE id = :id FOR UPDATE"), {"id": turn_id}).first()
        if turn is None:
            raise TurnNotFound(turn_id)
        if (turn.status or "").lower() in ACTIVE_STATUSES:
            raise TurnStillRunning(turn_id)
        ids = [i for i in (turn.trigger_message_id, turn.assistant_message_id) if i]
        # Another turn can share the trigger (a retry); leave a message another
        # surviving turn still points at.
        if ids:
            shared = {r[0] for r in conn.execute(text(
                "SELECT trigger_message_id FROM turn_logs WHERE id <> :id AND bot_id = :bot "
                "AND trigger_message_id = ANY(:ids) "
                "UNION SELECT assistant_message_id FROM turn_logs WHERE id <> :id AND bot_id = :bot "
                "AND assistant_message_id = ANY(:ids)"),
                {"id": turn_id, "bot": turn.bot_id, "ids": ids})}
            ids = [i for i in ids if i not in shared]
        # Message rows store the partition key (slug sanitized, e.g. "a-b" ->
        # "ab"), not the turn log's raw bot id.
        params = {"bot": sanitize_table_name(turn.bot_id), "ids": ids, "turn": turn_id}
        messages = conn.execute(text(
            "DELETE FROM messages WHERE bot_id = :bot AND id = ANY(:ids) RETURNING id"),
            params).fetchall() if ids else []
        archived = conn.execute(text(
            "DELETE FROM forgotten_messages WHERE bot_id = :bot AND id = ANY(:ids) RETURNING id"),
            params).fetchall() if ids else []
        tools = conn.execute(text(
            "DELETE FROM tool_call_records WHERE turn_id = :turn RETURNING id"), params).fetchall()
        conn.execute(text("DELETE FROM turn_logs WHERE id = :turn"), params)
    return {
        "turn_id": turn_id,
        "bot_id": turn.bot_id,
        "message_ids": sorted(str(r[0]) for r in messages),
        "archived_copies_deleted": len(archived),
        "tool_calls_deleted": len(tools),
    }
