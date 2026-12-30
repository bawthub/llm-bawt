"""Permanently wipe one turn and the messages it produced (TASK-3469).

Unlike ``DELETE /v1/history/{id}`` (which moves rows to the recoverable
``forgotten_messages`` archive), this hard-deletes. A turn's messages are its
trigger (user prompt), its assistant reply, the tool results saved with that
reply and any input sent while it ran
(``interrupt_source_message_id`` = the trigger); tool calls live in
``tool_call_records`` keyed by the turn. Any archived copies of those message
rows are removed too, then the turn log row itself, so nothing re-injects them.

Other copies of the turn's text go with it: captured provider requests, stored
large tool results, worker summaries, asked questions, the reply's recording,
Studio's entries for the pictures it made, and the text of the queue rows that
carried its messages. A queue row itself stays as a receipt, and so do approval
and changed-file records.

Derived rows go too: summaries covering the turn (their other sources are
marked unsummarized to rebuild), traits and companion moments sourced from the
wiped messages, the companion digests over a deleted summary, and the dreams
that followed or drew on a wiped message. Agent bots (Claude/Codex bridges) also keep
their own SDK transcript, which this does not rewrite.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import text

from ..memory.dreams import wipe_for_messages
from ..utils.bot_partition import sanitize_table_name
from ..sessions.tool_call_store import delete_unreferenced_blobs
from .turn_terminal_protocol import terminal_tools_message_id

#: What a finished queue row shows instead of a wiped message.
WIPED_TEXT = "[Message deleted]"
#: Rows that hold a turn's text, keyed by ``turn_id``. Not every install has each.
_TURN_TEXT_TABLES = ("turn_egress_requests", "worker_lifecycle_records", "chat_pending_questions",
                     "response_audio", "media_generations")


class TurnNotFound(LookupError):
    pass


class TurnStillRunning(RuntimeError):
    pass


def wipe_turn(engine: Any, turn_id: str) -> dict[str, Any]:
    """Delete the turn, its messages and its tool-call rows in one transaction."""
    with engine.begin() as conn:
        turn = conn.execute(text(
            "SELECT id, bot_id, user_id, ended_at, trigger_message_id, assistant_message_id "
            "FROM turn_logs WHERE id = :id FOR UPDATE"), {"id": turn_id}).first()
        if turn is None:
            raise TurnNotFound(turn_id)
        # A turn that has not ended (Stop leaves it "cancelling" for a moment)
        # would save its reply again after the wipe.
        if turn.ended_at is None:
            raise TurnStillRunning(turn_id)
        ids = [i for i in (turn.trigger_message_id, turn.assistant_message_id) if i]
        # Message rows store the partition key (slug sanitized, e.g. "a-b" ->
        # "ab"), not the turn log's raw bot id.
        partition = sanitize_table_name(turn.bot_id)
        # Another turn can share the trigger (a retry); leave a message another
        # surviving turn still points at.
        ids = _unshared(conn, turn_id, turn.bot_id, ids)
        # The reply's tool results are a history row of their own.
        if turn.assistant_message_id in ids:
            ids.append(terminal_tools_message_id(turn.assistant_message_id))
        # Input sent while the turn ran is anchored to its trigger. A kept
        # trigger keeps its input, and input that started its own turn stays.
        if turn.trigger_message_id in ids:
            folded = [r[0] for r in conn.execute(text(
                "SELECT id FROM messages WHERE bot_id = :bot AND interrupt_source_message_id = :trigger "
                "UNION SELECT id FROM forgotten_messages "
                "WHERE bot_id = :bot AND interrupt_source_message_id = :trigger"),
                {"bot": partition, "trigger": turn.trigger_message_id})]
            ids += [i for i in _unshared(conn, turn_id, turn.bot_id, folded) if i not in ids]
        params = {"bot": partition, "ids": ids, "turn": turn_id}
        messages = conn.execute(text(
            "DELETE FROM messages WHERE bot_id = :bot AND id = ANY(:ids) RETURNING id"),
            params).fetchall() if ids else []
        archived = conn.execute(text(
            "DELETE FROM forgotten_messages WHERE bot_id = :bot AND id = ANY(:ids) RETURNING id"),
            params).fetchall() if ids else []
        if _has(conn, "tool_call_result_payloads"):
            conn.execute(text(
                "DELETE FROM tool_call_result_payloads WHERE tool_call_record_id IN "
                "(SELECT id FROM tool_call_records WHERE turn_id = :turn)"), params)
        tools = conn.execute(text(
            "DELETE FROM tool_call_records WHERE turn_id = :turn RETURNING id, result_blob_key"),
            params).fetchall()
        for table in _TURN_TEXT_TABLES:
            if _has(conn, table):
                conn.execute(text(f"DELETE FROM {table} WHERE turn_id = :turn"), params)
        _blank_deliveries(conn, [str(i) for i in ids])
        conn.execute(text("DELETE FROM turn_logs WHERE id = :turn"), params)
        derived = _wipe_derived(conn, turn.bot_id, params["bot"], [str(i) for i in ids])
    delete_unreferenced_blobs(engine, [r.result_blob_key for r in tools])
    return {
        "turn_id": turn_id,
        "bot_id": turn.bot_id,
        "user_id": turn.user_id,
        "message_ids": sorted(str(r[0]) for r in messages),
        "archived_copies_deleted": len(archived),
        "tool_calls_deleted": len(tools),
        **derived,
    }


def _unshared(conn: Any, turn_id: str, bot_id: str, ids: list[str]) -> list[str]:
    """The ids no other turn of this bot uses as its trigger or reply."""
    if not ids:
        return []
    shared = {r[0] for r in conn.execute(text(
        "SELECT trigger_message_id FROM turn_logs WHERE id <> :id AND bot_id = :bot "
        "AND trigger_message_id = ANY(:ids) "
        "UNION SELECT assistant_message_id FROM turn_logs WHERE id <> :id AND bot_id = :bot "
        "AND assistant_message_id = ANY(:ids)"),
        {"id": turn_id, "bot": bot_id, "ids": ids})}
    return [i for i in ids if i not in shared]


def _blank_deliveries(conn: Any, ids: list[str]) -> None:
    """Take a wiped message's text out of the finished queue rows that carried it.

    A batch's first row also holds the combined text of the messages sent with
    it. A pending restart retry is dropped: it would send the wiped message again.
    """
    if not ids or not _has(conn, "inter_bot_deliveries"):
        return
    conn.execute(text(
        "UPDATE inter_bot_deliveries SET message = :gone, "
        "payload_json = (payload_json - 'client_system_context') || jsonb_build_object('messages', "
        "  jsonb_build_array(jsonb_build_object('role', 'user', 'content', CAST(:gone AS text)))), "
        "metadata_json = metadata_json - 'restart_retry_pending' "
        "WHERE user_message_id = ANY(:ids) AND status IN ('DELIVERED', 'FAILED', 'CANCELLED')"),
        {"gone": WIPED_TEXT, "ids": ids})
    conn.execute(text(
        "UPDATE inter_bot_deliveries SET metadata_json = metadata_json - 'batch_prompt' "
        "WHERE metadata_json ? 'batch_prompt' AND status IN ('DELIVERED', 'FAILED', 'CANCELLED') "
        "AND (user_message_id = ANY(:ids) OR id IN "
        "(SELECT batch_head_id FROM inter_bot_deliveries WHERE user_message_id = ANY(:ids)))"),
        {"ids": ids})


def _wipe_derived(conn: Any, bot_id: str, partition: str, ids: list[str]) -> dict[str, Any]:
    """Remove what was derived from the wiped messages.

    Summaries covering them are deleted and their other source messages marked
    unsummarized, so the normal summarizer rebuilds them without the wiped turn.
    Traits and companion moments pointing at a wiped message (or at a deleted
    summary) are deleted, and the companion digests built over a deleted
    summary are dropped so they rebuild from what's left.
    """
    empty = {"summaries_deleted": 0, "messages_resummarize": 0, "traits_deleted": 0,
             "moments_deleted": 0, "digests_deleted": 0, "dreams_deleted": 0}
    if not ids:
        return empty
    bots = list({bot_id, partition})
    summaries = conn.execute(text(
        "DELETE FROM messages WHERE bot_id = :bot AND role = 'summary' "
        "AND jsonb_typeof(summary_metadata::jsonb->'message_ids') = 'array' "
        "AND summary_metadata::jsonb->'message_ids' ?| CAST(:ids AS text[]) "
        "RETURNING id, timestamp, summary_metadata::jsonb->'message_ids' AS mids"),
        {"bot": partition, "ids": ids}).fetchall()
    summary_ids = [str(r.id) for r in summaries]
    others = sorted({str(m) for r in summaries for m in (r.mids or [])} - set(ids))
    if others:
        conn.execute(text(
            "UPDATE messages SET summarized = FALSE WHERE bot_id = :bot AND id = ANY(:ids)"),
            {"bot": partition, "ids": others})
    traits = conn.execute(text(
        "DELETE FROM entity_profile_attributes WHERE source_message_id = ANY(:ids) RETURNING id"),
        {"ids": ids}).fetchall()
    moments = conn.execute(text(
        "DELETE FROM companion_moments WHERE bot_id = ANY(:bots) AND ("
        "(jsonb_typeof(source_message_ids) = 'array' AND source_message_ids ?| CAST(:ids AS text[])) "
        "OR source_summary_id = ANY(:sids)) RETURNING id"),
        {"bots": bots, "ids": ids, "sids": summary_ids or [""]}).fetchall() if _has(conn, "companion_moments") else []
    if _has(conn, "companion_memory_updates"):
        # Changes on hold are read again rather than applied without what they came from.
        conn.execute(text(
            "UPDATE companion_memory_updates SET held = NULL WHERE bot_id = ANY(:bots) AND held IS NOT NULL AND EXISTS ("
            "SELECT 1 FROM jsonb_array_elements((held->'revise') || (held->'drop') || (held->'add')) c"
            " WHERE c->'sources' ?| CAST(:ids AS text[]) OR c->>'id' = ANY(:moments))"),
            {"bots": bots, "ids": ids, "moments": [str(r.id) for r in moments]})
    dreams = wipe_for_messages(conn, bots, [*ids, *summary_ids]) if _has(conn, "bot_dreams") else 0
    digests = 0
    # companion_digests exists only if v0.1.222 or older ran again after 0023.
    tables = [t for t in ("companion_person_digests", "companion_digests") if summaries and _has(conn, t)]
    for table in tables:
        from datetime import UTC, datetime, timedelta
        for r in summaries:
            if r.timestamp is None:
                continue
            day = datetime.fromtimestamp(float(r.timestamp), tz=UTC).date()
            digests += conn.execute(text(
                f"DELETE FROM {table} WHERE bot_id = ANY(:bots) AND ("
                "(period = 'week' AND period_start = :week) OR (period = 'month' AND period_start = :month))"),
                {"bots": bots, "week": day - timedelta(days=day.weekday()),
                 "month": day.replace(day=1)}).rowcount or 0
    return {"summaries_deleted": len(summary_ids), "messages_resummarize": len(others),
            "traits_deleted": len(traits), "moments_deleted": len(moments), "digests_deleted": digests,
            "dreams_deleted": dreams}


def _has(conn: Any, table: str) -> bool:
    return bool(conn.execute(text("SELECT to_regclass(:t) IS NOT NULL"), {"t": table}).scalar())
