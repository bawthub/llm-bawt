"""Page-local SQL for /history; never hydrate/transport a whole context window."""

from fastapi import HTTPException
from sqlalchemy import text

from ...memory.read_scope import owned_message_scope


def load_history_page(
    service, bot_id: str, limit: int, before: str | None, after: str | None,
    session_id: str | None, user_id: str | None,
) -> tuple[list[dict], bool, bool] | None:
    """Return (chronological rows, has_older, has_newer), or legacy fallback.

    Continuous history preserves the context manager's unsummarized visibility.
    Explicit threads, like the existing raw reader, include summarized bubbles.
    Filter BEFORE LIMIT; finding one message past it replaces a full-history count.
    """
    if limit <= 0:
        return None  # Preserve the legacy unlimited-read contract.
    from ...utils.db import get_shared_engine
    from ...memory.read_scope import not_private_sql
    from ...memory.postgresql import MESSAGES_PARENT, partition_name
    from .history_pages import _resolve_cursor, _hydrate_window_authors, log

    try:
        engine = get_shared_engine(service.config)
        if engine is None:
            return None
        table = partition_name(MESSAGES_PARENT, bot_id)
        from ...message_authorship import visible_message_sql

        scope = [visible_message_sql("m")]
        if session_id:
            scope.append("m.session_id = :session_id")
        else:
            scope.append("(m.summarized IS NULL OR m.summarized = FALSE)")
        if user_id:
            scope.append(owned_message_scope())
        else:
            scope.append(not_private_sql("m.session_id"))
        where = " AND ".join(scope)
        params = {"bot_id": bot_id, "user_id": user_id, "session_id": session_id}
        columns = (
            "m.id, m.role, m.content, m.timestamp, m.session_id, "
            "m.author_entity_type, m.author_entity_id"
        )
        with engine.connect() as conn:
            raw_cursor = after or before
            cursor = None
            if raw_cursor:
                try:
                    cursor = _resolve_cursor(raw_cursor, [])
                except HTTPException:
                    # IDs resolve only within the same owner/thread/visibility
                    # scope; hidden or foreign IDs remain Invalid cursor (400).
                    anchor = conn.execute(
                        text(f"SELECT m.id, m.timestamp FROM {table} m "
                             f"WHERE {where} AND m.id = :cursor_id"),
                        {**params, "cursor_id": raw_cursor.strip()},
                    ).mappings().all()
                    cursor = _resolve_cursor(raw_cursor, list(anchor))
            if cursor is not None:
                params["ts"] = cursor.timestamp
                op = ">" if after else "<"
                boundary = f"m.timestamp {op} :ts"
                if cursor.message_id is not None:
                    params["cursor_id"] = cursor.message_id
                    boundary = (f"({boundary} OR "
                                f"(m.timestamp = :ts AND m.id {op} :cursor_id))")
                where += f" AND {boundary}"
            # A blank timestamp cursor resolves to None: legacy history treats
            # that as a default backward tail, even when supplied via `after`.
            forward = bool(after and cursor is not None)
            page, more = read_side(conn, table, columns, where, params, limit, forward=forward)
    except HTTPException:
        raise
    except Exception as exc:
        log.warning("History page SQL unavailable for %s: %s", bot_id, exc)
        return None

    return _hydrate_window_authors(page, bot_id), more and not forward, more and forward


def read_side(
    conn, table: str, columns: str, where: str, params: dict, limit: int, *, forward: bool,
) -> tuple[list[dict], bool]:
    """The ``limit`` messages nearest the cursor in ``where``, oldest first, and
    whether there are more past them.

    What Narrator said about a reply (``tells_message_id``) is shown inside it,
    a row per sentence. Those rows come with their reply and don't count, so a
    page never cuts a reply's telling short (TASK-4865).
    """
    direction, op = ("ASC", ">") if forward else ("DESC", "<")
    order = f"ORDER BY m.timestamp {direction}, m.id {direction}"
    past = conn.execute(
        text(f"SELECT m.timestamp, m.id FROM {table} m WHERE {where} "
             f"AND m.tells_message_id IS NULL {order} LIMIT 1 OFFSET :lim"),
        {**params, "lim": limit},
    ).mappings().first()
    if past is not None:
        back = "<" if forward else ">"
        where += (f" AND (m.timestamp {back} :past_ts OR "
                  f"(m.timestamp = :past_ts AND m.id {back} :past_id))")
        params = {**params, "past_ts": past["timestamp"], "past_id": past["id"]}
    rows = [dict(row) for row in conn.execute(
        text(f"SELECT {columns}, m.tells_message_id FROM {table} m WHERE {where} {order}"), params,
    ).mappings()]
    if not forward:
        rows.reverse()
        if past is not None:
            rows = _from_its_reply(rows)
    for row in rows:
        del row["tells_message_id"]
    return rows, past is not None


def held_side(rows: list[dict], limit: int, *, forward: bool) -> tuple[list[dict], bool]:
    """``read_side`` for rows already in memory, oldest first and all on the
    cursor's side: a private conversation, or the whole history when the page
    query failed. No ``limit`` means all of them."""
    counted = [i for i, row in enumerate(rows) if not row.get("tells_message_id")]
    if limit <= 0 or len(counted) <= limit:
        return rows, False
    if forward:
        return rows[:counted[limit]], True
    return _from_its_reply(rows[counted[-limit - 1] + 1:]), True


def _from_its_reply(rows: list[dict]) -> list[dict]:
    """Lines before a page's first prompt tell the reply above it, which is on the next page."""
    first = next((i for i, row in enumerate(rows) if not row.get("tells_message_id")), 0)
    return rows[first:] if rows and rows[first]["role"] == "user" else rows
