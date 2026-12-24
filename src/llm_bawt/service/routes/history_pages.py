"""Message paging, hydration, and mutation routes for conversation history."""

import asyncio
from dataclasses import dataclass
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from ...sessions.session_events import publish_messages_removed, publish_reply_heard
from ..heard_reply import keep_full_reply, segments_for_page
from ..dependencies import get_media_asset_store, get_service, require_known_bot
from ..logging import get_service_logger
from ..http_errors import internal_error
from ..schemas import HistoryClearResponse, HistoryMessage, HistoryResponse
from .service_auth import read_body, require_mutation_service_token
from .history_scheduler import hydrate_scheduler_for_page
from .history_approval_notice import hydrate_approver_notices_for_page
from .history_resumption import hydrate_resumptions_for_page

read_router = APIRouter()
# TASK-2279: history mutations need the service credential.
mutation_router = APIRouter(dependencies=[Depends(require_mutation_service_token)])
log = get_service_logger(__name__)

def _fetch_attachments_via_shared_engine(
    config,
    bot_id: str,
    message_ids: list[str],
) -> dict[str, list[dict]]:
    """Direct-SQL read of the bot's messages-partition ``attachments`` column.

    The route normally calls into ``PostgreSQLMemoryBackend.get_attachments_for_message_ids``
    via the embedded short-term manager, but MCP-server-mode deployments
    have no backend handle. This helper bypasses MCP and reads through
    the process-wide shared engine instead — same data, one round-trip,
    no new RPC. Returns the same ``{message_id: [refs]}`` shape.
    """
    from sqlalchemy import text
    from ...media.assets import _build_engine
    from ...memory.postgresql import MESSAGES_PARENT, partition_name

    engine = _build_engine(config)
    if engine is None:
        return {mid: [] for mid in message_ids}

    table = partition_name(MESSAGES_PARENT, bot_id)
    sql = text(f"SELECT id, attachments FROM {table} WHERE id = ANY(:ids)")
    result: dict[str, list[dict]] = {mid: [] for mid in message_ids}
    with engine.connect() as conn:
        rows = conn.execute(sql, {"ids": list(message_ids)}).mappings().all()
        for row in rows:
            refs = row.get("attachments") or []
            if isinstance(refs, list):
                result[row["id"]] = list(refs)
    return result


def _hydrate_attachments_for_page(
    service,
    bot_id: str,
    page_messages: list[dict],
) -> dict[str, list[dict]]:
    """Resolve per-message attachments for the given page (TASK-226).

    Returns ``{message_id: [resolved_attachment_dicts]}``. Messages with no
    media map to ``[]`` so callers can index unconditionally. The route
    drops orphan ``asset_id`` refs silently (already logged inside the
    serializer) — partial DB deletes never take the whole page down.

    Two DB round-trips per page regardless of message count:

    1. ``SELECT id, attachments FROM {bot}_messages WHERE id = ANY(...)``
    2. ``SELECT * FROM media_assets WHERE id = ANY(...)`` (only if the
       page references any assets at all).
    """
    message_ids = [str(m.get("id")) for m in page_messages if m.get("id")]
    if not message_ids:
        return {}

    # In embedded mode the short-term manager wraps a
    # PostgreSQLMemoryBackend we can call directly. In MCP-server mode
    # the manager has no ``_backend`` handle, so we fall back to a thin
    # direct SQL read against ``{bot}_messages.attachments`` using the
    # process-wide shared engine — same DB, just bypassing the MCP RPC
    # layer for this one read-only lookup. Both paths return the same
    # ``{message_id: [refs]}`` shape so downstream enrichment is unchanged.
    try:
        client = service.get_memory_client(bot_id)
        if not client:
            return {mid: [] for mid in message_ids}
        manager = client.get_short_term_manager()
        backend = getattr(manager, "_backend", None)

        if backend is not None:
            raw_refs_by_msg = backend.get_attachments_for_message_ids(message_ids)
        else:
            raw_refs_by_msg = _fetch_attachments_via_shared_engine(
                service.config, bot_id, message_ids
            )
    except Exception as e:
        log.warning("Failed to load attachment refs for history page: %s", e)
        return {mid: [] for mid in message_ids}

    # Run the cross-row enrichment through the canonical serializer so
    # the shape stays in lockstep with /v1/uploads and the chat-streaming
    # persistence path (TASK-225). The serializer mutates the wrapper
    # dicts in place; we use throwaway shells then extract.
    from ...media.serializers import enrich_attachments_for_messages

    shells: list[dict] = [
        {"_mid": mid, "attachments": raw_refs_by_msg.get(mid, [])}
        for mid in message_ids
    ]
    try:
        asset_store = get_media_asset_store(service.config)
        enrich_attachments_for_messages(shells, asset_store)
    except Exception as e:
        log.warning("Attachment enrichment failed: %s", e)
        return {mid: [] for mid in message_ids}

    return {s["_mid"]: s.get("attachments") or [] for s in shells}


def _fetch_reasoning_via_shared_engine(
    config,
    bot_id: str,
    message_ids: list[str],
) -> dict[str, str | None]:
    """Direct-SQL read of the bot's messages-partition ``reasoning`` column (TASK-301).

    Mirror of ``_fetch_attachments_via_shared_engine`` for the reasoning column —
    used when the short-term manager has no embedded backend handle. Returns
    ``{message_id: reasoning_or_None}``.
    """
    from sqlalchemy import text
    from ...media.assets import _build_engine
    from ...memory.postgresql import MESSAGES_PARENT, partition_name

    engine = _build_engine(config)
    if engine is None:
        return {mid: None for mid in message_ids}

    table = partition_name(MESSAGES_PARENT, bot_id)
    sql = text(f"SELECT id, reasoning FROM {table} WHERE id = ANY(:ids)")
    result: dict[str, str | None] = {mid: None for mid in message_ids}
    with engine.connect() as conn:
        rows = conn.execute(sql, {"ids": list(message_ids)}).mappings().all()
        for row in rows:
            result[row["id"]] = row.get("reasoning")
    return result


def _hydrate_turn_meta_for_page(
    service,
    bot_id: str,
    page_messages: list[dict],
) -> dict[str, dict]:
    """Per-assistant-row turn metadata from ``turn_logs`` for one history page.

    Keyed by assistant message UUID: the canonical triggering user UUID (reply
    edge) plus the turn's model, token usage and completion time — the stats a
    reply renders. Exact ``assistant_message_id`` join, so every page (initial,
    older, thread-scoped) carries its own stats instead of relying on a
    recent-turns side fetch.
    """
    assistant_ids = [
        str(message.get("id"))
        for message in page_messages
        if message.get("role") == "assistant" and message.get("id")
    ]
    if not assistant_ids:
        return {}

    store = getattr(service, "_turn_log_store", None)
    engine = getattr(store, "engine", None)
    if engine is None:
        return {}

    try:
        from sqlalchemy import text
        from .turn_logs import _parse_token_usage

        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT assistant_message_id, trigger_message_id, model, "
                    "token_usage_json, quota_snapshot_json, ended_at FROM turn_logs "
                    "WHERE bot_id=:bot_id AND assistant_message_id = ANY(:assistant_ids)"
                ),
                {"bot_id": bot_id, "assistant_ids": assistant_ids},
            ).mappings().all()
        meta: dict[str, dict] = {}
        for row in rows:
            assistant_id = row.get("assistant_message_id")
            if not assistant_id:
                continue
            ended_at = row.get("ended_at")
            meta[str(assistant_id)] = {
                "reply_to_message_id": (
                    str(row["trigger_message_id"]) if row.get("trigger_message_id") else None
                ),
                "model": row.get("model") or None,
                "token_usage": _parse_token_usage(row.get("token_usage_json")),
                "quota_snapshot": _parse_token_usage(row.get("quota_snapshot_json")),
                "completed_at": ended_at.timestamp() if ended_at is not None else None,
            }
        return meta
    except Exception as exc:
        log.warning("Failed to load history turn metadata: %s", exc)
        return {}


def _legacy_steer_sources(
    service, bot_id: str, user_id: str | None, message_ids: list[str],
) -> dict[str, str]:
    """Recover older unanchored bot steers only when admission proves it."""
    engine = getattr(getattr(service, "_turn_log_store", None), "engine", None)
    if not user_id or not message_ids or engine is None:
        return {}
    from sqlalchemy import bindparam, text

    # user_message_id is unique and indexed. An idle/queued delivery has its
    # own turn; it must not be classified as input into another turn.
    query = text("""
        SELECT d.user_message_id, t.trigger_message_id
        FROM inter_bot_deliveries d JOIN turn_logs t ON t.id = d.target_turn_id
        WHERE d.user_message_id IN :ids
          AND d.target_bot_id = :bot AND t.bot_id = :bot AND t.user_id = :user
          AND d.delivery_mode = 'steer' AND d.transport_accepted_at IS NOT NULL
          AND t.trigger_message_id <> d.user_message_id
    """).bindparams(bindparam("ids", expanding=True))
    try:
        with engine.connect() as conn:
            return dict(conn.execute(query, {"ids": message_ids, "bot": bot_id, "user": user_id}).tuples().all())
    except Exception as exc:
        log.debug("Could not load legacy steer receipts for history page: %s", exc)
        return {}


def _hydrate_interrupt_anchors_for_page(
    service,
    bot_id: str,
    page_messages: list[dict],
) -> dict[str, tuple[str, int | None] | None]:
    """Resolve steer provenance even when an exact text anchor is unavailable."""
    message_ids = [
        str(message.get("id"))
        for message in page_messages
        if message.get("role") == "user" and message.get("id")
    ]
    if not message_ids:
        return {}

    try:
        client = service.get_memory_client(bot_id)
        if not client:
            return {mid: None for mid in message_ids}
        manager = client.get_short_term_manager()
        backend = getattr(manager, "_backend", None)
        if backend is not None:
            return backend.get_interrupt_anchors_for_message_ids(message_ids)

        from sqlalchemy import text
        from ...media.assets import _build_engine
        from ...memory.postgresql import MESSAGES_PARENT, partition_name

        engine = _build_engine(service.config)
        if engine is None:
            return {mid: None for mid in message_ids}
        table = partition_name(MESSAGES_PARENT, bot_id)
        result: dict[str, tuple[str, int | None] | None] = {mid: None for mid in message_ids}
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    f"SELECT id, interrupt_source_message_id, interrupt_content_offset "
                    f"FROM {table} WHERE id = ANY(:ids)"
                ),
                {"ids": message_ids},
            ).mappings().all()
        for row in rows:
            source_id = row.get("interrupt_source_message_id")
            offset = row.get("interrupt_content_offset")
            if source_id:
                result[str(row["id"])] = (str(source_id), offset if isinstance(offset, int) and offset >= 0 else None)
        return result
    except Exception as exc:
        log.warning("Failed to load interrupt anchors for history page: %s", exc)
        return {mid: None for mid in message_ids}


def _hydrate_reasoning_for_page(
    service,
    bot_id: str,
    page_messages: list[dict],
) -> dict[str, str | None]:
    """Resolve per-message reasoning for the given page (TASK-301).

    Returns ``{message_id: reasoning_or_None}``. One focused read of a column
    the canonical ``get_messages`` path drops so reasoning never re-enters LLM
    context; the chat UI uses it to restore the collapsed "Thought process" lane
    on reload. Embedded mode reads via the backend; server mode falls back to the
    shared engine — same shape either way.
    """
    message_ids = [str(m.get("id")) for m in page_messages if m.get("id")]
    if not message_ids:
        return {}

    try:
        client = service.get_memory_client(bot_id)
        if not client:
            return {mid: None for mid in message_ids}
        manager = client.get_short_term_manager()
        backend = getattr(manager, "_backend", None)
        if backend is not None:
            return backend.get_reasoning_for_message_ids(message_ids)
        return _fetch_reasoning_via_shared_engine(service.config, bot_id, message_ids)
    except Exception as e:
        log.warning("Failed to load reasoning for history page: %s", e)
        return {mid: None for mid in message_ids}

@dataclass(frozen=True)
class _HistoryCursor:
    timestamp: float
    message_id: str | None = None

    def includes(self, message: dict, *, after: bool = False) -> bool:
        """Compare the same (timestamp, id) order used by visible history.

        Timestamp-only cursors retain their legacy strict time boundary.
        A message-ID cursor also includes peers on its requested side of a tie.
        """
        timestamp = float(message.get("timestamp") or 0.0)
        if self.message_id is None or timestamp != self.timestamp:
            return timestamp > self.timestamp if after else timestamp < self.timestamp
        message_id = str(message.get("id") or "")
        return message_id > self.message_id if after else message_id < self.message_id


def _resolve_cursor(
    raw: str,
    visible_messages: list[dict],
) -> _HistoryCursor | None:
    """Resolve a `before`/`after` cursor without losing the ID tie-breaker.

    Accepts:
      1) a numeric unix timestamp (``"1717891234.567"``)
      2) an ISO-8601 timestamp (``"2026-06-06T14:00:00Z"``)
      3) a message ID — looked up in ``visible_messages`` for (timestamp, id)

    Returns ``None`` if the raw string is empty after stripping. Raises
    ``HTTPException(400)`` only for the message-ID branch when the ID
    isn't found; numeric/ISO failures fall through silently because the
    caller may have legitimately passed empty/garbage.
    """
    from datetime import datetime

    trimmed = raw.strip()
    if not trimmed:
        return None

    # 1) Numeric unix timestamp
    try:
        return _HistoryCursor(float(trimmed))
    except ValueError:
        pass

    # 2) ISO timestamp
    iso_candidate = trimmed.replace("Z", "+00:00")
    try:
        return _HistoryCursor(datetime.fromisoformat(iso_candidate).timestamp())
    except ValueError:
        pass

    # 3) Message ID cursor
    cursor_msg = next(
        (m for m in visible_messages if str(m.get("id") or "") == trimmed),
        None,
    )
    if cursor_msg is None:
        raise HTTPException(status_code=400, detail="Invalid cursor")
    return _HistoryCursor(float(cursor_msg.get("timestamp") or 0.0), trimmed)


def _load_sorted_visible_messages(
    service,
    effective_bot_id: str,
    session_id: str | None = None,
    user_id: str | None = None,
) -> list[dict]:
    """Pull all visible messages for a bot, sorted chronologically.

    Shared by the per-bot history routes (``/v1/history``,
    ``/v1/history/around``). Filters out ``system`` / ``summary`` rows
    so summaries — which have their own surface — don't bleed into chat
    history paging.

    ``session_id`` (TASK-251): scope to one thread's transcript for the UI
    thread viewer. ``None`` (the default) = continuous scroll-back across
    all threads, unchanged.
    """
    client = service.get_memory_client(effective_bot_id)
    if not client:
        raise HTTPException(status_code=503, detail="Memory service unavailable")

    # TASK-251: forward the thread filter ONLY when set, so client doubles /
    # adapters without the parameter keep working on the continuous path.
    if session_id:
        messages = client.get_messages(since_seconds=None, session_id=session_id)
    else:
        messages = client.get_messages(since_seconds=None)
    from ...message_authorship import is_visible_message

    visible = [m for m in messages if is_visible_message(m)]
    if user_id:
        # Match the timeline/around owner rule without changing the legacy
        # unscoped history contract. Do not infer ownership from message author.
        from sqlalchemy import text
        from ...media.assets import _build_engine

        engine = _build_engine(service.config)
        if engine is None:
            raise HTTPException(status_code=503, detail="Session ownership unavailable")
        with engine.connect() as conn:
            owned = set(conn.execute(
                text("SELECT id FROM sessions WHERE bot_id=:bot_id AND user_id=:user_id"),
                {"bot_id": effective_bot_id, "user_id": user_id},
            ).scalars().all())
        visible = [m for m in visible if m.get("session_id") in owned]
    visible.sort(key=lambda m: (float(m.get("timestamp") or 0.0), str(m.get("id") or "")))
    return visible



def _message_author_payload(message: dict) -> dict:
    """Return the hydrated author or an explicit unresolved fallback."""
    author = message.get("author")
    if isinstance(author, dict):
        return author
    return {"entity_type": None, "entity_id": None, "status": "unknown"}

class _WindowAnchorNotFound(LookupError):
    """The anchor id is absent from the (optionally session-scoped) timeline."""


def _hydrate_window_authors(rows: list[dict], bot_id: str) -> list[dict]:
    from ...mcp_server.storage import get_storage

    return get_storage().hydrate_message_authors(rows, bot_id=bot_id)


def _load_window_via_sql(
    service,
    bot_id: str,
    message_id: str,
    before: int,
    after: int,
    session_id: str | None = None,
    user_id: str | None = None,
) -> tuple[list[dict], bool, bool] | None:
    """Indexed direct-SQL window around one anchor message (TASK-980).

    Returns ``(page_messages, has_older, has_newer)`` in ``(timestamp, id)``
    order, or ``None`` when the backend is unavailable. Raises
    :class:`_WindowAnchorNotFound` if the anchor isn't in scope.

    Reads the bot's partition directly rather than
    :meth:`PostgreSQLShortTermManager.get_messages`, whose summarization
    filter hides folded rows: a deep link (Spotlight, timeline rail,
    external URL) must land on ANY stored non-system/summary message.

    Cost is O(before + after), not O(history): one pkey lookup for the
    anchor, then two ``LIMIT`` range scans on ``(timestamp)`` (or
    ``(session_id, timestamp)`` when scoped). Each side fetches one extra
    row so the boundary flags need no count query. Ordering matches the
    previous full-table loader exactly: ``timestamp`` then ``id`` in the
    database collation. Authors are hydrated for the returned page only.
    """
    from sqlalchemy import text
    from ...media.assets import _build_engine
    from ...memory.postgresql import MESSAGES_PARENT, partition_name

    engine = _build_engine(service.config)
    if engine is None:
        return None

    from ...memory.ownership import not_private_sql
    from .history_scope import owned_message_scope

    table = partition_name(MESSAGES_PARENT, bot_id)
    columns = (
        "m.id, m.role, m.content, m.timestamp, m.session_id, "
        "m.author_entity_type, m.author_entity_id"
    )
    from ...message_authorship import visible_message_sql

    scope = visible_message_sql("m")
    if session_id:
        scope += " AND m.session_id = :session_id"
    if user_id:
        scope += f" AND {owned_message_scope()}"
    else:
        scope += f" AND {not_private_sql('m.session_id')}"
    older_sql = text(
        f"SELECT {columns} FROM {table} m WHERE {scope} "
        "AND (m.timestamp < :ts OR (m.timestamp = :ts AND m.id < :id)) "
        "ORDER BY m.timestamp DESC, m.id DESC LIMIT :lim"
    )
    newer_sql = text(
        f"SELECT {columns} FROM {table} m WHERE {scope} "
        "AND (m.timestamp > :ts OR (m.timestamp = :ts AND m.id > :id)) "
        "ORDER BY m.timestamp ASC, m.id ASC LIMIT :lim"
    )
    base = {"bot_id": bot_id, "user_id": user_id, "session_id": session_id}

    try:
        with engine.connect() as conn:
            anchor = conn.execute(
                text(f"SELECT {columns} FROM {table} m WHERE m.id = :id AND {scope}"),
                {**base, "id": message_id},
            ).mappings().first()
            if anchor is None:
                raise _WindowAnchorNotFound(message_id)
            cursor = {**base, "ts": anchor["timestamp"], "id": anchor["id"]}
            older = conn.execute(older_sql, {**cursor, "lim": before + 1}).mappings().all()
            newer = conn.execute(newer_sql, {**cursor, "lim": after + 1}).mappings().all()
    except _WindowAnchorNotFound:
        raise
    except Exception as e:
        log.warning(f"_load_window_via_sql failed for {bot_id}: {e}")
        return None

    has_older = len(older) > before
    has_newer = len(newer) > after
    ordered = [*reversed(older[:before]), anchor, *newer[:after]]
    raw_rows = [
        {
            "id": str(row["id"] or ""),
            "role": str(row["role"] or ""),
            "content": str(row["content"] or ""),
            "timestamp": float(row["timestamp"] or 0.0),
            "session_id": row.get("session_id"),
            "author_entity_type": row.get("author_entity_type"),
            "author_entity_id": row.get("author_entity_id"),
        }
        for row in ordered
    ]
    return _hydrate_window_authors(raw_rows, bot_id), has_older, has_newer


def _hydrate_response_audio_for_page(page_messages: list[dict], owner_user_id: str | None) -> dict[str, dict]:
    """Saved reply audio per assistant message (TASK-1115). One query; nonfatal."""
    ids = [str(m["id"]) for m in page_messages if m.get("id") and m.get("role") == "assistant"]
    if not ids or not owner_user_id:
        return {}
    try:
        from ...media.response_audio import get_response_audio_store, public_view

        store = get_response_audio_store()
        if store is None:
            return {}
        return {mid: public_view(row) for mid, row in store.get_many_for_messages(ids, owner_user_id).items()}
    except Exception as e:
        log.warning("Response audio hydration failed: %s", e)
        return {}


def _build_history_response(
    service,
    effective_bot_id: str,
    visible_messages: list[dict],
    page_messages: list[dict],
    candidate_count: int | None,
    *,
    has_older: bool | None = None,
    has_newer: bool | None = None,
    anchor_id: str | None = None,
    origin_user_id: str | None = None,
) -> HistoryResponse:
    """Hydrate attachments and assemble a HistoryResponse for a slice.

    Centralises the attachment hydration + boundary-flag work so the three
    history endpoints (legacy ``/v1/history`` backward, the new ``/v1/history``
    forward, and ``/v1/history/around``) all produce identically-shaped
    responses without copy-pasted glue.
    """
    attachments_by_id = _hydrate_attachments_for_page(
        service, effective_bot_id, page_messages
    )
    reasoning_by_id = _hydrate_reasoning_for_page(
        service, effective_bot_id, page_messages
    )
    turn_meta_by_id = _hydrate_turn_meta_for_page(
        service, effective_bot_id, page_messages
    )
    interrupt_anchors_by_id = _hydrate_interrupt_anchors_for_page(
        service, effective_bot_id, page_messages
    )
    legacy_sources = _legacy_steer_sources(service, effective_bot_id, origin_user_id, [
        str(msg["id"]) for msg in page_messages
        if msg.get("role") == "user" and msg.get("id") and not interrupt_anchors_by_id.get(str(msg["id"]))
    ])
    scheduler_by_id = hydrate_scheduler_for_page(
        service, effective_bot_id, page_messages, origin_user_id
    )
    notices_by_id = hydrate_approver_notices_for_page(
        service, effective_bot_id, page_messages, origin_user_id
    )
    resumptions_by_id = hydrate_resumptions_for_page(
        service, effective_bot_id, page_messages, origin_user_id
    )
    response_audio_by_id = _hydrate_response_audio_for_page(page_messages, origin_user_id)
    from ..side_chat import read_side_ids

    side_ids = read_side_ids(
        getattr(getattr(service, "_turn_log_store", None), "engine", None),
        {msg.get("session_id") for msg in page_messages},
    )
    heard_by_id = segments_for_page(service, effective_bot_id, page_messages)
    history_messages = []
    for msg in page_messages:
        message_id = str(msg.get("id") or "")
        interrupt_anchor = interrupt_anchors_by_id.get(message_id)
        turn_meta = turn_meta_by_id.get(message_id) or {}
        history_messages.append(HistoryMessage(
            id=msg.get("id"),
            role=msg.get("role", ""),
            content=msg.get("content", ""),
            session_id=msg.get("session_id") or None,
            lane="side" if msg.get("session_id") in side_ids else "main",
            timestamp=msg.get("timestamp", 0.0),
            attachments=attachments_by_id.get(message_id, []),
            reasoning=reasoning_by_id.get(message_id),
            reply_to_message_id=turn_meta.get("reply_to_message_id"),
            model=turn_meta.get("model"),
            token_usage=turn_meta.get("token_usage"),
            quota_snapshot=turn_meta.get("quota_snapshot"),
            completed_at=turn_meta.get("completed_at"),
            interrupt_source_message_id=(interrupt_anchor[0] if interrupt_anchor else legacy_sources.get(message_id)),
            interrupt_content_offset=(interrupt_anchor[1] if interrupt_anchor else None),
            heard_segments=heard_by_id.get(message_id),
            author=_message_author_payload(msg),
            scheduler=scheduler_by_id.get(message_id) if msg.get("role") == "user" else None,
            approval_notice=notices_by_id.get(message_id) if msg.get("role") == "user" else None,
            session_resumption=resumptions_by_id.get(message_id) if msg.get("role") == "user" else None,
            response_audio=response_audio_by_id.get(message_id) if msg.get("role") == "assistant" else None,
        ))

    oldest_timestamp = history_messages[0].timestamp if history_messages else None
    newest_timestamp = history_messages[-1].timestamp if history_messages else None

    # If callers passed has_older / has_newer explicitly, trust them. Otherwise
    # infer from the candidate vs page sizes (legacy single-direction path).
    resolved_has_older = (
        has_older
        if has_older is not None
        else bool(candidate_count is not None and candidate_count > len(page_messages))
    )
    resolved_has_newer = has_newer if has_newer is not None else False

    return HistoryResponse(
        bot_id=effective_bot_id,
        messages=history_messages,
        total_count=len(history_messages),
        has_more=resolved_has_older,
        has_older=resolved_has_older,
        has_newer=resolved_has_newer,
        oldest_timestamp=oldest_timestamp,
        newest_timestamp=newest_timestamp,
        anchor_id=anchor_id,
    )


@read_router.get("/v1/history", response_model=HistoryResponse, tags=["History"])
def get_history(
    bot_id: str = Query(None, description="Bot ID (uses default if not specified)"),
    limit: int = Query(50, description="Maximum number of messages to return"),
    user_id: str | None = Query(None, description="Optional owner scope for history and scheduling"),
    before: str | None = Query(
        None,
        description="Cursor for older history pages (ISO timestamp, unix timestamp, or message ID)",
    ),
    after: str | None = Query(
        None,
        description=(
            "Cursor for forward pagination — returns the OLDEST `limit` messages strictly newer "
            "than this cursor. Used after a deep-link landing (`/v1/history/around`) when the "
            "user scrolls down past the loaded window. Mutually exclusive with `before`."
        ),
    ),
    session_id: str | None = Query(
        None,
        description=(
            "TASK-251: scope the page to one thread's transcript (UI thread "
            "viewer). Absent = continuous scroll-back across all threads — "
            "the primary mode, unchanged."
        ),
    ),
):
    """Get conversation history for a bot.

    Two-direction pagination:

    - ``?before=<cursor>`` (default direction) — load older messages. Takes
      the NEWEST ``limit`` messages strictly older than the cursor.
    - ``?after=<cursor>`` — load newer messages. Takes the OLDEST ``limit``
      messages strictly newer than the cursor. Used to extend a deep-link
      window forward as the user scrolls down past it.

    Cursors accept unix timestamps, ISO-8601 strings, or message IDs. Use the
    first/last returned message ID to retain peers sharing its timestamp;
    timestamp-only cursors keep their strict time boundary.
    Passing both ``before`` and ``after`` is rejected (400).

    ``session_id`` (TASK-251) scopes the page to one thread; cursors work
    identically within the scoped transcript.
    """
    if before and after:
        raise HTTPException(
            status_code=400,
            detail="`before` and `after` are mutually exclusive",
        )

    service = get_service()
    require_known_bot(bot_id, getattr(service, "config", None))
    effective_bot_id = bot_id or service._default_bot

    try:
        from .history_page_query import load_history_page

        page = load_history_page(
            service, effective_bot_id, limit, before, after, session_id, user_id,
        )
        if page is not None:
            page_messages, has_older, has_newer = page
            return _build_history_response(
                service, effective_bot_id, [], page_messages, candidate_count=None,
                has_older=has_older, has_newer=has_newer, origin_user_id=user_id,
            )
        visible_messages = _load_sorted_visible_messages(
            service, effective_bot_id, session_id=session_id, user_id=user_id
        )

        before_cursor = _resolve_cursor(before, visible_messages) if before else None
        after_cursor = _resolve_cursor(after, visible_messages) if after else None

        if after_cursor is not None:
            # Forward page: oldest `limit` messages strictly newer than the cursor.
            candidate_messages = [
                m for m in visible_messages
                if after_cursor.includes(m, after=True)
            ]
            page_messages = candidate_messages[:limit] if limit > 0 else candidate_messages
            # In the forward direction `has_more` semantically means
            # "more *newer* messages exist beyond the returned page".
            has_older = False  # forward queries don't tell us about the older side
            has_newer = bool(candidate_messages and len(candidate_messages) > len(page_messages))
        else:
            # Backward page (default): newest `limit` strictly older than the cursor.
            if before_cursor is not None:
                candidate_messages = [
                    m for m in visible_messages
                    if before_cursor.includes(m)
                ]
            else:
                candidate_messages = visible_messages
            page_messages = (
                candidate_messages[-limit:]
                if limit > 0 and len(candidate_messages) > limit
                else candidate_messages
            )
            has_older = len(candidate_messages) > len(page_messages)
            has_newer = False  # legacy direction never reports the newer side

        return _build_history_response(
            service,
            effective_bot_id,
            visible_messages,
            page_messages,
            candidate_count=None,
            has_older=has_older,
            has_newer=has_newer,
            origin_user_id=user_id,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, "Failed to get history") from e


@read_router.get("/v1/history/around", response_model=HistoryResponse, tags=["History"])
def get_history_around(
    bot_id: str = Query(..., description="Bot ID"),
    message_id: str = Query(..., description="Anchor message ID — window is centered on this row"),
    before: int = Query(30, ge=0, le=200, description="Number of older messages to include"),
    after: int = Query(10, ge=0, le=200, description="Number of newer messages to include"),
    user_id: str | None = Query(None, description="Owner scope for scheduling origin enrichment only"),
    session_id: str | None = Query(
        None,
        description=(
            "TASK-980: scope the window to one thread's transcript (thread "
            "viewer / timeline jumps). Absent = continuous timeline."
        ),
    ),
):
    """Return a window of messages around an anchor.

    Powers deep-link entry into chat surfaces (``/chat/<bot>?message=<id>``).
    Returns the anchor row plus ``before`` older + ``after`` newer rows,
    with ``has_older`` / ``has_newer`` flags so the frontend knows whether
    further pagination in either direction is possible.

    Continue with the first returned message ID as ``/v1/history?before=...``
    or the last returned ID as ``/v1/history?after=...`` so timestamp peers
    are not skipped. The timestamp fields remain valid legacy time cutoffs.
    """
    service = get_service()

    try:
        try:
            window = _load_window_via_sql(
                service, bot_id, message_id, before, after, session_id=session_id,
                user_id=user_id,
            )
        except _WindowAnchorNotFound:
            raise HTTPException(status_code=404, detail=f"Message {message_id!r} not found")
        if window is None:
            raise HTTPException(status_code=503, detail="Memory service unavailable")
        page_messages, has_older, has_newer = window

        return _build_history_response(
            service,
            bot_id,
            page_messages,
            page_messages,
            candidate_count=None,
            has_older=has_older,
            has_newer=has_newer,
            anchor_id=message_id,
            origin_user_id=user_id,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, f"Failed to load history window around {message_id}") from e

@mutation_router.delete("/v1/history", response_model=HistoryClearResponse, tags=["History"])
def clear_history(
    bot_id: str = Query(None, description="Bot ID (uses default if not specified)"),
    user_id: Annotated[str | None, Query(description="Clear only this user's threads")] = None,
):
    """Clear conversation history for a bot, or one user's threads of it."""
    service = get_service()

    effective_bot_id = bot_id or service._default_bot
    if user_id is not None:
        return _clear_user_history(service, effective_bot_id, user_id)

    try:
        # Try the fast path through the service-owned memory client (no model
        # loading and no request-local backend/schema bootstrap).
        client = service.get_memory_client(effective_bot_id)
        cleared = _clear_history_direct(client, effective_bot_id)

        if not cleared:
            # A request-local HistoryManager clears only its user, so it cannot
            # be a successful fallback for this explicit operator clear-all.
            raise HTTPException(status_code=500, detail="Could not clear all bot history")

        # Evict any cached LLMBawt instances for this bot
        service.invalidate_bot_instances(effective_bot_id)

        return HistoryClearResponse(
            success=True,
            message=f"History cleared for bot '{effective_bot_id}'"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, "Failed to clear history") from e


def _clear_user_history(service, bot_id: str, user_id: str) -> HistoryClearResponse:
    """Clear one user's threads (messages and rolling summaries) of a bot.

    Matches the user-bound ``messages_clear`` contract (TASK-2279).
    """
    owner = user_id.strip()
    if not owner:
        raise HTTPException(status_code=400, detail="user_id must be nonblank")
    try:
        client = service.get_memory_client(bot_id, owner)
        if client is None:
            raise RuntimeError("Memory service unavailable")
        deleted = client.clear_messages(user_id=owner)
        service.invalidate_bot_instances(bot_id)
        return HistoryClearResponse(
            success=True,
            message=f"History cleared for user '{owner}' on bot '{bot_id}'",
            deleted_count=int(deleted),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, "Failed to clear user history") from e


def _clear_history_direct(client, bot_id: str) -> bool:
    """Clear messages without loading a model.

    A zero message count is still a successful idempotent clear.
    """
    if client is None:
        return False
    try:
        deleted_messages = client.clear_messages()
        if type(deleted_messages) is int and deleted_messages >= 0:
            log.info("History cleared through cached client for bot '%s'", bot_id)
            return True
        log.warning("Cached history clear incomplete for '%s': messages=%r",
                    bot_id, deleted_messages)
        return False
    except Exception as e:
        log.warning("Cached history clear failed for '%s': %s", bot_id, e)
        return False


class HeardCutRequest(BaseModel):
    char_offset: int = Field(ge=0, description="Characters of the stored reply the user heard")
    bot_id: str | None = None
    user_id: str | None = None


@mutation_router.post("/v1/history/{message_id}/heard", tags=["History"])
async def cut_to_heard(message_id: str, request: Request):
    """TASK-2992: keep only the part of a spoken reply the user heard.

    ``char_offset`` counts characters from the start of the stored reply; the
    cut snaps back to a word boundary. A reply still being generated has no
    row yet, so the cut is held and applied by its final write.

    Chat bots only (TASK-3893): an agent's reply is a work record, so talking
    over it never removes text from its history.
    """
    from ...bot_types import is_chat_bot
    from ...bots import BotManager
    from ...memory.heard_cut import PENDING_CUTS

    body = await read_body(request, HeardCutRequest)
    service = get_service()
    require_known_bot(body.bot_id, getattr(service, "config", None))
    effective_bot_id = body.bot_id or service._default_bot
    owner = body.user_id.strip() if body.user_id and body.user_id.strip() else None
    if not is_chat_bot(BotManager(getattr(service, "config", None)).get_bot(effective_bot_id)):
        return {"ok": True, "applied": False, "content": None}
    # Always hold it too: a turn still finishing would overwrite a cut made now.
    PENDING_CUTS.put(message_id, body.char_offset)
    try:
        client = (service.get_memory_client(effective_bot_id, owner) if owner
                  else service.get_memory_client(effective_bot_id))
        if client is None:
            raise RuntimeError("Memory service unavailable")
        stored = await asyncio.to_thread(
            client.truncate_message_to_heard, message_id, body.char_offset, user_id=owner)
    except Exception as e:
        raise internal_error(e, f"Failed to cut message {message_id}") from e
    if stored is not None:
        service.invalidate_bot_instances(effective_bot_id)

        def tell_open_chats() -> None:
            segments = segments_for_page(service, effective_bot_id, [
                {"id": message_id, "role": "assistant", "content": stored}]).get(message_id)
            if segments:
                publish_reply_heard(effective_bot_id, owner, message_id, stored, segments)

        await asyncio.to_thread(tell_open_chats)
    return {"ok": True, "applied": stored is not None, "content": stored}


@mutation_router.post("/v1/history/{message_id}/keep-full", tags=["History"])
def keep_full(
    message_id: str,
    bot_id: str = Query(description="Bot ID"),
    user_id: Annotated[str | None, Query(description="Only this user's reply")] = None,
):
    """TASK-3893: undo a heard cut, so the bot remembers its whole reply."""
    from ...memory.heard_cut import PENDING_CUTS
    from ..dependencies import get_turn_log_store

    service = get_service()
    require_known_bot(bot_id, getattr(service, "config", None))
    if user_id is not None and not user_id.strip():
        raise HTTPException(status_code=400, detail="user_id must be nonblank")
    engine = getattr(get_turn_log_store(), "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Turn log storage unavailable")
    try:
        kept = keep_full_reply(engine, bot_id, message_id, user_id.strip() if user_id else None)
    except Exception as e:
        raise internal_error(e, f"Failed to restore message {message_id}") from e
    if kept is None:
        raise HTTPException(status_code=404, detail="No interrupted reply to restore")
    PENDING_CUTS.take(message_id)
    service.invalidate_bot_instances(bot_id)
    publish_reply_heard(bot_id, kept["user_id"], message_id, kept["content"], None)
    return {"ok": True, "content": kept["content"]}


@mutation_router.post("/v1/turn-logs/{turn_id}/wipe", tags=["History"])
def wipe_turn_route(turn_id: str):
    """TASK-3469: permanently delete a turn, its prompt, reply and tool calls.

    Hard delete, not the recoverable forget. See ``service/turn_wipe.py``.
    """
    from ..dependencies import get_turn_log_store
    from ..turn_wipe import TurnNotFound, TurnStillRunning, wipe_turn

    engine = getattr(get_turn_log_store(), "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Turn log storage unavailable")
    try:
        result = wipe_turn(engine, turn_id)
    except TurnNotFound:
        raise HTTPException(status_code=404, detail=f"Turn '{turn_id}' not found") from None
    except TurnStillRunning:
        raise HTTPException(status_code=409, detail="That turn is still running") from None
    except Exception as e:
        raise internal_error(e, f"Failed to wipe turn {turn_id}") from e
    # Cached instances would otherwise keep serving the wiped messages.
    get_service().invalidate_bot_instances(result["bot_id"])
    publish_messages_removed(result["bot_id"], result.get("user_id"), result["message_ids"], turn_id)
    log.info("Wiped turn %s for bot %s: %d messages, %d tool calls", turn_id,
             result["bot_id"], len(result["message_ids"]), result["tool_calls_deleted"])
    return {"ok": True, **result}


@mutation_router.delete("/v1/history/{message_id}", response_model=HistoryClearResponse, tags=["History"])
def delete_message(
    message_id: str,
    bot_id: str = Query(None, description="Bot ID (uses default if not specified)"),
    user_id: Annotated[str | None, Query(description="Only delete this user's message")] = None,
):
    """Delete (forget) a single message by its ID.

    Moves the message to the bot's ``*_forgotten_messages`` archive table so it
    stops appearing in history but stays recoverable. Backs the chat UI delete
    button (``DELETE /api/chat/history/{id}``); ``message_id`` is the DB UUID the
    ``GET /v1/history`` response carries, and a leading prefix (>= 8 chars) also
    matches. Returns 404 when no such message exists for the bot.

    NOTE: single-segment path, so it does not collide with the more specific
    ``DELETE /v1/history/summary/{summary_id}`` route (two segments) or the
    no-param ``DELETE /v1/history`` clear-all route.
    """
    service = get_service()
    effective_bot_id = bot_id or service._default_bot

    try:
        if user_id is not None and not user_id.strip():
            raise HTTPException(status_code=400, detail="user_id must be nonblank")
        owner = user_id.strip() if user_id else None
        client = (service.get_memory_client(effective_bot_id, owner) if owner
                  else service.get_memory_client(effective_bot_id))
        if client is None:
            raise RuntimeError("Memory service unavailable")
        forgotten = (client.ignore_message_by_id(message_id, user_id=owner) if owner
                     else client.ignore_message_by_id(message_id))

        if not forgotten:
            raise HTTPException(
                status_code=404,
                detail=f"Message '{message_id}' not found for bot '{effective_bot_id}'",
            )

        # Evict cached LLMBawt instances so their in-memory history_manager
        # doesn't keep serving the just-forgotten message on the next turn.
        service.invalidate_bot_instances(effective_bot_id)
        publish_messages_removed(effective_bot_id, owner, [message_id])

        return HistoryClearResponse(
            success=True,
            message=f"Message '{message_id}' deleted for bot '{effective_bot_id}'",
            deleted_count=1,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, f"Failed to delete message {message_id}") from e
