"""Turn log retrieval routes."""

import json
import logging
from datetime import datetime
from types import SimpleNamespace
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, field_validator
from fastapi.responses import Response
from sqlalchemy import func
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, select

from llm_bawt.bot_tags.facade import TagPolicyUnavailable
from llm_bawt.bot_tags.vocabulary import TAG_SLUG

from ...entity_presentation import EntityPresentationResolver
from ...message_authorship import AuthorReference
from ..dependencies import get_service, get_tool_approval_policy_store, get_turn_log_store
from ..context_trend import load_context_trend
from ..turn_duration_stats import load_turn_duration_stats
from ..schemas import (
    RecentBotTurn,
    RecentByBotsResponse,
    ToolCallEvent,
    ToolCallEventsResponse,
    TurnLogDetail,
    TurnLogListItem,
    TurnLogListResponse,
)
from ...sessions.persistence import persistence_for_turn, private_turn_fields
from .bot_visibility import BotView, current_view
from .service_auth import LimitedTo, web_user
from ..request_body import capped_route
from ..http_errors import store_errors
from ..tool_call_events import extract_trigger_message, message_id_matches, parse_message_filters
from ...sessions.llm_response_store import LlmResponseStore, serialize_responses
from ...sessions.worker_lifecycle_store import WorkerLifecycleStore
from ..trigger_authors import trigger_authors
from ...sessions.tool_call_store import ToolCallRecord, ToolCallStore
from ..turn_logs import MAX_TURN_IDENTITY_BATCH, MAX_TURN_IDENTITY_ID_LENGTH, TurnLogStore
from ..turn_response_tail import response_tail

log = logging.getLogger(__name__)

router = APIRouter()


def _parse_json(value: str | None):
    if not value:
        return None
    try:
        return json.loads(value)
    except Exception:
        return value


def _parse_token_usage(value: str | None) -> dict | None:
    """Decode token_usage_json from a turn-log row, returning None on bad JSON.

    The column may be missing on rows persisted before this field was added —
    `getattr(row, "token_usage_json", None)` already handles that case; here we
    just guard against malformed JSON so a single bad row can't 500 the route.
    """
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def _records_to_calls(records: list[ToolCallRecord], *, turn_ended_at=None) -> list[dict]:
    """Shape ``tool_call_records`` rows into the frontend tool-card dict list.

    TASK-364: ``ToolCallRecord`` is the single canonical source of tool-call
    data — written incrementally as tool_start/tool_end fire (via the Redis
    sink), it survives mid-stream reloads and terminated turns. The former
    ``turn_logs.tool_calls_json`` blob was a vestigial finalize-time copy and
    is no longer read. Rows are ordered by ``created_at`` (call order); each
    dict carries per-call timing and the SDK ids that let reload nest
    sub-agent children under their parent.
    """
    ordered = sorted(records, key=lambda r: (r.created_at is None, r.created_at))
    out: list[dict] = []
    for row in ordered:
        args = _parse_json(row.arguments_json) or {}
        if not isinstance(args, dict):
            args = {"raw": args}
        # In-flight calls (no ended_at) MUST have result=None so the frontend
        # renders "running…".  Empty string would be treated as completed.
        interrupted = row.result_text is None and (
            turn_ended_at is not None or (row.ended_at is not None and row.result_complete is False)
        )
        is_finished = row.ended_at is not None or (row.result_text is not None and row.result_text != "")
        result_value = row.result_text if is_finished else None
        out.append({
            "iteration": row.iteration or 1,
            "index": len(out) + 1,
            "tool": row.tool_name,
            "name": row.tool_name,
            "arguments": args,
            "result": result_value,
            "status": "interrupted" if interrupted else ("completed" if is_finished else "pending"),
            "call_id": row.call_id,
            "started_at": row.started_at,
            "exec_started_at": row.exec_started_at,
            "exec_tracked": row.exec_tracked,
            "ended_at": row.ended_at,
            "duration_ms": row.duration_ms,
            "text_offset": row.text_offset,
            "reasoning_offset": row.reasoning_offset,
            "is_error": row.is_error,
            # TASK-344: SDK ids so sub-agent nesting survives reload.
            "tool_use_id": row.tool_use_id,
            "parent_tool_use_id": row.parent_tool_use_id,
            # TASK-2110: requesting LLM response; None = unknown/legacy.
            "response_id": row.response_id,
            # TASK-305: approval gate data for history-recalled tool cards.
            "approval_request_id": row.approval_request_id,
            "approval_status": row.approval_status,
            "preapproved": row.preapproved,
            # TASK-977: raw {asset_id, kind} refs; _enrich_call_attachments
            # turns them into URL envelopes before the response leaves.
            "attachments": _parse_json(row.attachments_json) or [],
            "result_meta": {
                "record_id": row.id,
                "preview_chars": len(row.result_text or ""),
                "total_chars": row.result_total_chars,
                "total_bytes": row.result_total_bytes,
                "total_tokens": row.result_total_tokens,
                "skill_context_tokens": row.skill_context_tokens if row.tool_name == "Skill" else None,
                "sha256": row.result_sha256,
                "content_type": row.result_content_type or "text/plain",
                "complete": row.result_complete,
                "available": bool(row.result_payload_available),
                "legacy": row.result_complete is None,
            },
        })
    return out


def _turn_responses(store: TurnLogStore, turns: list) -> dict[str, list[dict]]:
    """TASK-2110: per-response records for turns, keyed by turn id."""
    turn_ids = [t.id for t in turns if getattr(t, "id", None)]
    if store.engine is None or not turn_ids:
        return {}
    with store_errors("read the turn's responses"):
        rows = LlmResponseStore(store.engine).for_turns(turn_ids)
    ended = {t.id: getattr(t, "ended_at", None) is not None for t in turns}
    return {
        turn_id: serialize_responses(records, turn_ended=ended.get(turn_id, False))
        for turn_id, records in rows.items()
    }


def _hidden_message_ids(store: TurnLogStore, turns: list) -> set[tuple[str, str]]:
    """(bot_id, message id) pairs of the turns' prompts and replies that were hidden (ignored). Never raises.

    History omits forgotten rows; the chat's turn-log backfill uses these flags so
    it does not resurrect them.
    """
    pairs = {(t.bot_id, mid) for t in turns if getattr(t, "bot_id", None)
             for mid in (getattr(t, "trigger_message_id", None), getattr(t, "assistant_message_id", None)) if mid}
    if store.engine is None or not pairs:
        return set()
    from sqlalchemy import text

    from ...utils.bot_partition import sanitize_table_name

    stored = {pair: (sanitize_table_name(pair[0]), pair[1]) for pair in pairs}
    try:
        with store.engine.connect() as conn:
            rows = conn.execute(
                text("SELECT bot_id, id FROM forgotten_messages "
                     "WHERE bot_id = ANY(:bots) AND id = ANY(:ids)"),
                {"bots": sorted({b for b, _ in stored.values()}), "ids": sorted({i for _, i in pairs})},
            ).all()
    except Exception:
        log.warning("Hidden message lookup unavailable", exc_info=True)
        return set()
    hidden = {(r[0], r[1]) for r in rows}
    return {pair for pair, key in stored.items() if key in hidden}


def _trigger_authors(store: TurnLogStore, turns: list, live=None) -> dict[str, dict]:
    """Who wrote each turn's trigger message, keyed by turn id. Never raises.

    The same envelope history and ``turn_start`` carry, so a chat that rebuilds
    the message from its turn names the sender as a reload would (TASK-4036). A
    running turn whose message isn't saved yet uses what ``turn_start`` said.
    """
    shown: dict[str, dict] = {}
    try:
        with store.engine.connect() as conn:
            saved = trigger_authors(conn, (
                (getattr(t, "bot_id", None), getattr(t, "trigger_message_id", None)) for t in turns))
        refs = {key: AuthorReference(a["entity_type"], a["entity_id"]) for key, a in saved.items()}
        cards = EntityPresentationResolver(store.engine).resolve_many_safe(refs.values()) if refs else {}
        for t in turns:
            ref = refs.get((getattr(t, "bot_id", None), getattr(t, "trigger_message_id", None)))
            if ref is not None:
                shown[t.id] = cards[(ref.entity_type, ref.entity_id)]
    except Exception:
        log.warning("Trigger author lookup unavailable", exc_info=True)
    if live is not None:
        for t in turns:
            if t.id not in shown and getattr(t, "ended_at", None) is None and (author := live.author(t.id)):
                shown[t.id] = author
    return shown


def _turn_workers(store: TurnLogStore, turns: list) -> dict[str, list[dict]]:
    """TASK-2169: persisted worker lifecycle for turns, keyed by turn id. Never raises."""
    turn_ids = [t.id for t in turns if getattr(t, "id", None)]
    if store.engine is None or not turn_ids:
        return {}
    try:
        return WorkerLifecycleStore(store.engine).for_turns(turn_ids)
    except Exception:
        log.warning("Turn worker lookup unavailable", exc_info=True)
        return {}


def _enrich_call_attachments(calls: list[dict]) -> None:
    """Resolve per-call attachment refs into envelopes in place (TASK-977).

    One batched media_assets lookup for every call, through the same
    serializer /v1/history uses, so tool-card previews are wire-identical to
    the live tool_end envelopes. Unresolvable refs drop out; any failure
    degrades to no inline media rather than failing the tool-call listing.
    """
    carriers = [c for c in calls if c.get("attachments")]
    if not carriers:
        return
    try:
        from ...media.serializers import enrich_attachments_for_messages
        from ..dependencies import get_media_asset_store

        enrich_attachments_for_messages(carriers, get_media_asset_store(get_service().config))
    except Exception as exc:
        log.warning("Tool-call attachment enrichment failed: %s", exc)
        for call in carriers:
            call["attachments"] = []


def _enrich_call_approvals(calls: list[dict]) -> None:
    """Name the bot that resolved each gated call, in place (TASK-1609).

    One batched read of the calls' approval requests. Only a resolution by an
    ``approve_ops`` grant holder adds ``approval_resolved_by_bot`` and
    ``approval_resolution_message``; a person's decision adds nothing. Any
    failure leaves the cards without a resolver rather than failing the listing.
    """
    ids = {c["approval_request_id"] for c in calls
           if c.get("approval_request_id") and c.get("approval_status")}
    if not ids:
        return
    try:
        resolutions = get_tool_approval_policy_store(get_service().config).requests.bot_resolutions(ids)
    except Exception as exc:
        log.warning("Tool-call approval resolver enrichment failed: %s", exc)
        return
    for call in calls:
        found = resolutions.get(call.get("approval_request_id"))
        if found:
            call["approval_resolved_by_bot"], call["approval_resolution_message"] = found


def _live_tool_calls(store: TurnLogStore, turn_id: str) -> list[dict]:
    """Read tool-call rows from `tool_call_records` for a single turn.

    TASK-364: this is now the canonical read path for every turn (not just
    in-flight ones) — the `tool_calls_json` blob is no longer written or read.
    """
    if store.engine is None or not turn_id:
        return []
    with store_errors("read the tool calls"), Session(store.engine) as session:
        rows = list(
            session.exec(
                select(ToolCallRecord)
                .where(ToolCallRecord.turn_id == turn_id)
                .order_by(ToolCallRecord.created_at)
            ).all()
        )
    parent = store.get_turn(turn_id)
    calls = _records_to_calls(rows, turn_ended_at=parent.ended_at if parent else None)
    _enrich_call_attachments(calls)
    _enrich_call_approvals(calls)
    return calls


def _private_steps(row, signed_in: str | None) -> dict | None:
    """An open private turn's tool steps, for the signed-in user it belongs to.

    They are held in memory (TASK-5131), so their record ids name nothing a
    result could be fetched by. ``None`` for anyone else, an ordinary turn, or
    once the private chat has ended.
    """
    sink = persistence_for_turn(row.id)
    if not sink.private or not signed_in or signed_in != row.user_id:
        return None
    held = SimpleNamespace(engine=sink.tool_engine(row.id, None))
    if held.engine is None:
        return None
    with store_errors("read the tool calls"), Session(held.engine) as session:
        records = list(session.exec(select(ToolCallRecord).where(ToolCallRecord.turn_id == row.id)).all())
    calls = _records_to_calls(records, turn_ended_at=row.ended_at)
    for call in calls:
        call["result_meta"]["record_id"] = None
    return {
        "tool_calls": calls,
        "responses": _turn_responses(held, [row]).get(row.id, []),
        "workers": _turn_workers(held, [row]).get(row.id, []),
    }


def _in_flight_steer_caps(service, rows) -> dict[str, list[str]]:
    """Sorted steer capabilities of each in-flight row's run (TASK-1243).

    The run's pinned value decides. A row not bound yet stands in with what
    its bot would bind now, read once per bot. Ended rows are left out.
    """
    from ...steer_capabilities import NO_STEER_CAPS, bot_steer_caps, run_steer_caps

    provisional_by_bot: dict[str, frozenset[str]] = {}

    def provisional(bot_id: str) -> frozenset[str]:
        if bot_id not in provisional_by_bot:
            caps = NO_STEER_CAPS
            try:
                from ...bots import BotManager

                bot = BotManager(service.config).get_bot(bot_id) if bot_id else None
                caps = bot_steer_caps(bot) if bot is not None else NO_STEER_CAPS
            except Exception:
                log.warning("steer caps unavailable for bot %s", bot_id, exc_info=True)
            provisional_by_bot[bot_id] = caps
        return provisional_by_bot[bot_id]

    result: dict[str, list[str]] = {}
    for row in rows:
        if getattr(row, "ended_at", None) is not None:
            continue
        backend = (getattr(row, "agent_backend", None) or "").strip()
        stored = getattr(row, "agent_steer_caps", None)
        bot_caps = None if backend or stored is not None else provisional(row.bot_id or "")
        result[row.id] = sorted(run_steer_caps(backend=backend, caps=stored, provisional=bot_caps))
    return result


def _live_tool_call_counts(store: TurnLogStore, turn_ids: list[str]) -> dict[str, int]:
    """Count realtime tool-call rows for multiple turns in one query."""
    if store.engine is None or not turn_ids:
        return {}
    with store_errors("count the tool calls"), Session(store.engine) as session:
        rows = session.exec(
            select(ToolCallRecord.turn_id, func.count())
            .where(ToolCallRecord.turn_id.in_(turn_ids))
            .group_by(ToolCallRecord.turn_id)
        ).all()

    counts: dict[str, int] = {}
    for turn_id, count in rows:
        if turn_id:
            counts[str(turn_id)] = int(count or 0)
    return counts


@router.get("/v1/turn-logs/duration-stats", tags=["Debug"])
def turn_duration_stats(
    days: int = Query(7, ge=1, le=7),
    tag: str | None = Query(None, pattern=TAG_SLUG.pattern, description="Current catalog tag"),
    bot_id: str | None = Query(None, min_length=1, max_length=64),
    user_id: str | None = Query(None, min_length=1, max_length=128),
):
    """Per-bot and pooled per-tag p50/p95/max turn duration, in milliseconds."""
    store = get_turn_log_store()
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")
    try:
        return load_turn_duration_stats(
            store.engine, days=days, tag=tag, bot_id=bot_id, user_id=user_id,
        )
    except TagPolicyUnavailable as exc:
        raise HTTPException(status_code=503, detail="Bot tags unavailable") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        log.warning("Turn duration stats unavailable: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Turn duration stats unavailable") from exc


@router.get("/v1/turn-logs/context-trend", tags=["Debug"])
def context_trend(
    user_id: str = Query(..., min_length=1),
    bot_id: str = Query(..., min_length=1),
    days: int = Query(90, ge=1, le=365),
    limit: int = Query(60, ge=1, le=120),
):
    store = get_turn_log_store()
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")
    return load_context_trend(store.engine, user_id=user_id, bot_id=bot_id, days=days, limit=limit)


@router.get("/v1/turn-logs", response_model=TurnLogListResponse, tags=["Debug"])
def list_turn_logs(
    bot_id: str | None = Query(None, description="Filter by bot ID"),
    user_id: str | None = Query(None, description="Filter by user ID"),
    model: str | None = Query(None, description="Filter by model alias"),
    request_id: str | None = Query(None, description="Filter by request ID"),
    status: str | None = Query(None, description="Filter by status"),
    active_only: bool = Query(False, description="Only in-progress turns (ended_at IS NULL), path-agnostic"),
    stream: bool | None = Query(None, description="Filter by streaming mode"),
    has_tools: bool | None = Query(None, description="Filter by presence of tool calls"),
    since_hours: int = Query(168, ge=1, le=168, description="Recent N hours for historical turns; ignored with active_only"),
    limit: int = Query(100, ge=1, le=200, description="Max rows to return"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
):
    """List persisted turn logs (24h TTL by default)."""
    service = get_service()
    store = get_turn_log_store()
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")

    rows, total_count = store.list_turns(
        bot_id=bot_id,
        user_id=user_id,
        model=model,
        request_id=request_id,
        status=status,
        active_only=active_only,
        stream=stream,
        has_tools=has_tools,
        only_bots=current_view().only,
        since_hours=since_hours,
        limit=limit,
        offset=offset,
    )

    # TASK-364: tool-call counts come solely from tool_call_records (the
    # canonical store) for every turn — the tool_calls_json blob is retired.
    live_tool_counts = _live_tool_call_counts(store, [row.id for row in rows])

    # TASK-661: batch-fetch per-turn changed-file summaries so history
    # hydration can graft file links via the existing turn-log backfill.
    changed_files_by_turn: dict[str, dict] = {}
    try:
        changed_files_by_turn = store.changed_files_summaries_for_turns(
            [row.id for row in rows]
        )
    except Exception:
        changed_files_by_turn = {}

    # TASK-269: embed the persisted question for turns that ended on one, so the
    # UI can render a QuestionMessage straight from history hydration.
    pq_store = service._pending_question_store
    questions_by_turn: dict[str, dict] = {}
    if pq_store is not None:
        for row in rows:
            if getattr(row, "end_reason", None) != "question":
                continue
            qrow = None
            qid = getattr(row, "question_id", None)
            if qid:
                qrow = pq_store.get(qid)
            if qrow is None:
                qrow = pq_store.get_by_turn(row.id)
            if qrow is not None:
                questions_by_turn[row.id] = pq_store.row_to_dict(qrow)

    # TASK-1074: mid-turn joiners get the current transient phase (never stored).
    live_phases = service._live_turn_phases
    steer_caps_by_turn = _in_flight_steer_caps(service, rows)
    # Enrich, never filter: another-session busy work must not look idle.
    from ...delivery.steer_session import owned_turn_sessions

    try:
        active_sessions = owned_turn_sessions(
            store.engine, [row for row in rows if getattr(row, "ended_at", None) is None],
        )
    except Exception:
        log.warning("Active turn durable sessions unavailable", exc_info=True)
        active_sessions = {}  # unknown session is fail-closed at submit, not idle
    hidden = _hidden_message_ids(store, rows)
    authors = _trigger_authors(store, rows, live_phases)
    items = []
    for row in rows:
        tool_call_count = live_tool_counts.get(row.id, 0)
        response_text = row.response_text or ""
        response_preview = response_text[:300] if response_text else None
        items.append(
            TurnLogListItem(
                id=row.id,
                lane=getattr(row, "lane", None) or "main",
                created_at=row.created_at,
                request_id=row.request_id,
                path=row.path,
                stream=row.stream,
                model=row.model,
                bot_id=row.bot_id,
                user_id=row.user_id,
                status=row.status,
                latency_ms=row.latency_ms,
                user_prompt=row.user_prompt,
                response_preview=response_preview,
                response_tail=response_tail(response_text),
                response_chars=len(response_text),
                response_preview_truncated=bool(response_text and len(response_text) > len(response_preview or "")),
                tool_call_count=tool_call_count,
                error_text=row.error_text,
                animation=getattr(row, "animation", None),
                agent_session_key=getattr(row, "agent_session_key", None),
                agent_request_id=getattr(row, "agent_request_id", None),
                trigger_message_id=getattr(row, "trigger_message_id", None),
                trigger_author=authors.get(row.id),
                trigger_hidden=(row.bot_id, getattr(row, "trigger_message_id", None)) in hidden,
                reply_hidden=(row.bot_id, getattr(row, "assistant_message_id", None)) in hidden,
                **{"session_id": active_sessions.get(row.id), **private_turn_fields(row.id)},
                assistant_message_id=getattr(row, "assistant_message_id", None),
                token_usage=_parse_token_usage(getattr(row, "token_usage_json", None)),
                quota_snapshot=_parse_token_usage(getattr(row, "quota_snapshot_json", None)),
                no_tools_recorded=getattr(row, "no_tools_recorded", None),
                end_reason=getattr(row, "end_reason", None),
                question_id=getattr(row, "question_id", None),
                parent_turn_id=getattr(row, "parent_turn_id", None),
                ended_at=getattr(row, "ended_at", None),
                question=questions_by_turn.get(row.id),
                changed_files=changed_files_by_turn.get(row.id),
                live_phase=(
                    live_phases.get(row.id)
                    if live_phases is not None and getattr(row, "ended_at", None) is None
                    else None
                ),
                steer_caps=steer_caps_by_turn.get(row.id),
                waiting_steers=(
                    live_phases.waiting_steers(row.id)
                    if live_phases is not None and getattr(row, "ended_at", None) is None
                    else None
                ),
            )
        )

    return TurnLogListResponse(
        turns=items,
        total_count=total_count,
        filters={
            "bot_id": bot_id,
            "user_id": user_id,
            "model": model,
            "request_id": request_id,
            "status": status,
            "active_only": active_only,
            "stream": stream,
            "has_tools": has_tools,
            "since_hours": since_hours,
            "limit": limit,
            "offset": offset,
        },
    )


@router.get(
    "/v1/turn-logs/recent-by-bot",
    response_model=RecentByBotsResponse,
    tags=["Debug", "History"],
)
def recent_turns_by_bot(
    user_id: str = Query(..., description="User to scope by (required)"),
    bot_ids: str | None = Query(
        None,
        description=(
            "Comma-separated bot slugs to restrict to. Omit to return the latest "
            "turn for every bot this user has talked to in the window."
        ),
    ),
    since_hours: int = Query(
        168, ge=1, le=168, description="Only consider turns from the recent N hours (max 7d)."
    ),
    preview_chars: int = Query(
        180,
        ge=20,
        le=600,
        description="Trim user_prompt / response_text to this many characters.",
    ),
):
    """Return one "most recent turn" summary per bot in a single round trip.

    Replaces the per-bot dashboard fan-out (one ``/v1/history`` call per bot)
    with a single ``DISTINCT ON (bot_id)`` query. Useful for "who did I talk
    to recently, and what about?" UIs where each tile needs:

      - last activity timestamp + latency
      - last user prompt + assistant response preview
      - tool call count for the turn (incl. in-flight)
      - model used + token usage

    Bots in ``bot_ids`` that have no turn in the window are simply absent
    from the response — callers detect "no activity" by checking which slugs
    are missing from the returned ``turns`` list.
    """
    store = get_turn_log_store()
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")

    bot_list: list[str] | None = None
    if bot_ids:
        bot_list = [b.strip() for b in bot_ids.split(",") if b.strip()]
        # Empty after parsing → treat as "no filter" instead of "match nothing".
        if not bot_list:
            bot_list = None

    rows = store.recent_turns_by_bot(
        user_id=user_id,
        bot_ids=bot_list,
        since_hours=since_hours,
    )

    # TASK-364: counts come solely from tool_call_records (canonical store)
    # for every turn — finalized and in-flight alike; the blob is retired.
    live_counts = _live_tool_call_counts(store, [row.id for row in rows])

    items: list[RecentBotTurn] = []
    for row in rows:
        tool_call_count = live_counts.get(row.id, 0)
        user_prompt = (row.user_prompt or "")[:preview_chars] or None
        response_text = row.response_text or ""
        response_preview = response_text[:preview_chars] if response_text else None
        items.append(
            RecentBotTurn(
                bot_id=row.bot_id or "",
                turn_id=row.id,
                created_at=row.created_at,
                model=row.model,
                status=row.status,
                latency_ms=row.latency_ms,
                user_prompt_preview=user_prompt,
                response_preview=response_preview,
                response_tail=response_tail(response_text),
                response_chars=len(response_text),
                response_preview_truncated=bool(
                    response_text and response_preview and len(response_text) > len(response_preview)
                ),
                tool_call_count=tool_call_count,
                token_usage=_parse_token_usage(getattr(row, "token_usage_json", None)),
                quota_snapshot=_parse_token_usage(getattr(row, "quota_snapshot_json", None)),
                trigger_message_id=getattr(row, "trigger_message_id", None),
            )
        )

    # Sort newest-first so the caller doesn't have to.
    items.sort(key=lambda r: r.created_at, reverse=True)
    return RecentByBotsResponse(turns=items)


@router.get("/v1/bots/{bot_id}/in-turn", tags=["Bots"])
def bot_in_turn(bot_id: str):
    """Report whether a bot is currently in a turn (path-agnostic).

    ``in_turn`` is true for any accepted, unfinished turn: the same predicate
    admission uses (TASK-1231C), with no age window. An open admission
    reservation is not yet an executing turn.
    """
    store = get_turn_log_store()
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")

    turn = store.active_turn_for_bot(bot_id)
    if turn is None:
        return {"bot_id": bot_id, "in_turn": False}
    return {
        "bot_id": bot_id,
        "in_turn": True,
        "turn_id": turn.id,
        "status": turn.status,
        "model": turn.model,
        "started_at": turn.created_at.isoformat() if turn.created_at else None,
    }


@router.get("/v1/bots/{bot_id}/latest", tags=["Bots"])
async def bot_latest_activity(
    bot_id: str,
    user_id: str = Query(
        ..., description="User scope — the event stream is per (bot, user)."
    ),
):
    """Latest realtime activity for an AGENT bot, reconstructed from the Redis
    event stream.

    Returns the last user prompt and the streamed assistant text (``full_text``
    plus ``last_bubble`` — the segment since the most recent tool boundary),
    with ``streaming`` telling you whether the turn is still in flight. This
    reflects an in-flight turn AS IT STREAMS — unlike ``/v1/bots/{id}/in-turn``
    (turn-log DB, lands at turn end). Agent bots only: chat bots don't emit
    ``text_delta``, so their assistant text can't be reconstructed here.
    """
    service = get_service()
    subscriber = service._redis_subscriber
    if subscriber is None:
        raise HTTPException(
            status_code=503, detail="Redis event stream unavailable"
        )
    snap = await subscriber.latest_activity(bot_id, user_id)
    if snap is None:
        return {"bot_id": bot_id, "user_id": user_id, "active": False}
    # What the turn is doing right now, such as waiting on a background command
    # with its answer already written (TASK-5104).
    phases = service._live_turn_phases
    phase = phases.get(snap["turn_id"]) if phases is not None and snap["streaming"] else None
    return {"active": True, **snap, "live_phase": phase}


class EgressCaptureIn(BaseModel):
    """One provider-bound proxy body from an agent bridge (TASK-502)."""
    request_id: str = Field(min_length=1, max_length=128)
    seq: int = Field(ge=1)
    attempt: int = Field(default=1, ge=1)
    provider: str | None = Field(default=None, max_length=64)
    transport: str | None = Field(default=None, max_length=64)
    captured_at: str | None = None
    body_json: str


def record_turn_egress(capture: EgressCaptureIn):
    """Attach a proxy egress capture to the turn bound to its request id."""
    store = get_turn_log_store()
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")
    turn_id = store.turn_id_for_agent_request(capture.request_id)
    if turn_id is None:
        raise HTTPException(status_code=404, detail="No turn bound to request_id")
    from ...sessions.private_prompts import turn_is_private

    if turn_is_private(store.engine, turn_id):
        # TASK-3968: the body is the whole conversation; a private one is not kept.
        return {"turn_id": turn_id, "created": False}
    from ..egress_capture_store import EgressCaptureStore

    created = EgressCaptureStore(store.engine).record(
        turn_id=turn_id, capture=capture.model_dump(),
    )
    return {"turn_id": turn_id, "created": created}


# The body is JSON inside JSON, so it arrives larger than the store counts it. One
# somewhat over the store's limit must still get in: its size and hash are recorded.
router.add_api_route(
    "/v1/turn-logs/egress", record_turn_egress, methods=["POST"], tags=["Debug"],
    route_class_override=capped_route(64 * 1024 * 1024, "egress capture too large"),
)


class TurnIdentitiesRequest(BaseModel):
    turn_ids: list[str] = Field(max_length=MAX_TURN_IDENTITY_BATCH)

    @field_validator("turn_ids")
    @classmethod
    def bounded_nonblank_ids(cls, value: list[str]) -> list[str]:
        if any(not turn_id.strip() or len(turn_id) > MAX_TURN_IDENTITY_ID_LENGTH for turn_id in value):
            raise ValueError("Turn IDs must be nonblank bounded strings")
        return value


class TurnIdentity(BaseModel):
    id: str
    bot_id: str | None
    user_id: str | None


class TurnIdentitiesResponse(BaseModel):
    by_turn: dict[str, TurnIdentity | None]


@router.post(
    "/v1/turn-logs/identities",
    response_model=TurnIdentitiesResponse,
    tags=["Debug"],
)
def get_turn_identities(body: TurnIdentitiesRequest):
    """Batch exact turn ownership only; absent or legacy owners stay explicit."""
    store = get_turn_log_store()
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")
    identities = store.turn_identities(body.turn_ids)
    return {"by_turn": {turn_id: identities.get(turn_id) for turn_id in body.turn_ids}}


class TurnResponse(BaseModel):
    id: str
    bot_id: str
    user_id: str
    response: str | None
    status: str
    ended_at: datetime | None


class _TurnResponseRoute(APIRoute):
    """Keep this projection and its handled errors out of HTTP caches."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def no_store(request: Request):
            try:
                response = await handler(request)
            except HTTPException as exc:
                response = await http_exception_handler(request, exc)
            except RequestValidationError as exc:
                response = await request_validation_exception_handler(request, exc)
            response.headers["Cache-Control"] = "no-store"
            return response

        return no_store


def get_turn_response(
    turn_id: str,
    bot_id: str = Query(..., min_length=1, description="Owning bot ID"),
    user_id: str = Query(..., min_length=1, description="Owning user ID"),
):
    """Get the raw persisted response without expanding a debug turn."""
    if any(not value.strip() for value in (turn_id, bot_id, user_id)):
        raise HTTPException(status_code=422, detail="Turn ID, bot ID and user ID must be nonblank")
    store = get_turn_log_store()
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")
    row = store.turn_response(turn_id, bot_id=bot_id, user_id=user_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Turn log not found")
    return row


router.add_api_route(
    "/v1/turn-logs/{turn_id}/response",
    get_turn_response,
    methods=["GET"],
    response_model=TurnResponse,
    route_class_override=_TurnResponseRoute,
    tags=["Debug"],
)


def request_for_viewer(request, view: BotView):
    """A turn's request without its messages, the whole prompt an admin's instructions are in."""
    if not view.limited or not isinstance(request, dict):
        return request
    return {key: value for key, value in request.items() if key != "messages"}


@router.get("/v1/turn-logs/{turn_id}", response_model=TurnLogDetail, tags=["Debug"])
def get_turn_log(
    turn_id: str,
    signed_in: Annotated[str | None, Depends(web_user)] = None,
):
    """Get one persisted turn log by ID. A signed-in person gets only their own.

    BawtHub's window also gets a running private reply and its tool steps so
    far, which no row holds, when the turn belongs to its signed-in user."""
    service = get_service()
    store = get_turn_log_store()
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")

    row = store.get_turn(turn_id)
    if row is None or (signed_in and signed_in != row.user_id):
        raise HTTPException(status_code=404, detail="Turn log not found")
    view = current_view()
    if view.limited:
        view.require(row.bot_id, "Turn log not found")

    parsed_request = _parse_json(row.request_json)
    parsed_request = request_for_viewer(parsed_request, view)
    # TASK-364: tool cards render from the canonical tool_call_records rows.
    steps = None
    said = {"response_text": row.response_text, "reasoning": getattr(row, "reasoning", None)}
    if signed_in and getattr(row, "ended_at", None) is None:
        said = persistence_for_turn(row.id).load_partial(row.id, said)  # TASK-4084
        steps = _private_steps(row, signed_in)
    if steps is None:
        steps = {
            "tool_calls": _live_tool_calls(store, row.id),
            "responses": _turn_responses(store, [row]).get(row.id, []),
            "workers": _turn_workers(store, [row]).get(row.id, []),
        }
    else:
        _enrich_call_attachments(steps["tool_calls"])
        _enrich_call_approvals(steps["tool_calls"])

    return TurnLogDetail(
        id=row.id,
        created_at=row.created_at,
        request_id=row.request_id,
        path=row.path,
        stream=row.stream,
        model=row.model,
        bot_id=row.bot_id,
        user_id=row.user_id,
        status=row.status,
        latency_ms=row.latency_ms,
        user_prompt=row.user_prompt,
        request=parsed_request,
        response=said["response_text"],
        reasoning=said["reasoning"],
        **steps,
        egress_requests=[] if view.limited else _turn_egress(store, row.id),
        error_text=row.error_text,
        animation=getattr(row, "animation", None),
        agent_session_key=getattr(row, "agent_session_key", None),
        agent_request_id=getattr(row, "agent_request_id", None),
        token_usage=_parse_token_usage(getattr(row, "token_usage_json", None)),
        quota_snapshot=_parse_token_usage(getattr(row, "quota_snapshot_json", None)),
        no_tools_recorded=getattr(row, "no_tools_recorded", None),
        end_reason=getattr(row, "end_reason", None),
        question_id=getattr(row, "question_id", None),
        parent_turn_id=getattr(row, "parent_turn_id", None),
        question=_question_for_turn(service, row),
        trigger_message_id=getattr(row, "trigger_message_id", None),
        assistant_message_id=getattr(row, "assistant_message_id", None),
        **private_turn_fields(row.id),
    )


def _turn_egress(store: TurnLogStore, turn_id: str) -> list[dict]:
    from ..egress_capture_store import EgressCaptureStore

    try:
        return EgressCaptureStore(store.engine).for_turn(turn_id)
    except Exception:
        log.warning("Turn egress captures unavailable turn_id=%s", turn_id, exc_info=True)
        return []


def _question_for_turn(service, row) -> dict | None:
    """Embedded question dict for a turn that ended on one (TASK-269)."""
    if getattr(row, "end_reason", None) != "question":
        return None
    pq_store = service._pending_question_store
    if pq_store is None:
        return None
    qrow = None
    qid = getattr(row, "question_id", None)
    if qid:
        qrow = pq_store.get(qid)
    if qrow is None:
        qrow = pq_store.get_by_turn(row.id)
    return pq_store.row_to_dict(qrow) if qrow is not None else None


@router.get("/v1/tool-calls", response_model=ToolCallEventsResponse, tags=["Debug"])
def get_tool_call_events(
    bot_id: str | None = Query(None, description="Filter by bot ID"),
    user_id: str | None = Query(None, description="Filter by user ID"),
    message_id: str | None = Query(None, description="Single message ID to match"),
    message_ids: list[str] | None = Query(None, description="Message IDs (repeat param or CSV)"),
    after: float | None = Query(None, description="Only include turns created after this unix timestamp"),
    before: float | None = Query(None, description="Only include turns created before this unix timestamp"),
    since_hours: int = Query(168, ge=1, le=168, description="Only include turns from recent N hours (ignored if after/before set)"),
    limit: int = Query(200, ge=1, le=1000, description="Max tool-call events to return"),
    signed_in: Annotated[str | None, Depends(web_user)] = None,
):
    """List tool-call events keyed by trigger message ID for history annotation.

    An open private chat's steps come back only to its signed-in user, and only
    when the request names the messages: a general listing never has them."""
    store = get_turn_log_store()
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")

    target_ids = parse_message_filters(message_id, message_ids)

    rows, _ = store.list_turns(
        bot_id=bot_id,
        user_id=user_id,
        # Don't filter by has_tools at the DB level: streaming/in-flight turns
        # have empty tool_calls_json but live rows in tool_call_records.  We
        # filter rows that produce zero events in the loop below.
        has_tools=None,
        trigger_message_ids=target_ids or None,
        after=after,
        before=before,
        since_hours=since_hours,
        limit=min(limit, 1000),
        offset=0,
    )

    # Batch-fetch real per-call timing for every turn in one query so each
    # tool call can carry its source event timestamp (started_at/ended_at)
    # instead of all sharing the turn-level created_at.
    records_by_turn: dict[str, list[ToolCallRecord]] = {}
    turn_ids = [r.id for r in rows if r.id]
    if turn_ids:
        with store_errors("read the tool calls"), Session(store.engine) as session:
            for rec in session.exec(select(ToolCallRecord).where(ToolCallRecord.turn_id.in_(turn_ids))).all():
                records_by_turn.setdefault(rec.turn_id, []).append(rec)

    responses_by_turn = _turn_responses(store, rows)
    workers_by_turn = _turn_workers(store, rows)
    events: list[ToolCallEvent] = []
    requests = store.request_json_for([row.id for row in rows if not row.trigger_message_id
                                       and row.id in records_by_turn])
    for row in rows:
        # TASK-364: tool cards render straight from the canonical
        # tool_call_records rows (batch-fetched above), which already carry
        # per-call timing — no blob, no separate timing-enrich pass.
        steps = _private_steps(row, signed_in) if target_ids else None
        if steps is None:
            steps = {
                "tool_calls": _records_to_calls(records_by_turn.get(row.id, []), turn_ended_at=row.ended_at),
                "responses": responses_by_turn.get(row.id, []),
                "workers": workers_by_turn.get(row.id, []),
            }
        if not steps["tool_calls"]:
            continue

        trigger_id = row.trigger_message_id
        trigger_role = "user"
        trigger_timestamp: float | None = None
        if not trigger_id:
            parsed_request = _parse_json(requests.get(row.id))
            trigger = extract_trigger_message(parsed_request)
            if trigger is not None:
                trigger_id, trigger_role, trigger_timestamp = trigger
                if target_ids and not message_id_matches(trigger_id, target_ids):
                    continue
            else:
                # Agent-backend turns store trigger_message_id directly.
                # If missing (legacy rows), fall back to the turn's own ID
                # so tool calls are still returned — the frontend maps them
                # via turn_id prefix matching.
                trigger_id = row.id
                trigger_timestamp = row.created_at.timestamp() if row.created_at else None

        events.append(
            ToolCallEvent(
                turn_id=row.id,
                turn_ended_at=row.ended_at,
                created_at=row.created_at,
                request_id=row.request_id,
                model=row.model,
                bot_id=row.bot_id,
                user_id=row.user_id,
                message_id=trigger_id,
                message_role=trigger_role,
                message_timestamp=trigger_timestamp,
                tool_call_count=len(steps["tool_calls"]),
                **steps,
            )
        )
        if len(events) >= limit:
            break

    _enrich_call_attachments([call for event in events for call in event.tool_calls])
    _enrich_call_approvals([call for event in events for call in event.tool_calls])

    events.sort(key=lambda event: event.created_at)
    return ToolCallEventsResponse(
        events=events,
        total_count=len(events),
        filters={
            "bot_id": bot_id,
            "user_id": user_id,
            "after": after,
            "before": before,
            "limit": limit,
        },
    )


@router.get("/v1/tool-calls/{record_id}/result", tags=["Debug"])
def get_tool_call_result(
    record_id: int,
    bot_id: str = Query(...),
    user_id: str = Query(...),
    offset: int = Query(0, ge=0),
    limit: int = Query(65_536, ge=1, le=262_144),
):
    service = get_service()
    store = ToolCallStore(service._turn_log_store.engine)
    page = store.page(
        record_id,
        bot_id=bot_id.strip().lower(),
        user_id=user_id.strip().lower(),
        offset=offset,
        limit=limit,
    )
    if page is None:
        raise HTTPException(status_code=404, detail="Tool result not found")
    return {
        "record_id": page.record_id,
        "content_type": page.content_type,
        "offset": page.offset,
        "content": page.content,
        "total_chars": page.total_chars,
        "total_bytes": page.total_bytes,
        "sha256": page.sha256,
        "complete": page.complete,
        "next_offset": page.next_offset,
    }


@router.get("/v1/tool-calls/{record_id}/result/raw", tags=["Debug"])
def download_tool_call_result(
    record_id: int,
    request: Request,
    bot_id: str = Query(...),
    user_id: str = Query(...),
):
    service = get_service()
    store = ToolCallStore(service._turn_log_store.engine)
    range_header = request.headers.get("range")
    try:
        blob = store.raw_range(
            record_id,
            bot_id=bot_id.strip().lower(),
            user_id=user_id.strip().lower(),
            range_header=range_header,
        )
    except ValueError:
        # Malformed / unsatisfiable Range header.
        raise HTTPException(status_code=416, detail="Requested Range Not Satisfiable")
    if blob is None:
        raise HTTPException(status_code=404, detail="Tool result not found")
    media_type = (
        "application/json"
        if blob.content_type == "application/x-tool-blocks+json"
        else "text/plain"
    )
    extension = "json" if media_type == "application/json" else "txt"
    headers = {
        "Content-Disposition": f'attachment; filename="tool-result-{record_id}.{extension}"',
        "X-Content-Type-Options": "nosniff",
        "X-Tool-Result-SHA256": blob.sha256,
        "Accept-Ranges": "bytes",
    }
    status_code = 200
    if blob.partial:
        headers["Content-Range"] = f"bytes {blob.start}-{blob.end}/{blob.total_bytes}"
        status_code = 206
    return Response(
        content=blob.data,
        media_type=media_type,
        status_code=status_code,
        headers=headers,
    )


# ---------------------------------------------------------------------------
# TASK-661: per-turn changed files
# ---------------------------------------------------------------------------


class CommitChangedFilesRequest(BaseModel):
    session_id: str | None = None
    bot_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    turn_ids: list[str] = Field(min_length=1)


@router.get("/v1/turn-changed-files", tags=["Debug"])
def get_turn_changed_files(
    message_id: str | None = Query(None, description="Single trigger message ID"),
    message_ids: list[str] | None = Query(None, description="Trigger message IDs (repeat or CSV)"),
    turn_id: str | None = Query(None, description="Resolve a single turn directly"),
    limited: LimitedTo = None,
):
    """Changed-file summaries keyed by trigger message ID for history hydration.

    Mirrors ``/v1/tool-calls``: the chat UI keys per-turn changed files by the
    user message that triggered the turn, so live-stream and hard-refresh render
    the identical summary shape.
    """
    service = get_service()
    store = service._turn_log_store
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")
    if turn_id:
        return {"by_message": {}, "turn": store.changed_files_summary(turn_id, user_id=limited)}
    target_ids = parse_message_filters(message_id, message_ids)
    by_message = (store.changed_files_summaries_for_triggers(list(target_ids), user_id=limited)
                  if target_ids else {})
    return {"by_message": by_message}


@router.get("/v1/turn-changed-files/uncommitted", tags=["History"])
def get_uncommitted_changed_files(
    bot_id: str = Query(...),
    user_id: str = Query(...),
    session_id: str | None = Query(None),
    anchor_turn_id: str | None = Query(None),
):
    """Aggregate unacknowledged changed files inside one canonical session.

    ``as_of`` orders this read against ``changed_files_changed`` events
    (TASK-3207): clients keep whichever is newer.
    """
    from ..changed_files.events import now_ms, remember_read

    store = get_turn_log_store()
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")
    as_of = now_ms()
    resolved, summary, other_summary = store.uncommitted_changed_files_summaries(
        session_id=session_id,
        anchor_turn_id=anchor_turn_id,
        bot_id=bot_id.strip().lower(),
        user_id=user_id.strip().lower(),
    )
    if session_id and not resolved:
        raise HTTPException(status_code=404, detail="Conversation not found")
    for scope in (summary, other_summary):
        scope.update(bot_id=bot_id.strip().lower(), user_id=user_id.strip().lower())
    remember_read(bot_id.strip().lower(), user_id.strip().lower(), resolved, summary)
    return {
        "session_id": resolved,
        "summary": summary,
        "other_summary": other_summary,
        "as_of": as_of,
    }


async def _publish_changed_files(bot_id: str, user_id: str, session_id: str | None) -> None:
    """TASK-3207: every open window of this conversation gets the new rows."""
    from ..changed_files.events import after_write

    after_write(bot_id, user_id, session_id)


@router.post("/v1/turn-changed-files/commit-requested", tags=["History"])
def mark_changed_files_commit_requested(payload: CommitChangedFilesRequest, background: BackgroundTasks):
    """Advance the durable uncommitted boundary for selected conversation turns."""
    store = get_turn_log_store()
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")
    resolved, marked = store.mark_changed_files_commit_requested(
        session_id=payload.session_id,
        bot_id=payload.bot_id.strip().lower(),
        user_id=payload.user_id.strip().lower(),
        turn_ids=payload.turn_ids,
    )
    if payload.session_id and not resolved:
        raise HTTPException(status_code=404, detail="Conversation not found")
    background.add_task(_publish_changed_files, payload.bot_id.strip().lower(),
                        payload.user_id.strip().lower(), resolved)
    return {"session_id": resolved, "marked_files": marked}


class ChangedFileDecisionTarget(BaseModel):
    turn_id: str = Field(min_length=1)
    repo_key: str = Field(min_length=1)
    path: str = Field(min_length=1)
    snapshot_version: str = Field(pattern=r"^[0-9a-f]{64}$")


class ChangedFileDecisionRequest(BaseModel):
    session_id: str | None = None
    bot_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    files: list[ChangedFileDecisionTarget] = Field(min_length=1, max_length=2000)
    ignored: bool


@router.post("/v1/turn-changed-files/decision", tags=["History"])
def set_changed_file_decision(payload: ChangedFileDecisionRequest, background: BackgroundTasks):
    from ..changed_files.decisions import ChangedFileDecisionConflict, ChangedFileDecisionsStore

    engine = get_turn_log_store().engine
    if engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")
    store = ChangedFileDecisionsStore(engine)
    try:
        resolved, marked = store.set_decision(
            session_id=payload.session_id, bot_id=payload.bot_id.strip().lower(),
            user_id=payload.user_id.strip().lower(), ignored=payload.ignored,
            files=[file.model_dump() for file in payload.files],
        )
    except ChangedFileDecisionConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not resolved:
        raise HTTPException(status_code=404, detail="Conversation not found")
    background.add_task(_publish_changed_files, payload.bot_id.strip().lower(),
                        payload.user_id.strip().lower(), resolved)
    return {"session_id": resolved, "marked_files": marked}


@router.get("/v1/turn-changed-files/{turn_id}/content", tags=["Debug"])
def get_turn_changed_file_content(
    turn_id: str,
    repo_key: str = Query(..., description="Workspace identity of the changed file"),
    path: str = Query(..., description="Repo-relative path of the changed file"),
    limited: LimitedTo = None,
):
    """Persisted before/after bytes for one changed file, as they existed for
    this turn. Returns the FileDiffContent shape the shared viewer consumes.

    This is deliberately NOT the live repos diff endpoint — it serves the bytes
    frozen at turn time, which stay correct after the worktree changes again.
    """
    service = get_service()
    store = service._turn_log_store
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Turn logs DB unavailable")
    if limited is not None and (turn := store.get_turn(turn_id)) is not None:
        current_view().require(turn.bot_id, "Changed file not found for turn")
    resolved = store.changed_file_content(turn_id=turn_id, repo_key=repo_key, path=path, user_id=limited)
    if resolved is None:
        raise HTTPException(status_code=404, detail="Changed file not found for turn")
    before, after = resolved
    if before.missing or after.missing:
        raise HTTPException(status_code=404, detail="The saved copy of this file is no longer available")
    binary = before.binary or after.binary
    return {
        "oldText": before.text,
        "newText": after.text,
        "binary": binary,
        "truncated": before.truncated or after.truncated,
    }
