"""Durable inter-bot delivery enqueue and inspection API."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from ...bot_types import accepts_delivery
from ...bots import BotManager
from ...default_user import default_user_id
from ...delivery.query import parse_statuses
from ...delivery.retry import DeliveryRetryConflict, retry_failed_delivery
from ...delivery.send import (  # noqa: F401  (re-exported for importers and tests)
    PRIVILEGED_FIELDS,
    BatchDeliveryCreate,
    DeliveryCreate,
    DeliverySender,
    _format_delivery_message,
    _gate_disposition,
    _target_context_window,
)
from ...message_authorship import AuthorReference
from ...request_identity import AdmissionUnavailable, IdentityConflict, InvalidIdentity
from ..dependencies import get_service
from .bot_visibility import current_view
from ..delivery_reply import DeliveryReplyMismatch, resolve_delivery_reply
from ..delivery_wait_reason import annotate_rows
from ..held_messages import held_messages
from ...delivery.held import is_held_message
from ..inter_bot_reply_view import ReplyViewMismatch, inter_bot_reply_view
from ...statuses import DELIVERY_PENDING

router = APIRouter()

# TASK-4018: BawtHub's proxy fills this with the signed-in user, so a browser
# reaches only that person's rows. Trusted service callers leave it out.
OwnerUser = Annotated[str | None, Query(min_length=1, description="Only this person's deliveries")]


def _dispatcher():
    dispatcher = get_service().dispatcher
    if dispatcher.store.engine is None:
        raise HTTPException(status_code=503, detail="Inter-bot delivery service unavailable")
    return dispatcher


def _sender() -> DeliverySender:
    return DeliverySender(lambda: get_service(), dispatcher=_dispatcher)


def _respond(status_code: int, result: dict):
    if status_code != 202:
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=status_code, content=result)
    return result


@router.post("/v1/inter-bot-deliveries", tags=["Inter-Bot Deliveries"], status_code=202)
async def create_delivery(body: DeliveryCreate, request: Request = None):  # type: ignore[assignment]
    """Persist a callback and dispatch it through the target's next idle turn.

    Service callers (BawtHub task dispatch) may also pin the trigger UUID, the
    target thread and memory retrieval. Those privileged fields are refused
    with 403 ``privileged_field`` on a request carrying a bot turn capability.
    That stops tool-level injection, not a direct call by a client that holds an
    API key.
    """
    return _respond(*await _sender().admit(body, request))


@router.post("/v1/inter-bot-deliveries/batch", tags=["Inter-Bot Deliveries"], status_code=202)
async def create_delivery_batch(body: BatchDeliveryCreate, request: Request = None):  # type: ignore[assignment]
    """Fan one message out to a target selector (TASK-1431).

    ``targets`` is ``{"bots": [...]}`` (or a bare list), ``{"all_agents": true}``,
    ``{"backends": [...]}`` or ``{"tags": [...]}``. Private and inactive bots
    never come out of a selector. Returns ``{batch_id, mode, dispatched,
    deliveries, refused}``; a bot sender needs an ``idempotency_key`` and may
    start at most 3 batches per 10 minutes.
    """
    return _respond(*await _sender().submit(body, request))


# Registered above /{delivery_id}, or "queues" would match as an id.
@router.get("/v1/inter-bot-deliveries/queues", tags=["Inter-Bot Deliveries"])
def delivery_queue_view(user_id: OwnerUser = None):
    """Per-agent-bot queue snapshot: waiting, in flight, open turn, failures.

    ``user_id`` blanks the preview of a message in someone else's chat.
    """
    from ...delivery.queue_view import delivery_queues

    store = _dispatcher().store
    return delivery_queues(store.engine, user_id=user_id, default_user=default_user_id(store.config))


@router.get("/v1/inter-bot-deliveries/{delivery_id}", tags=["Inter-Bot Deliveries"])
def get_delivery(delivery_id: str, user_id: OwnerUser = None):
    record = _dispatcher().store.get(delivery_id, user_id=user_id)
    if record is None or "prompt_schedule" in (record.metadata or {}):
        raise HTTPException(status_code=404, detail="Delivery not found")
    view = record.to_api()
    _resolve_user_attachments([view])
    return view


@router.get("/v1/inter-bot-deliveries/{delivery_id}/reply", tags=["Inter-Bot Deliveries"])
def get_delivery_reply(
    delivery_id: str,
    bot_id: str = Query(..., min_length=1),
    user_id: str = Query(..., min_length=1),
    user_message_id: str = Query(..., min_length=1),
):
    """Read the exact queued turn's final text, never an unverified ACK."""
    dispatcher = _dispatcher()
    try:
        reply = resolve_delivery_reply(
            dispatcher.store, get_service()._turn_log_store, delivery_id,
            bot_id=bot_id, user_id=user_id, user_message_id=user_message_id,
        )
    except DeliveryReplyMismatch as exc:
        raise HTTPException(status_code=404, detail="Delivery not found") from exc
    if reply is None:
        raise HTTPException(status_code=404, detail="Delivery not found")
    return reply


@router.get("/v1/inter-bot-deliveries/{delivery_id}/answer", tags=["Inter-Bot Deliveries"])
def get_inter_bot_answer(
    delivery_id: str,
    sender_bot_id: str = Query(..., min_length=1),
    user_id: str = Query(..., min_length=1),
):
    """Show a sender the exact, persisted reply to its own dedicated turn."""
    dispatcher = _dispatcher()
    record = dispatcher.store.get(delivery_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Delivery not found")
    payload = dispatcher.store.payload(delivery_id) or {}
    service = get_service()
    if payload.get("user") != user_id or record.sender_bot_id != sender_bot_id:
        raise HTTPException(status_code=404, detail="Delivery not found")
    answer_record = record
    if record.status == "FAILED":
        # A manual Retry (TASK-1111) or a restart retry (TASK-1231B) is a
        # distinct, idempotent delivery with no send tool call in the origin
        # thread. Keep the original card as its single anchor and follow only
        # the verified retry child.
        from ...delivery.retry import verified_retry_child

        child = verified_retry_child(dispatcher.store, record)
        if child is not None and (dispatcher.store.payload(child.id) or {}).get("user") == user_id:
            answer_record = child
    try:
        view = inter_bot_reply_view(
            answer_record, sender_bot_id=sender_bot_id, user_id=user_id,
            turns=service._turn_log_store,
            memory_client=service.get_memory_client(answer_record.target_bot_id, user_id),
        )
        if answer_record is not record:
            view["retry_delivery_id"] = answer_record.id
            view["delivery_id"] = record.id  # preserve the origin tool-call identity
        return view
    except ReplyViewMismatch as exc:
        raise HTTPException(status_code=404, detail="Delivery not found") from exc


@router.get("/v1/inter-bot-deliveries", tags=["Inter-Bot Deliveries"])
def list_deliveries(
    sender_bot_id: str | None = None,
    target_bot_id: str | None = None,
    bot_id: str | None = Query(None, description="Sender OR target"),
    status: str | None = Query(None, description="One status or comma-separated list"),
    active_only: bool = Query(False, description="Only QUEUED, STEERING, DISPATCHING"),
    idempotency_key: str | None = Query(None, max_length=256),
    task_id: str | None = Query(None, max_length=128),
    since: datetime | None = Query(None, description="Only rows created at/after this ISO time"),
    user_id: OwnerUser = None,
    include_chat: bool = Query(True, description="Include users' chat queue rows and self-addressed rows"),
    include_held: bool = Query(
        False, description="Add held_message (and wait_reason) to waiting bot and system messages, scheduled ones included"),
    view: Literal["full", "compact"] = "full",
    limit: int = Query(50, ge=1, le=200),
):
    if active_only and status:
        raise HTTPException(status_code=422, detail="Use either active_only or status, not both")
    try:
        statuses = tuple(DELIVERY_PENDING) if active_only else parse_statuses(status)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    rows = _dispatcher().store.list(
        sender_bot_id=sender_bot_id,
        target_bot_id=target_bot_id,
        bot_id=bot_id,
        status=statuses,
        idempotency_key=idempotency_key,
        task_id=task_id,
        since=since,
        limit=limit,
        user_id=user_id,
        exclude_prompt_origin=not include_held,
        exclude_user_chat=not include_chat,
    )
    project = (lambda row: row.to_compact()) if view == "compact" else (lambda row: row.to_api())
    engine = _dispatcher().store.engine
    views = annotate_rows(engine, rows, [project(row) for row in rows], held=include_held)
    if include_held:
        held = held_messages(engine, rows, default_user=get_service().config.DEFAULT_USER)
        for view_row in views:
            if view_row["delivery_id"] in held:
                view_row["held_message"] = held[view_row["delivery_id"]]
    _resolve_user_attachments(views)
    return {"deliveries": views, "total": len(rows)}


def _refuse_hidden(record) -> None:
    """A message from or to a bot this person can't see is one they never sent."""
    view = current_view()
    if not view.limited:
        return
    view.require(record.target_bot_id, "Delivery not found")
    # What a person sends themselves has no sender bot, only a placeholder name (TASK-5006).
    own = record.author == AuthorReference.user(view.person)
    if not own or view.is_private(record.sender_bot_id):
        view.require(record.sender_bot_id, "Delivery not found")


def _resolve_user_attachments(views: list[dict]) -> None:
    """TASK-3660: a held send's images render in its restored row. Best effort."""
    held = [view for view in views if view.get("user_attachments")]
    if not held:
        return
    from ..attachments.shown import shown_attachments

    for view, shown in zip(held, shown_attachments(*(view["user_attachments"] for view in held))):
        view["user_attachments"] = shown


@router.post("/v1/inter-bot-deliveries/{delivery_id}/retry", tags=["Inter-Bot Deliveries"], status_code=202)
async def retry_delivery(delivery_id: str, user_id: OwnerUser = None):
    """Explicitly resend one failed callback through the durable dispatcher."""
    dispatcher = _dispatcher()
    original = await asyncio.to_thread(dispatcher.store.get, delivery_id, user_id=user_id)
    if original is None or any(key in original.metadata for key in (
        "prompt_schedule", "ordinary_chat", "maintenance_user_queue",
    )) or original.message_kind == "CONTEXT_MAINTENANCE":
        raise HTTPException(status_code=404, detail="Delivery not found")
    await asyncio.to_thread(_refuse_hidden, original)
    target = BotManager(get_service().config).get_bot(original.target_bot_id)
    if target is None or not accepts_delivery(target):
        raise HTTPException(status_code=409, detail="Target bot cannot accept durable delivery")
    try:
        retried = await asyncio.to_thread(retry_failed_delivery, dispatcher.store, delivery_id)
    except DeliveryRetryConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (IdentityConflict, InvalidIdentity, AdmissionUnavailable) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    if retried is None:
        raise HTTPException(status_code=404, detail="Delivery not found")
    record, duplicate = retried
    if not duplicate:
        await dispatcher._emit(record)
    dispatcher.wake(record.target_bot_id)
    return {**record.to_api(duplicate=duplicate), "retry_of_delivery_id": delivery_id}


class SendNowRequest(BaseModel):
    user_id: str


@router.post("/v1/inter-bot-deliveries/{delivery_id}/send-now", tags=["Inter-Bot Deliveries"])
async def send_now_delivery(delivery_id: str, body: SendNowRequest):
    """Send a message waiting in ``user_id``'s chat without waiting its turn.

    Any of them may join the reply running now (TASK-3718, TASK-4824), and
    passes the user's live call, starting a turn if the bot is idle. Only a
    QUEUED ordinary-chat row ``user_id`` authored also passes a live gate
    (TASK-1749): a busy bot takes it as a ``now`` steer; an idle bot starts a turn the gate
    rosters, so a pending restart waits for it.
    """

    from ...delivery.gate_steer_escalation import stamp_send_now

    dispatcher = _dispatcher()
    if (held := await asyncio.to_thread(dispatcher.store.get, delivery_id)) is not None:
        await asyncio.to_thread(_refuse_hidden, held)
    result = await asyncio.to_thread(stamp_send_now, dispatcher.store.engine, delivery_id, body.user_id,
                                     steer_turn_end_wait=True,
                                     default_user=await asyncio.to_thread(default_user_id))
    dispatcher.wake(result["bot_id"])
    return result


@router.post("/v1/inter-bot-deliveries/{delivery_id}/cancel", tags=["Inter-Bot Deliveries"])
async def cancel_delivery(delivery_id: str, user_id: OwnerUser = None, notify: bool = True):
    """Cancel a queued delivery; ``notify=false`` sends its sender no cancellation notice."""
    dispatcher = _dispatcher()
    before = await asyncio.to_thread(dispatcher.store.get, delivery_id, user_id=user_id)
    # Prompt receipts belong exclusively to the owner-scoped scheduling API.
    # MCP inter-bot tools call this route too; never pass them to store.cancel.
    # The one exception is a run the signed-in owner sees waiting in the chat
    # (TASK-4824): the scheduler records it as cancelled from the row.
    if before is None or ("prompt_schedule" in (before.metadata or {}) and not (
            user_id and is_held_message(before)
            and before.metadata["prompt_schedule"].get("owner_user_id") == user_id)):
        raise HTTPException(status_code=404, detail="Delivery not found")
    await asyncio.to_thread(_refuse_hidden, before)
    record = await asyncio.to_thread(dispatcher.store.cancel, delivery_id, notify=notify)
    if record is None or record.status != "CANCELLED":
        raise HTTPException(status_code=409, detail=f"Delivery in state {before.status} cannot be cancelled")
    await dispatcher._emit(record)
    view = record.to_api()
    await asyncio.to_thread(_resolve_user_attachments, [view])
    return view
