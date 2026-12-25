"""OpenAI-compatible chat completion route."""

import asyncio
import json
import time
from copy import copy
from typing import TYPE_CHECKING, Any, Literal

from agent_bridge.steer_contract import (
    MAX_STEER_IMAGES,
    STEER_CAPABILITY_REFUSALS,
    STEER_IMAGES_UNSUPPORTED,
    STEER_RUN_FINISHING,
)
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, model_validator

from ...default_user import default_user_id, request_user_id
from ...message_authorship import AuthorReference
from ...request_identity import AdmissionUnavailable, IdentityConflict, InvalidIdentity
from ..dependencies import get_service
from ...delivery.gate_steer_escalation import SendNow
from ..logging import get_service_logger, request_summary
from ..http_errors import internal_error
from ..schemas import ChatCompletionRequest
from .service_auth import LimitedTo
from ...prompt_text import prompt_text
from ...user_time_zone import save_user_time_zone
from ...statuses import TURN_RUNNING

if TYPE_CHECKING:
    from ...delivery.control_lane import DeliveryControlGrant

router = APIRouter()
log = get_service_logger(__name__)
_DISMISSED_QUESTION_RESULT = "[Question dismissed by user.]"


async def _dismiss_live_question_for_message(service: Any, turn_id: str, bot_id: str, user_id: str) -> bool:
    """Release a live question form held on ``turn_id`` (TASK-3516).

    A steer queues at the next tool boundary, which never comes while the
    AskUserQuestion call waits for its answer. Dismissing the form lets the
    run continue and deliver the user's message at once.
    """
    pq_store = getattr(service, "_pending_question_store", None)
    if pq_store is None:
        return False
    try:
        row = await asyncio.to_thread(pq_store.get_by_turn, turn_id)
        if row is None or row.status != "awaiting_live" or not row.session_key:
            return False
        if not await asyncio.to_thread(pq_store.dismiss_live, row.tool_use_id):
            return False
    except Exception:
        # The bridge already took the steer, so it must not be reported as failed.
        log.exception("Could not check turn %s for an open question; its answer or timeout frees it", turn_id)
        return False
    from ...agent_backends.agent_bridge import get_agent_subscriber
    sub = get_agent_subscriber()
    if sub is None:
        return False
    try:
        await sub.send_tool_result(
            row.session_key, row.tool_use_id, prompt_text("chat.question_superseded"), backend="claude-code",
        )
        await sub.publish_user_event(bot_id, user_id, json.dumps({
            "_type": "question_answered", "bot_id": bot_id, "user_id": user_id,
            "question_id": row.tool_use_id, "turn_id": row.turn_id, "answer": "", "ts": time.time(),
        }))
    except Exception:
        log.exception("Superseding live question %s failed", row.tool_use_id)
        return False
    log.info("Live question %s dismissed by a new user message on turn %s", row.tool_use_id, turn_id)
    return True


def _internal_inter_bot_sender(http_request: Request) -> str | None:
    sender = (http_request.headers.get("X-LLM-Bawt-Inter-Bot-Sender") or "").strip()
    if not sender:
        return None
    client_host = http_request.client.host if http_request.client else ""
    if client_host not in {"127.0.0.1", "::1"}:
        raise HTTPException(
            status_code=403,
            detail="internal inter-bot sender requires loopback",
        )
    return sender


class ChatAbortRequest(BaseModel):
    """Request to abort an in-flight turn."""
    turn_id: str = Field(..., description="Turn log ID to abort")
    source: Literal["unknown", "chat_stop", "bot_list_stop"] = "unknown"
    # Optional, audit-only description of the press (TASK-2681). Loosely typed
    # on purpose: turn_abort.stop_provenance cleans it, and a malformed value
    # must never turn a Stop into a 422.
    provenance: Any = None


class ChatAbortResponse(BaseModel):
    ok: bool
    detail: str | None = None
    turn_id: str | None = None
    # A user Stop's queue hold (TASK-1327): {gate_id, expires_at, queued_count}.
    queue_hold: dict | None = None


@router.post("/v1/chat/abort", tags=["OpenAI Compatible"])
async def chat_abort(
    request: ChatAbortRequest, http_request: Request, limited: LimitedTo = None,
) -> ChatAbortResponse:
    """Persist cancellation before requesting teardown of the exact bridge run."""
    service = get_service()
    store = service._turn_log_store
    turn = await asyncio.to_thread(store.get_turn, request.turn_id)
    if not turn:
        raise HTTPException(status_code=404, detail="Turn not found")
    if limited is not None and turn.user_id != limited:
        raise HTTPException(status_code=403, detail="Only the person who started this reply or an admin can stop it")

    from ..turn_abort import abort_turn, stop_provenance

    detail = await abort_turn(
        service, turn, source=request.source,
        peer=http_request.client.host if http_request.client else None,
        provenance=stop_provenance(request.provenance),
    )
    side = getattr(turn, "lane", "main") == "side"  # a side Stop never holds the queue
    return ChatAbortResponse(
        ok=True, detail=detail, turn_id=turn.id,
        queue_hold=None if side else await _queue_hold_summary(store.engine, turn.bot_id, request.source),
    )


async def _queue_hold_summary(engine, bot_id: str | None, source: str) -> dict | None:
    from ...delivery.user_stop_hold import USER_STOP_SOURCES, snapshot

    if source not in USER_STOP_SOURCES or not bot_id:
        return None
    try:
        hold = await asyncio.to_thread(snapshot, engine, bot_id)
    except Exception:  # the Stop already happened; the strip rehydrates from GET
        log.exception("Queue hold snapshot failed for %s", bot_id)
        return None
    return hold.summary() if hold is not None else None


class ChatSteerRequest(BaseModel):
    """Redirect an in-flight Claude agent turn without creating another turn."""

    turn_id: str = Field(..., description="Active llm-bawt turn log ID")
    # TASK-3406: may be empty when images ride the steer (an image-only send).
    message: str = Field("", description="User correction/instruction")
    message_id: str = Field(..., description="Frontend-generated user message UUID")
    content_offset: int | None = Field(None, ge=0, description="Assistant characters visible when steering")
    bot_id: str = Field(..., description="Bot slug owning the active turn")
    user_id: str = Field(default_factory=default_user_id, description="User namespace owning the turn")
    session_id: str | None = Field(None, description="Explicit durable conversation; must match the target turn")
    allow_queue: bool = Field(True, description="Allow maintenance to queue a separate turn; false for same-turn recovery")
    priority: Literal["now", "next"] = Field(
        "next", description="Queue until the next model call without interrupting running tools"
    )
    attachment_ids: list[str] | None = Field(
        None,
        max_length=MAX_STEER_IMAGES,
        description="TASK-774: uploaded media asset IDs (images) that ride this steer",
    )

    @model_validator(mode="after")
    def _text_or_images(self) -> "ChatSteerRequest":
        if not self.message.strip() and not self.attachment_ids:
            raise ValueError("message or attachment_ids is required")
        return self


# Steer errors that are a definite answer about the run, never a transport fault.
STEER_DEFINITE_409 = STEER_CAPABILITY_REFUSALS | {"no_active_run", "active_run_mismatch", STEER_RUN_FINISHING}


def _run_steer_caps(service, turn) -> tuple[str, frozenset[str]]:
    """``(backend, steer capabilities)`` of the turn's bound run (TASK-1243).

    The bot's current backend is read only for a row that never recorded one.
    """
    from ...steer_capabilities import turn_steer_caps

    bot_backend = ""
    if not (getattr(turn, "agent_backend", None) or "").strip():
        from ...bots import BotManager

        bot = BotManager(service.config).get_bot(turn.bot_id)
        bot_backend = getattr(bot, "agent_backend", None) or ""
    return turn_steer_caps(turn, bot_backend=bot_backend)


class ChatSteerResponse(BaseModel):
    ok: bool
    detail: str
    turn_id: str
    message_id: str
    persisted: bool = False
    can_escalate: bool = False
    can_cancel: bool = False
    queued: bool = False
    delivery_id: str | None = None
    session_id: str | None = None  # authoritative durable target, not agent_session_key


def _persist_interrupt_anchor(
    service,
    *,
    bot_id: str,
    message_id: str,
    source_message_id: str,
    content_offset: int | None,
) -> bool:
    """Persist a steer source and any known text offset."""
    client = service.get_memory_client(bot_id)
    if client is None:
        return False
    return client.get_short_term_manager()._backend.set_interrupt_anchor(
        message_id, source_message_id, content_offset)


async def _resolve_steer_attachments(
    service, asset_ids: list[str], user_id: str,
) -> tuple[list[dict], list[dict], str]:
    """``(images, durable refs, agent manifest)`` for a steer's asset IDs.

    Same resolution and manifest as a normal agent send (TASK-774). Every ID
    must resolve to an image: a partial set is refused (422) rather than
    steering the model with fewer images than the sender attached.
    """
    from ...media import get_media_store
    from ...media.serializers import build_agent_image_manifest
    from ..stream_request_attachments import resolve_attachment_ids

    try:
        store = get_media_store()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Media store unavailable") from exc
    images, refs = await resolve_attachment_ids(asset_ids, store, log=log)
    if len(images) != len(asset_ids) or len(refs) != len(asset_ids):
        raise HTTPException(status_code=422, detail="steer_attachment_unresolved")
    config = getattr(service, "config", None)
    try:
        manifest = await asyncio.to_thread(
            build_agent_image_manifest, refs, store.db,
            origin=getattr(config, "AGENT_ORIGIN", "") or "",
            public_origin_override=getattr(config, "PUBLIC_ORIGIN", None),
        )
    except Exception as exc:
        log.warning("TASK-774: failed to build steer attachment manifest: %s", exc)
        manifest = ""
    return images, refs, manifest or ""


def _steer_framing(
    message: str, *, origin: str, priority: str, bot_id: str, user_id: str,
) -> dict[str, str]:
    """The registry-rendered ``chat.steer`` framing fields for this steer (TASK-1300).

    A ``system`` steer is already final registry text and goes verbatim. A
    ``next`` steer also carries its interruption item, which the bridge replays
    if "Interrupt now" later sweeps it.
    """
    if origin == "system":
        return {}
    from ...steer_prompts import interrupt_item, render_next, render_now

    item = interrupt_item(message, origin=origin, user_id=user_id)
    if priority == "next":
        return {"framed_message": render_next(message, bot_id=bot_id), "interrupt_item": item}
    return {"framed_message": render_now(item, bot_id=bot_id)}


async def steer_active_turn(
    service,
    request: ChatSteerRequest,
    *,
    steer_request_id: str | None = None,
    author: AuthorReference | None = None,
    wire_suffix: str | None = None,
    control: "DeliveryControlGrant | None" = None,
    send_now_delivery_id: str | None = None,
    content_delivery_id: str | None = None,
) -> ChatSteerResponse:
    """Shared steer implementation for public chat and durable inter-bot work.

    ``wire_suffix`` is internal-only, model-visible instruction text (the
    inter-bot reply-channel note). It is appended to what the bridge receives
    and never persisted or published: history and the timeline keep
    ``request.message``. The public steer route cannot set it.

    Under a live system gate every steer is refused with ``SteerGateRefused``
    before any bridge RPC (TASK-1233). ``control`` (a claimed control-lane
    delivery only, TASK-1431; the public route cannot set it) is admitted on
    its delivery claim and linking member, and then addresses only the pinned
    run: its request id, backend and session, never the bot's current ones.
    """
    if control is not None and not steer_request_id:
        raise HTTPException(status_code=409, detail="control steer requires a steer_request_id")
    # TASK-2819: durable steers reach this from the dispatcher loop.
    turn = await asyncio.to_thread(service._turn_log_store.get_turn, request.turn_id)
    if turn is None:
        raise HTTPException(status_code=404, detail="Turn not found")
    bot_id = request.bot_id.strip().lower()
    user_id = await request_user_id(None, request.user_id.strip().lower())
    if turn.bot_id != bot_id or (turn.user_id or "").lower() != user_id:
        raise HTTPException(status_code=409, detail="Turn ownership mismatch")
    if getattr(turn, "lane", "main") == "side":
        # TASK-3887: a side chat takes no mid-run input. A steer that Stop swept
        # is queued again as ordinary work, which only main runs.
        raise HTTPException(status_code=409, detail="side_busy")
    # Inter-bot steers pass their sender; a composer steer is the turn owner's.
    author = author or AuthorReference.user(user_id)
    from agent_bridge.maintenance import is_compact_command
    from ...delivery.steer_session import require_steer_session, revalidate_steer_target

    maintenance = not steer_request_id and (
        is_compact_command(getattr(turn, "user_prompt", None)) or is_compact_command(request.message)
    )
    if not maintenance and not steer_request_id and (
        turn.ended_at is not None or turn.status not in TURN_RUNNING
    ):
        raise HTTPException(status_code=409, detail="Turn is no longer active")
    turn = copy(turn)  # immutable comparison snapshot across awaited preparation
    asset_ids = [a.strip() for a in (request.attachment_ids or []) if isinstance(a, str) and a.strip()]
    if asset_ids and (maintenance or (steer_request_id and (author is None or author.entity_type != "user" or control))):
        # TASK-774: images ride only the user's own steer into a live run (the
        # composer, or their queued send, TASK-3718); a maintenance enqueue or
        # bot delivery would drop them. Definite, so the caller sends them as
        # the next turn.
        raise HTTPException(status_code=409, detail=STEER_IMAGES_UNSUPPORTED)
    if maintenance:
        if not request.allow_queue:
            # Exact recovery must never become a separately queued turn.
            # Ordinary composer messages retain maintenance queue behavior.
            raise HTTPException(status_code=409, detail="maintenance_requires_separate_turn")
        from ..maintenance_queue import MaintenanceQueue
        await asyncio.to_thread(require_steer_session, service, request, turn, composer=True)
        return ChatSteerResponse(**await MaintenanceQueue(service).enqueue_user(request, turn))
    # A maintenance-time message above is an enqueue and asks the gate there.
    from ...delivery.system_gate_admission import check_steer
    engine = getattr(service._turn_log_store, "engine", None)
    target = None
    if control is not None:
        target = await asyncio.to_thread(check_steer, engine, bot_id, turn_id=turn.id, grant=control)
        session_key, backend_name = target.session_key, (target.backend or "").strip()
        caps = target.steer_caps
    else:
        forced = {"send_now": send_now_delivery_id} if send_now_delivery_id else {}
        # TASK-2853: the user's own composer steer passes an ops quiesce.
        user_steer = not steer_request_id and not send_now_delivery_id and author.entity_type == "user"
        await asyncio.to_thread(check_steer, engine, bot_id, turn_id=turn.id, user_steer=user_steer, **forced)
        session_key, backend_name, caps = turn.agent_session_key, None, None
    if not session_key:
        # A deterministic delivery retry may inspect the original target after it
        # ended. If the run never registered a bridge session, no steer RPC could
        # possibly have been submitted; report a definitive rejection so the
        # dispatcher can clear stale steer intent and choose one safe fallback.
        if steer_request_id and turn.ended_at is not None:
            raise HTTPException(status_code=409, detail="no_active_run")
        if steer_request_id is None and request.allow_queue and not getattr(turn, "agent_request_id", None):
            # TASK-3940: the user's own send to a turn still starting. Nothing
            # was dispatched, so ordinary admission takes it.
            raise HTTPException(status_code=409, detail="no_active_run")
        raise HTTPException(status_code=409, detail="Active bridge run is not ready")

    from ...agent_backends.agent_bridge import get_agent_subscriber
    from ...steer_capabilities import CANCEL_QUEUED, ESCALATE, IMAGES, steer_refusal
    # TASK-1243: the run's own pinned capabilities, never the bot's current backend.
    if caps is None:
        backend_name, caps = await asyncio.to_thread(_run_steer_caps, service, turn)
    request.priority = SendNow.priority() if send_now_delivery_id else request.priority  # TASK-1749
    refusal = steer_refusal(caps, request.priority)
    if refusal is None and asset_ids:
        refusal = steer_refusal(caps, IMAGES) and STEER_IMAGES_UNSUPPORTED
    if refusal is not None:
        raise HTTPException(status_code=409, detail=refusal)

    message = request.message.strip()
    wire_message = f"{message}\n\n{wire_suffix}" if wire_suffix else message
    images: list[dict] = []
    attachment_refs: list[dict] | None = None
    if asset_ids:
        images, attachment_refs, manifest = await _resolve_steer_attachments(service, asset_ids, user_id)
        if manifest:
            # Outbound only, like a normal agent send's attachment manifest.
            wire_message = f"{wire_message}\n\n{manifest}" if wire_message else manifest
    origin = "user" if steer_request_id is None or send_now_delivery_id else "system" if control else "bot"
    # TASK-3806: a durable delivery of the user's own words (speech on a call).
    # Its row still settles it as ``bot``; the user keeps the typed controls.
    user_authored = origin == "bot" and author.entity_type == "user"
    framing_origin = "user" if user_authored else origin
    from ...steer_prompts import SteerPromptUnavailable
    try:
        framing = await asyncio.to_thread(
            _steer_framing, wire_message, origin=framing_origin, priority=request.priority,
            bot_id=bot_id, user_id=user_id,
        )
    except SteerPromptUnavailable as exc:
        # Never sent unframed: refuse before any bridge RPC.
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    subscriber = get_agent_subscriber()
    if subscriber is None:
        raise HTTPException(status_code=503, detail="Agent bridge unavailable")

    result: dict = {"ok": False, "error": "no_active_run"}
    # The bridge dedupes a steer on its request id and replays the first
    # result, so re-sending a caller-chosen id only re-reads that result. A
    # caller that names the id owns its retry (TASK-1251: the durable
    # dispatcher retries under a new steer generation). Composer steers pass
    # no id and keep their retry loop unchanged.
    attempts = 1 if steer_request_id else 8
    session_id = await asyncio.to_thread(
        require_steer_session, service, request, turn, composer=steer_request_id is None,
    )
    if steer_request_id is None:
        # A streaming row is visible before bind_agent_bridge pins its request.
        # Never send an untargeted composer RPC or mistake its first binding for
        # a replacement run on retry. Nothing was dispatched: normal admission
        # can reuse this message's identity and wait behind the starting turn.
        if not turn.agent_request_id:
            raise HTTPException(status_code=409, detail="no_active_run")
        # TASK-1412: a composer steer never passes the user's own queued send.
        from ..steer_order import QUEUED_SEND_AHEAD, queued_send_ahead
        if await asyncio.to_thread(
            queued_send_ahead, engine, bot_id=bot_id, user_id=user_id, session_id=session_id,
        ):
            raise HTTPException(status_code=409, detail=QUEUED_SEND_AHEAD)
    # TASK-3406: what the app needs to run this message as the next turn if
    # Stop sweeps it before the history write below commits.
    readmit = ({"content": message, "session_id": session_id, "attachment_ids": asset_ids}
               if origin == "user" and request.priority == "next" else None)
    try:
        for attempt in range(attempts):
            await asyncio.to_thread(
                revalidate_steer_target, service, request, turn, session_id,
                allow_ended=bool(steer_request_id),
            )
            outbound_message = wire_message
            outbound_framing = framing
            if content_delivery_id is not None:
                from ...content_provenance import ContentTurn
                from ..content_lineage import inherit_delivery

                content_note = await asyncio.to_thread(
                    inherit_delivery, service, content_delivery_id,
                    ContentTurn(turn.bot_id, turn.user_id, turn.id, turn.trigger_message_id),
                )
                if content_note:
                    outbound_message = f"{content_note}\n\n{wire_message}"
                    outbound_framing = await asyncio.to_thread(
                        _steer_framing, outbound_message, origin=framing_origin,
                        priority=request.priority, bot_id=bot_id, user_id=user_id,
                    )
            result = await subscriber.send_steer(
                session_key=session_key,
                message=outbound_message,
                message_id=request.message_id,
                backend=backend_name,
                target_request_id=target.request_id if target is not None else turn.agent_request_id,
                request_id=steer_request_id,
                priority=request.priority,
                origin=origin,
                **({"attachments": images} if images else {}),
                **({"readmit": readmit} if readmit else {}),
                **({"user_authored": True} if user_authored else {}),
                **outbound_framing,
            )
            if result.get("ok") or result.get("error") != "no_active_run":
                break
            if attempt < attempts - 1:
                await asyncio.sleep(0.25)
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    if not result.get("ok"):
        detail = str(result.get("error") or result.get("detail") or "steer failed")
        # TASK-1344: ``run_finishing`` is definite too; the run already gave its
        # final result, so callers send the message as a fresh turn.
        status = 409 if detail in STEER_DEFINITE_409 else 502
        raise HTTPException(status_code=status, detail=detail)

    if author.entity_type == "user":
        # Composer steers and the user's own durable deliveries alike.
        await _dismiss_live_question_for_message(service, turn.id, bot_id, user_id)

    from ..steer_persistence import SteerDestination, persist_accepted_input

    # Keep the pre-dispatch validated destination; never resolve it after RPC.
    persisted = await persist_accepted_input(
        service,
        destination=SteerDestination(
            bot_id=bot_id, user_id=user_id, turn_id=turn.id,
            source_message_id=turn.trigger_message_id, session_id=session_id,
        ),
        message_id=request.message_id, message=message, author=author,
        subscriber=subscriber, persist_anchor=_persist_interrupt_anchor,
        content_offset=request.content_offset, attachment_refs=attachment_refs,
    )

    return ChatSteerResponse(
        ok=True,
        detail="steered" if persisted else "steered_persistence_failed",
        turn_id=turn.id,
        message_id=request.message_id,
        persisted=persisted,
        session_id=session_id,
        can_escalate=bool(result.get("can_escalate")) and request.priority == "next" and ESCALATE in caps,
        can_cancel=bool(result.get("can_cancel")) and request.priority == "next" and CANCEL_QUEUED in caps,
    )


@router.post("/v1/chat/steer", tags=["Agent Backends"])
async def chat_steer(request: ChatSteerRequest) -> ChatSteerResponse:
    """Interrupt and redirect one active Claude SDK run in place.

    This is deliberately not another chat completion: the existing bridge
    subprocess, response stream, assistant bubble, and turn log remain active.
    """
    return await steer_active_turn(get_service(), request)


class ChatSteerEscalateRequest(BaseModel):
    turn_id: str
    message_id: str
    bot_id: str
    user_id: str = Field(default_factory=default_user_id)


@router.post("/v1/chat/steer/escalate", tags=["Agent Backends"])
async def chat_steer_escalate(request: ChatSteerEscalateRequest) -> dict:
    """Escalate a queued user message, only on its original active run.

    Escalation interrupts the running tool, so a live system gate refuses it
    like any steer (TASK-1233), except an ops quiesce, which the user's own
    escalation passes (TASK-2853). ``/steer/cancel`` only withdraws a queued
    steer and stays open.
    """
    service = get_service()
    turn = await asyncio.to_thread(service._turn_log_store.get_turn, request.turn_id)
    if turn is None:
        raise HTTPException(status_code=404, detail="Turn not found")
    if (turn.ended_at is not None or turn.status not in TURN_RUNNING
            or turn.bot_id != request.bot_id.strip().lower()
            or (turn.user_id or "").lower() != request.user_id.strip().lower()):
        raise HTTPException(status_code=409, detail="Turn is no longer active or ownership mismatch")
    from ...delivery.system_gate_admission import check_steer

    await asyncio.to_thread(
        check_steer, getattr(service._turn_log_store, "engine", None), turn.bot_id, turn_id=turn.id,
        user_steer=True,  # TASK-2853: the user's own escalation passes an ops quiesce
    )
    if not turn.agent_session_key or not turn.agent_request_id:
        raise HTTPException(status_code=409, detail="Active bridge run is not ready")
    from ...agent_backends.agent_bridge import get_agent_subscriber
    from ...steer_capabilities import ESCALATE, steer_refusal

    backend, caps = _run_steer_caps(service, turn)
    refusal = steer_refusal(caps, ESCALATE)
    if refusal is not None:
        raise HTTPException(status_code=409, detail=refusal)
    subscriber = get_agent_subscriber()
    if subscriber is None:
        raise HTTPException(status_code=503, detail="Agent bridge unavailable")
    from ...steer_prompts import SteerPromptUnavailable, render_interrupt_frame

    # TASK-1300: the bridge fills this frame with every command the sweep removes.
    try:
        interrupt_frame = await asyncio.to_thread(render_interrupt_frame, turn.bot_id)
    except SteerPromptUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        result = await subscriber.send_steer(
            session_key=turn.agent_session_key, message="", message_id=request.message_id,
            backend=backend, target_request_id=turn.agent_request_id,
            request_id=f"escalate_{request.turn_id}_{request.message_id}",
            origin="user", escalate=True, interrupt_frame=interrupt_frame,
        )
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    if not result.get("ok"):
        raise HTTPException(status_code=409, detail=str(result.get("error") or "escalation rejected"))
    return {"ok": True, "detail": result.get("detail", "escalated"), "message_id": request.message_id}


@router.post("/v1/chat/steer/cancel", tags=["Agent Backends"])
async def chat_steer_cancel(request: ChatSteerEscalateRequest) -> dict:
    """Withdraw one still-queued user steer; never interrupt active work."""
    service = get_service()
    turn = await asyncio.to_thread(service._turn_log_store.get_turn, request.turn_id)
    if turn is None:
        raise HTTPException(status_code=404, detail="Turn not found")
    if (turn.ended_at is not None or turn.status not in TURN_RUNNING
            or turn.bot_id != request.bot_id.strip().lower()
            or (turn.user_id or "").lower() != request.user_id.strip().lower()):
        raise HTTPException(status_code=409, detail="Turn is no longer active or ownership mismatch")
    if not turn.agent_session_key or not turn.agent_request_id:
        raise HTTPException(status_code=409, detail="Active bridge run is not ready")
    from ...agent_backends.agent_bridge import get_agent_subscriber
    from ...steer_capabilities import CANCEL_QUEUED, steer_refusal

    backend, caps = _run_steer_caps(service, turn)
    refusal = steer_refusal(caps, CANCEL_QUEUED)
    if refusal is not None:
        raise HTTPException(status_code=409, detail=refusal)
    subscriber = get_agent_subscriber()
    if subscriber is None:
        raise HTTPException(status_code=503, detail="Agent bridge unavailable")
    try:
        result = await subscriber.send_steer(
            session_key=turn.agent_session_key, message="", message_id=request.message_id,
            backend=backend, target_request_id=turn.agent_request_id,
            request_id=f"cancel_{request.turn_id}_{request.message_id}",
            origin="user", cancel=True,
        )
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    if not result.get("ok"):
        raise HTTPException(status_code=409, detail=str(result.get("error") or "cancellation rejected"))
    return {"ok": True, "detail": result.get("detail", "cancelled"), "message_id": request.message_id}


class ToolResultRequest(BaseModel):
    """Answer to a paused AskUserQuestion tool call.

    Routed through Redis (chat.tool_result action) to the claude-code bridge,
    which resolves the pending asyncio.Future keyed by tool_use_id.  The SDK
    turn resumes immediately on its own — this endpoint does not stream the
    continuation; the originating SSE connection (or its resume path) does.
    """
    bot_id: str = Field(..., description="Bot slug whose paused turn this answers")
    user_id: str = Field(default_factory=default_user_id, description="User id (scopes the routing key)")
    tool_use_id: str = Field(..., description="SDK tool_use id from the AWAIT_TOOL_RESULT event")
    result: str = Field(..., description="User's answer (label, free text, or JSON-encoded multi-pick)")


class ToolResultResponse(BaseModel):
    ok: bool
    detail: str | None = None


@router.post("/v1/chat/tool-result", tags=["Agent Backends"], deprecated=True)
def chat_tool_result(request: ToolResultRequest) -> ToolResultResponse:
    """DEPRECATED (TASK-269).  Use ``POST /v1/chat/questions/{id}/answer``.

    The blocking pause/resume model is gone: AskUserQuestion no longer holds
    the SDK turn open, so there is no Future to resolve.  Answers are now
    recorded canonically and delivered to the agent as a continuation turn.
    We still record the answer here so a stale client doesn't silently drop
    it, but the continuation must be dispatched via the new endpoint/flow.
    """
    service = get_service()
    pq_store = getattr(service, "_pending_question_store", None)
    if pq_store is not None and request.tool_use_id:
        try:
            pq_store.record_answer(
                tool_use_id=request.tool_use_id, answer=request.result,
            )
        except Exception:
            log.debug("deprecated tool-result record_answer failed", exc_info=True)
    raise HTTPException(
        status_code=410,
        detail=(
            "POST /v1/chat/tool-result is deprecated; the answer was recorded "
            "but use POST /v1/chat/questions/{question_id}/answer to deliver it "
            "as a continuation turn."
        ),
    )


class QuestionTimeoutRequest(BaseModel):
    session_key: str


@router.post("/v1/chat/questions/{question_id}/timeout", tags=["Agent Backends"])
def timeout_question(question_id: str, request: QuestionTimeoutRequest) -> dict:
    """CAS the live hold into durable deferral; report the answer if it won."""
    store = get_service()._pending_question_store
    row = store.get(question_id)
    if row is None or row.session_key != request.session_key:
        raise HTTPException(status_code=404, detail="Question not found for session")
    expired = store.expire_live(question_id)
    current = store.get(question_id)
    answered = current is not None and current.status == "answered"
    dismissed = current is not None and current.status == "skipped"
    return {
        "expired": expired or (current is not None and current.status == "awaiting"),
        # Native AskUserQuestion input; the bridge allows the tool with it.
        "answers": store.tool_answers(current) if answered else None,
        # Deny text for a dismissal (never an answer).
        "message": _DISMISSED_QUESTION_RESULT if dismissed else None,
        "dismissed": dismissed,
    }


# ---------------------------------------------------------------------------
# TASK-269 — canonical question/answer + continuation
# ---------------------------------------------------------------------------

class QuestionResponseItem(BaseModel):
    """One sub-question's answer in the canonical structured form."""
    question_id: str | None = Field(default=None, description="Sub-question id/header")
    selected: list[str] = Field(default_factory=list, description="Chosen option labels")
    other: str | None = Field(default=None, description="Free text for an 'Other' choice")


class QuestionAnswerRequest(BaseModel):
    """Answer to a deferred AskUserQuestion (TASK-269)."""
    bot_id: str = Field(..., description="Bot the continuation turn should run on")
    user_id: str = Field(default_factory=default_user_id, description="User id (scopes routing + events)")
    responses: list[QuestionResponseItem] | None = Field(
        default=None, description="Canonical structured answer, one entry per sub-question",
    )
    free_text: str | None = Field(default=None, description="Optional extra free text")
    # Pre-formatted flat answer; if given it wins over `responses` formatting.
    result: str | None = Field(default=None, description="Pre-formatted answer text")
    # Skip/dismiss: resolve the question WITHOUT sending anything back to the
    # agent.  Marks it "skipped" (leaves the awaiting set, never reappears on
    # reload) and returns an empty continuation_prompt so the client dispatches
    # no continuation turn.
    dismiss: bool = Field(default=False, description="Dismiss without answering")


class QuestionAnswerResponse(BaseModel):
    ok: bool
    detail: str | None = None
    question_id: str
    bot_id: str
    origin_harness: str = "claude"
    # The text the client should send as the continuation user message.
    continuation_prompt: str
    answer: str | None = None
    # The awaiting turn this answers — pass as parent_turn_id on the continuation.
    parent_turn_id: str | None = None
    already_answered: bool = False
    live: bool = False


def _format_continuation_prompt(
    question_args: dict | None,
    responses: list[QuestionResponseItem] | None,
    free_text: str | None,
    result: str | None,
) -> str:
    """Render a user's structured answer into a natural continuation message.

    The resumed agent reads this as a normal user message; the spike proved a
    clearly-framed answer ("My answer to your question: …") lets the model pick
    up coherently without any transcript surgery (same-bot resume).
    """
    if result and result.strip():
        return result.strip()
    # Terse + natural: this string is BOTH the agent's continuation input and
    # the user's visible chat bubble.  The agent already has the question in its
    # session (it asked it), so a concise "Header: pick" reads naturally in the
    # transcript and resumes coherently — no "My answer to your question:" frame.
    lines: list[str] = []
    for r in (responses or []):
        picked = ", ".join([s for s in (r.selected or []) if s])
        if r.other:
            picked = f"{picked}, {r.other}" if picked else r.other
        if not picked:
            continue
        header = (r.question_id or "").strip()
        lines.append(f"{header}: {picked}" if header else picked)
    body = "; ".join(lines)
    if free_text and free_text.strip():
        body = f"{body} — {free_text.strip()}" if body else free_text.strip()
    return body or "(no answer provided)"


def _question_turn_dead(service: Any, turn_id: str) -> bool:
    """TASK-3190: the asking turn ended without parking the question.

    A turn that ends with ``end_reason="question"`` deliberately leaves its
    question answerable as a continuation. Any other end (Stop, restart,
    orphan settlement, error) leaves the form expired: answering it must not
    be delivered into the dead SDK call or start a reply from nowhere.
    """
    store = getattr(service, "_turn_log_store", None)
    if store is None or not turn_id:
        return False
    turn = store.get_turn(turn_id)
    if turn is None:
        return False
    ended = turn.ended_at is not None or turn.status not in TURN_RUNNING
    return ended and getattr(turn, "end_reason", None) != "question"


def _expire_dead_questions(service: Any, pq_store: Any, rows: list) -> list:
    """Abandon open rows whose turn is dead; return the still-open rows."""
    open_rows = []
    for row in rows:
        if row.status in ("awaiting", "awaiting_live") and _question_turn_dead(service, row.turn_id):
            pq_store.abandon_for_turn(row.turn_id)
        else:
            open_rows.append(row)
    return open_rows


@router.post("/v1/chat/questions/{question_id}/answer", tags=["Agent Backends"])
async def answer_question(question_id: str, request: QuestionAnswerRequest) -> QuestionAnswerResponse:
    """Record the answer and atomically choose live delivery or continuation.

    A live CAS winner sends chat.tool_result to the held SDK turn. Once the
    timeout CAS wins, return the continuation prompt as before. Repeated
    answers are idempotent and never start a second continuation.
    """
    service = get_service()
    pq_store = getattr(service, "_pending_question_store", None)
    if pq_store is None:
        raise HTTPException(status_code=503, detail="Question store unavailable")

    row = await asyncio.to_thread(pq_store.get, question_id)
    if row is None:
        raise HTTPException(
            status_code=404, detail=f"No question recorded for id={question_id}",
        )
    if row.bot_id != request.bot_id or row.user_id != request.user_id:
        raise HTTPException(status_code=404, detail="Question not found for bot/user")

    async def _deliver_live(result: str, answers: dict[str, str] | None = None) -> None:
        """``answers`` → bridge allows the tool natively; otherwise ``result`` is deny text."""
        from ...agent_backends.agent_bridge import get_agent_subscriber
        sub = get_agent_subscriber()
        if sub is None or not row.session_key:
            raise HTTPException(status_code=503, detail="Question bridge unavailable")
        from ...sessions.private_prompts import turn_is_private
        await sub.send_tool_result(
            row.session_key, question_id, result, backend="claude-code", answers=answers,
            private=await asyncio.to_thread(turn_is_private, pq_store.engine, row.turn_id),
        )

    try:
        question_args = json.loads(row.arguments_json) if row.arguments_json else {}
    except Exception:
        question_args = {}

    async def _fanout_resolved(answer_text: str) -> None:
        """Fan out a question_answered event so every open tab clears its
        picker (used by both the answer and the dismiss paths)."""
        try:
            from ...agent_backends.agent_bridge import get_agent_subscriber
            sub = get_agent_subscriber()
            if sub is not None:
                await sub.publish_user_event(
                    request.bot_id, request.user_id, json.dumps({
                        "_type": "question_answered",
                        "bot_id": request.bot_id,
                        "user_id": request.user_id,
                        "question_id": question_id,
                        "turn_id": row.turn_id,
                        "answer": answer_text,
                        "ts": time.time(),
                    }, ensure_ascii=False, default=str),
                )
        except Exception:
            log.debug("failed to publish question_answered for id=%s", question_id, exc_info=True)

    if not await asyncio.to_thread(_expire_dead_questions, service, pq_store, [row]):
        # TASK-3190: say expired instead of silently eating the reply.
        await _fanout_resolved("")
        raise HTTPException(status_code=409, detail="Question expired: its turn ended")

    already = row.status == "answered"
    if already:
        return QuestionAnswerResponse(
            ok=True, detail="already_answered", question_id=question_id,
            bot_id=row.bot_id, origin_harness=getattr(row, "origin_harness", "claude"),
            continuation_prompt="", answer=row.answer,
            parent_turn_id=row.turn_id, already_answered=True,
        )

    if request.dismiss:
        # Skip = dismiss without resuming the agent.  Resolve the row as
        # "skipped" (drops it from the awaiting set so it never reappears on
        # reload), clear every tab's picker, and return an empty continuation
        # so the client dispatches no turn.
        live = row.status == "awaiting_live" and await asyncio.to_thread(pq_store.dismiss_live, question_id)
        if not live:
            await asyncio.to_thread(pq_store.expire_live, question_id)
            if not await asyncio.to_thread(pq_store.dismiss_deferred, question_id):
                current = await asyncio.to_thread(pq_store.get, question_id)
                if current is not None and current.status == "answered":
                    return QuestionAnswerResponse(
                        ok=True, detail="already_answered", question_id=question_id,
                        bot_id=row.bot_id, origin_harness=row.origin_harness,
                        continuation_prompt="", answer=current.answer,
                        parent_turn_id=row.turn_id, already_answered=True,
                    )
                if current is None or current.status != "skipped":
                    raise HTTPException(status_code=409, detail="Question cannot be dismissed")
        if live:
            try:
                await _deliver_live(_DISMISSED_QUESTION_RESULT)
            except Exception:
                log.exception("Live question dismissal delivery failed for %s", question_id)
        await _fanout_resolved("")
        log.info(
            "Question dismissed (skipped): id=%s bot=%s parent_turn=%s — no continuation",
            question_id, request.bot_id, row.turn_id,
        )
        return QuestionAnswerResponse(
            ok=True, detail="dismissed", question_id=question_id,
            bot_id=request.bot_id, origin_harness=getattr(row, "origin_harness", "claude"),
            continuation_prompt="", parent_turn_id=row.turn_id, live=live,
        )

    prompt = _format_continuation_prompt(
        question_args, request.responses, request.free_text, request.result,
    )
    responses_json = [r.model_dump() for r in (request.responses or [])]
    live = row.status == "awaiting_live" and await asyncio.to_thread(pq_store.claim_live_answer,
        question_id, prompt, responses_json or None,
    )
    if live:
        # Persist first; if Redis is unavailable the bridge's timeout
        # arbitration can still read the winning answer from the DB.
        try:
            claimed_row = await asyncio.to_thread(pq_store.get, question_id)
            await _deliver_live(
                prompt, answers=pq_store.tool_answers(claimed_row) if claimed_row else None,
            )
        except Exception:
            log.exception("Live question delivery failed for %s", question_id)
    else:
        await asyncio.to_thread(pq_store.expire_live, question_id)
        claimed = await asyncio.to_thread(pq_store.claim_deferred_answer, question_id, prompt, responses_json or None)
        if not claimed:
            updated = await asyncio.to_thread(pq_store.get, question_id)
            if updated is None:
                raise HTTPException(status_code=404, detail="Question disappeared during answer")
            if updated.status != "answered":
                raise HTTPException(status_code=409, detail=f"Question is {updated.status}")
            return QuestionAnswerResponse(
                ok=True, detail="already_answered", question_id=question_id,
                bot_id=row.bot_id, origin_harness=row.origin_harness,
                continuation_prompt="", answer=updated.answer,
                parent_turn_id=row.turn_id, already_answered=True,
            )

    # Fan out so other tabs flip the QuestionMessage to its answered state.
    await _fanout_resolved(prompt)

    log.info(
        "Question answered: id=%s bot=%s parent_turn=%s — client will dispatch continuation",
        question_id, request.bot_id, row.turn_id,
    )
    return QuestionAnswerResponse(
        ok=True, detail="recorded", question_id=question_id,
        bot_id=request.bot_id, origin_harness=getattr(row, "origin_harness", "claude"),
        continuation_prompt="" if live else prompt, answer=prompt,
        parent_turn_id=row.turn_id, live=live,
    )


class PendingQuestionItem(BaseModel):
    """Single row of the pending-questions API."""
    tool_use_id: str
    tool_name: str
    origin_harness: str = "claude"
    bot_id: str
    user_id: str
    turn_id: str
    trigger_message_id: str | None = None
    session_key: str | None = None
    arguments: dict
    status: str
    live_deadline: str | None = None
    answer: str | None = None
    answer_json: list | dict | None = None
    answered_turn_id: str | None = None
    created_at: str | None = None
    answered_at: str | None = None


class PendingQuestionList(BaseModel):
    data: list[PendingQuestionItem]


@router.get("/v1/chat/pending-questions", tags=["Agent Backends"])
def list_pending_questions(
    bot_id: str | None = None,
    user_id: str | None = None,
    limit: int = 50,
    include_resolved: bool = False,
) -> PendingQuestionList:
    """Return AskUserQuestion rows for a bot/user scope.

    By default returns only currently-awaiting questions (used to hydrate any
    open pickers on page load).  With ``include_resolved=true`` it returns
    recent questions of ALL statuses so the UI can render resolved
    (answered/skipped) questions as a read-only record — and, crucially, so it
    can tell a resolved question apart from one whose awaiting row simply
    hasn't loaded yet (which must keep showing the live picker, not a stale
    read-only card).
    """
    service = get_service()
    pq_store = getattr(service, "_pending_question_store", None)
    if pq_store is None:
        return PendingQuestionList(data=[])
    capped = max(1, min(int(limit or 50), 200))
    # TASK-3190: expire dead turns' open questions before either read, so the
    # chat's includeResolved hydration sees them as abandoned (read-only).
    _expire_dead_questions(service, pq_store, pq_store.list_awaiting(bot_id=bot_id, user_id=user_id, limit=200))
    rows = (
        pq_store.list_recent(bot_id=bot_id, user_id=user_id, limit=capped)
        if include_resolved
        else pq_store.list_awaiting(bot_id=bot_id, user_id=user_id, limit=capped)
    )
    return PendingQuestionList(
        data=[PendingQuestionItem(**pq_store.row_to_dict(r)) for r in rows],
    )


class SpokenAnswerRequest(BaseModel):
    """A short reply that may name an option of the bot's open question (TASK-3268)."""
    bot_id: str
    user_id: str = Field(default_factory=default_user_id)
    text: str = Field(..., max_length=2000)
    #: The form the user was shown or heard; the answer applies to it alone.
    question_id: str = Field(..., min_length=1, max_length=256)


class SpokenAnswerResponse(BaseModel):
    answered: bool
    #: The option recorded: the spoken one, or a tap's if the tap won.
    label: str | None = None
    #: A tap (or another client) answered the form first; ``label`` is unknown.
    already_answered: bool = False
    question_id: str | None = None
    #: The open question can't be answered by voice (several questions or multi-select).
    needs_tap: bool = False
    result: QuestionAnswerResponse | None = None


@router.post("/v1/chat/questions/answer-spoken", tags=["Agent Backends"])
async def answer_spoken(request: SpokenAnswerRequest) -> SpokenAnswerResponse:
    """Answer the presented question if ``text`` names one of its options;
    otherwise answered=false and the caller sends ``text`` as an ordinary
    message. Chat and calls share this one matcher."""
    from ...spoken_answer import answerable_by_voice, match_spoken_option, parse_questions, question_key

    service = get_service()
    pq_store = getattr(service, "_pending_question_store", None)
    if pq_store is None:
        return SpokenAnswerResponse(answered=False)
    rows = await asyncio.to_thread(pq_store.list_awaiting, bot_id=request.bot_id, user_id=request.user_id, limit=50)
    oldest = next((r for r in rows if r.tool_use_id == request.question_id), None)
    if oldest is None:
        # Answered, expired or never this bot's: the words are a normal message.
        return SpokenAnswerResponse(answered=False, question_id=request.question_id)
    questions = parse_questions(oldest.arguments_json)
    label = match_spoken_option(request.text, questions)
    if label is None:
        return SpokenAnswerResponse(answered=False, question_id=oldest.tool_use_id,
                                    needs_tap=bool(questions) and not answerable_by_voice(questions))
    try:
        result = await answer_question(oldest.tool_use_id, QuestionAnswerRequest(
            bot_id=request.bot_id, user_id=request.user_id,
            responses=[QuestionResponseItem(question_id=question_key(questions), selected=[label])]))
    except HTTPException as exc:
        log.info("Spoken answer not recorded for %s: %s", oldest.tool_use_id, exc.detail)
        return SpokenAnswerResponse(answered=False, question_id=oldest.tool_use_id)
    if result.already_answered:
        # A tap won the race; this spoken label was not recorded.
        return SpokenAnswerResponse(answered=True, already_answered=True,
                                    question_id=oldest.tool_use_id, result=result)
    log.info("Question answered by voice: id=%s bot=%s label=%r", oldest.tool_use_id, request.bot_id, label)
    return SpokenAnswerResponse(answered=True, label=label, question_id=oldest.tool_use_id, result=result)


class SessionResetRequest(BaseModel):
    """Request to reset an agent backend session."""
    bot_id: str = Field(..., description="Bot slug to reset session for")
    # TASK-257 (review finding): rotation + thread_switched emit must target
    # the CALLER's user context, not blindly DEFAULT_USER — otherwise a reset
    # issued for another user rotates the default user's thread and publishes
    # on their stream. Optional for backward compatibility (single-user
    # deployments omit it and get DEFAULT_USER exactly as before).
    user_id: str | None = Field(
        None, description="User whose thread rotates; defaults to DEFAULT_USER"
    )
    idempotency_key: str | None = Field(default=None, max_length=256)
    include_working_memory: bool | None = Field(
        default=None,
        description=(
            "false starts the new session with working memory suppressed (no "
            "section, no change notice) for its lifetime; omitted or true pins it"
        ),
    )
    keep_house: bool = Field(
        default=False,
        description="true keeps the bot's house through this reset; by default it is vacated",
    )


class SessionResetResponse(BaseModel):
    ok: bool
    bot_id: str
    user_id: str
    reset: bool
    outcome: str
    old_session_id: str | None = None
    new_session_id: str
    receipt_message_id: str
    delivery_id: str | None = None
    turn_id: str | None = None


@router.post("/v1/chat/session/reset", tags=["Agent Backends"])
async def session_reset(request: SessionResetRequest) -> SessionResetResponse:
    """Submit one clean reset; only a provider-backed receipt is success."""
    service = get_service()
    from ...bots import BotManager
    from ..session_lifecycle.api import NewSessionAPI
    from ..session_lifecycle.intent import Continuity, Origin

    bot = BotManager(service.config).get_bot(request.bot_id)
    if not bot:
        raise HTTPException(status_code=404, detail=f"Bot '{request.bot_id}' not found")
    if not getattr(bot, "agent_backend", None):
        raise HTTPException(status_code=400, detail=f"Bot '{request.bot_id}' is not an agent backend bot")
    user_id = await request_user_id(service.config, (request.user_id or "").strip())
    result = await NewSessionAPI.submit(
        service, bot_id=bot.slug, user_id=user_id,
        continuity=Continuity.CLEAN, origin=Origin.SESSION_API,
        idempotency_key=request.idempotency_key,
        include_working_memory=request.include_working_memory,
        keep_house=request.keep_house,
    )
    return SessionResetResponse(**result)


def _reject_unknown_bot(service, request: ChatCompletionRequest) -> None:
    """A message must name a real bot before any session or delivery is written.

    TASK-2156 refused this for /new; TASK-3317 extends it to every message, so a
    deleted bot's id (an open call on it, a stale tab) never runs on the default bot.
    """
    from ..dependencies import require_known_bot

    require_known_bot(request.bot_id, getattr(service, "config", None))


@router.post("/v1/chat/completions", tags=["OpenAI Compatible"])
async def chat_completions(request: ChatCompletionRequest, http_request: Request):
    """
    Create a chat completion (OpenAI-compatible).
    
    `temperature`, `top_p`, `max_tokens`, `stop` and the penalties are accepted for
    compatibility but not applied: the bot's own settings decide them.
    llm_bawt extensions:
    - `bot_id`: Bot personality to use (default: the configured DEFAULT_BOT)
    - `augment_memory`: Whether to include memory context (default: true)
    - `include_summaries`: Whether to inject conversation summary records into context (default: true)
    - `tts_mode`: Whether to append TTS output formatting instructions to the system prompt (default: false)

    A new message to a chat bot stops the reply it is still writing. That
    earlier request ends with finish_reason `length` and the text so far, or
    with status 499 when there was none; don't send it again.

    Every caller gets the OpenAI contract: an admitted agent turn is observed
    to its reply, never returned as a queued receipt. Work that must be
    tracked before it completes submits /v1/inter-bot-deliveries instead.
    """
    from fastapi.responses import StreamingResponse
    from ..chat_response_adapter import (
        completion_response, completion_stream, open_stream, mark_replaced_reply,
    )

    request.drop_server_fields()
    service = get_service()

    internal_sender = _internal_inter_bot_sender(http_request)
    if internal_sender:
        request._internal_inter_bot_sender_id = internal_sender

    if request.stream:
        from ...inspection_admission import INSPECTION_ADMISSION_HEADER, read_web_admission

        markers = http_request.headers.getlist(INSPECTION_ADMISSION_HEADER)
        if len(markers) == 1:
            request._inspection_web_admission = read_web_admission(
                getattr(http_request.state, "api_principal", None), markers[0],
                bot_id=request.bot_id, user_id=request.user,
            )

    # Log request BEFORE validation so we can debug failures
    if log.debug_enabled:
        log.debug("%s", request_summary(request))

    # TASK-251: explicit thread selection — validate ownership/lifecycle up
    # front (404 for missing/cross-user, 410 for deleted) so a bad thread id
    # fails loudly instead of silently persisting the turn to a dead thread.
    # Absent session_id = continuous default; no validation, no DB read.
    if getattr(request, "session_id", None):
        from ..dependencies import get_effective_bot_id
        from .sessions import _owned_session_or_404, _resolve_user

        await _owned_session_or_404(
            request.session_id.strip(),
            get_effective_bot_id(request.bot_id),
            await asyncio.to_thread(_resolve_user, request.user),
        )

    if request.lane == "side":
        from ..side_chat import read_side_state

        # TASK-3887: a side send that lost its session must never land in main.
        engine = service._turn_log_store.engine
        if await asyncio.to_thread(read_side_state, engine, request.session_id) != "open":
            raise HTTPException(status_code=409, detail="side_ended")

    # After the read-only thread check (its 404/410 answer first), before any
    # session or delivery is written.
    _reject_unknown_bot(service, request)

    if request.call_handover_ticket:
        from ...call_handover import apply_ticket
        from ..dependencies import get_effective_bot_id

        if not apply_ticket(request, bot_id=get_effective_bot_id(request.bot_id),
                            user_id=await request_user_id(service.config, request.user)):
            raise HTTPException(status_code=400, detail="call_handover_invalid")

    if request.time_zone:
        await asyncio.to_thread(save_user_time_zone, service.config,
                                await request_user_id(service.config, request.user), request.time_zone)

    if request.stream:
        admission_comment = http_request.headers.get("X-LLM-Bawt-Admission-Events") == "comment"
        # Non-OpenAI frames (server-run tool calls, warnings, usage, sidecars):
        # comments for a caller that translates them; data frames for a BawtHub
        # proxy built before that negotiation existed; dropped for a stock
        # OpenAI client, which would misread them.
        if http_request.headers.get("X-LLM-Bawt-Extension-Events") == "comment":
            extensions = "comment"
        else:
            extensions = "data" if admission_comment else "none"
        # Streaming response. TASK-1418: headers wait (bounded) for the first
        # real frame, so a failure before any output keeps its real status.
        try:
            frames = completion_stream(
                service, request, admission_comment=admission_comment, extensions=extensions,
            )
            if extensions == "none":
                frames = mark_replaced_reply(frames)
            frames = await open_stream(frames)
            return StreamingResponse(
                frames,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
        except HTTPException:
            raise
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise internal_error(e, "Streaming chat completion failed") from e
    
    # Non-streaming
    try:
        return await completion_response(service, request)
    except HTTPException:
        raise
    except (IdentityConflict, AdmissionUnavailable, InvalidIdentity) as e:
        raise HTTPException(status_code=e.status_code, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise internal_error(e, "Chat completion failed") from e

# -------------------------------------------------------------------------
# Task Management Endpoints
# -------------------------------------------------------------------------
