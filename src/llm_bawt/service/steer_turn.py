"""Steer a message into a running turn: shared by the chat route and bot messages."""

from __future__ import annotations

import asyncio
import json
import time
from copy import copy
from typing import TYPE_CHECKING, Any, Literal
from weakref import WeakValueDictionary

from agent_bridge.steer_contract import (
    JOIN_NONE,
    MAX_STEER_IMAGES,
    STEER_ATTACHMENT_UNRESOLVED,
    STEER_CAPABILITY_REFUSALS,
    STEER_IMAGES_UNSUPPORTED,
    STEER_RUN_FINISHING,
)
from fastapi import HTTPException
from pydantic import BaseModel, Field, model_validator

from ..default_user import default_user_id, request_user_id
from ..delivery.gate_steer_escalation import SendNow
from ..message_authorship import AuthorReference
from ..prompts.text import prompt_text
from ..statuses import TURN_RUNNING
from .logging import get_service_logger

if TYPE_CHECKING:
    from ..delivery.control_lane import DeliveryControlGrant

log = get_service_logger(__name__)


async def _dismiss_live_question_for_message(service: Any, turn_id: str, bot_id: str, user_id: str) -> bool:
    """Release a live question form held on ``turn_id`` (TASK-3516).

    A steer queues at the next tool boundary, which never comes while the
    AskUserQuestion call waits for its answer. Dismissing the form lets the
    run continue and deliver the user's message at once.
    """
    pq_store = service._pending_question_store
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
    from ..agent_backends.agent_bridge import get_agent_subscriber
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

    join: str | None = Field(None, description="TASK-4901: the user's waiting message this one is shown as part of, "
                             "or 'any'. It is added to that one if it still waits; otherwise it is its own message.")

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
    from ..steer_capabilities import turn_steer_caps

    bot_backend = ""
    if not (getattr(turn, "agent_backend", None) or "").strip():
        from ..bots import BotManager

        bot = BotManager(service.config).get_bot(turn.bot_id)
        bot_backend = getattr(bot, "agent_backend", None) or ""
    return turn_steer_caps(turn, bot_backend=bot_backend)


class ChatSteerResponse(BaseModel):
    ok: bool
    detail: str
    turn_id: str
    message_id: str
    persisted: bool = False
    # TASK-4901: the waiting message this one was added to; null when it has its own row.
    joined_to: str | None = None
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
    from ..media import get_media_store
    from ..media.serializers import build_agent_image_manifest
    from ..media.tall_pictures import picture_count
    from .stream_request_attachments import resolve_attachment_ids

    try:
        store = get_media_store()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Media store unavailable") from exc
    images, refs = await resolve_attachment_ids(asset_ids, store, log=log, max_pictures=MAX_STEER_IMAGES)
    if picture_count(images) != len(asset_ids) or len(refs) != len(asset_ids):
        raise HTTPException(status_code=422, detail=STEER_ATTACHMENT_UNRESOLVED)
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
    message: str, *, origin: str, priority: str, bot_id: str, user_id: str, spoken: bool = False,
) -> dict[str, str]:
    """The registry-rendered ``chat.steer`` framing fields for this steer (TASK-1300).

    A ``system`` steer is already final registry text and goes verbatim. A
    ``next`` steer also carries its interruption item, which the bridge replays
    if "Interrupt now" later sweeps it. ``spoken`` words came from a live call.
    """
    if origin == "system":
        return {}
    from ..steer_prompts import interrupt_item, render_next, render_next_frame, render_now

    item = interrupt_item(message, origin=origin, user_id=user_id)
    if priority == "next":
        return {"framed_message": render_next(message, bot_id=bot_id, spoken=spoken), "interrupt_item": item,
                "next_frame": render_next_frame(bot_id, spoken=spoken), **({"spoken": "1"} if spoken else {})}
    return {"framed_message": render_now(item, bot_id=bot_id)}


# TASK-4901: one composer message at a time per turn. The bridge says which
# waiting message a new one joined; its text must be saved after that one's, and
# before a cancel hands the whole message back.
_COMPOSER_LOCKS: "WeakValueDictionary[str, asyncio.Lock]" = WeakValueDictionary()


def composer_lock(turn_id: str) -> asyncio.Lock:
    return _COMPOSER_LOCKS.setdefault(turn_id, asyncio.Lock())


async def steer_active_turn(service, request: ChatSteerRequest, **options: Any) -> ChatSteerResponse:
    """:func:`_steer_active_turn`, one composer message at a time per turn."""
    if options.get("steer_request_id") is not None:
        return await _steer_active_turn(service, request, **options)
    async with composer_lock(request.turn_id):
        return await _steer_active_turn(service, request, **options)


async def _steer_active_turn(
    service,
    request: ChatSteerRequest,
    *,
    steer_request_id: str | None = None,
    author: AuthorReference | None = None,
    wire_suffix: str | None = None,
    control: DeliveryControlGrant | None = None,
    send_now_delivery_id: str | None = None,
    content_delivery_id: str | None = None,
    spoken: bool = False,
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
    from ..delivery.steer_session import require_steer_session, revalidate_steer_target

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
        from .maintenance_queue import MaintenanceQueue
        await asyncio.to_thread(require_steer_session, service, request, turn, composer=True)
        return ChatSteerResponse(**await MaintenanceQueue(service).enqueue_user(request, turn))
    # A maintenance-time message above is an enqueue and asks the gate there.
    from ..delivery.system_gate_admission import check_steer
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

    from ..agent_backends.agent_bridge import get_agent_subscriber
    from .inter_bot_steer_lifecycle import settle_side_chats
    from ..steer_capabilities import CANCEL_QUEUED, ESCALATE, IMAGES, steer_refusal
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
    from ..steer_prompts import SteerPromptUnavailable
    try:
        framing = await asyncio.to_thread(
            _steer_framing, wire_message, origin=framing_origin, priority=request.priority,
            bot_id=bot_id, user_id=user_id, spoken=spoken,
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
        from .steer_order import QUEUED_SEND_AHEAD, queued_send_ahead
        if await asyncio.to_thread(
            queued_send_ahead, engine, bot_id=bot_id, user_id=user_id, session_id=session_id,
        ):
            raise HTTPException(status_code=409, detail=QUEUED_SEND_AHEAD)
        # TASK-5043: BawtHub answers this one itself, as the next turn.
        from .first_run import ready_reply
        if control is None and request.priority == "next" and not asset_ids and await asyncio.to_thread(
            ready_reply, service.config, bot_id, user_id, message, session_id=session_id,
        ):
            raise HTTPException(status_code=409, detail="no_active_run")
    # TASK-3406: what the app needs to run this message as the next turn if
    # Stop sweeps it before the history write below commits.
    readmit = ({"content": message, "session_id": session_id, "attachment_ids": asset_ids}
               if origin == "user" and request.priority == "next" else None)
    from ..sessions.persistence import persistence_for_session

    # TASK-4901: a private message has no saved row to add another to.
    join = bool(readmit) and steer_request_id is None and not message.startswith("/") and not (
        await asyncio.to_thread(persistence_for_session, session_id)).private
    if control is None:
        # For the model only: the note a turn of the user's own would start with
        # (TASK-5043), and what an ended side chat said (TASK-4904). That one is
        # last, so nothing below refuses the message before the bridge has it.
        from .first_run import message_note
        from .session_lifecycle.side_chat_carry import carry_into_running_turn

        note = await asyncio.to_thread(
            message_note, service.config, bot_id, user_id, message, session_id=session_id,
        ) if framing_origin == "user" else None
        side_chats = await asyncio.to_thread(
            carry_into_running_turn, service, bot_id=bot_id, user_id=user_id, session_id=session_id,
            turn_id=turn.id, message_id=request.message_id)
        if note or side_chats:
            wire_message = "\n\n".join(filter(None, [wire_message, note, side_chats]))
            framing = await asyncio.to_thread(
                _steer_framing, wire_message, origin=framing_origin, priority=request.priority,
                bot_id=bot_id, user_id=user_id, spoken=spoken,
            )
    try:
        for attempt in range(attempts):
            await asyncio.to_thread(
                revalidate_steer_target, service, request, turn, session_id,
                allow_ended=bool(steer_request_id),
            )
            outbound_message = wire_message
            outbound_framing = framing
            if content_delivery_id is not None:
                from ..content_provenance import ContentTurn
                from .content_lineage import inherit_delivery

                content_note = await asyncio.to_thread(
                    inherit_delivery, service, content_delivery_id,
                    ContentTurn(turn.bot_id, turn.user_id, turn.id, turn.trigger_message_id),
                )
                if content_note:
                    outbound_message = f"{content_note}\n\n{wire_message}"
                    outbound_framing = await asyncio.to_thread(
                        _steer_framing, outbound_message, origin=framing_origin,
                        priority=request.priority, bot_id=bot_id, user_id=user_id, spoken=spoken,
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
                **({"join": request.join or JOIN_NONE} if join else {}),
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
        await settle_side_chats(engine, bot_id, user_id, request.message_id, started=False)
        # TASK-1344: ``run_finishing`` is definite too; the run already gave its
        # final result, so callers send the message as a fresh turn.
        status = 409 if detail in STEER_DEFINITE_409 else 502
        raise HTTPException(status_code=status, detail=detail)

    if request.priority == "now":
        # The run was handed it at once, and no lifecycle follows.
        await settle_side_chats(engine, bot_id, user_id, request.message_id, started=True)
    if author.entity_type == "user":
        # Composer steers and the user's own durable deliveries alike.
        await _dismiss_live_question_for_message(service, turn.id, bot_id, user_id)

    from .steer_persistence import SteerDestination, add_to_waiting_input, persist_accepted_input

    # Keep the pre-dispatch validated destination; never resolve it after RPC.
    destination = SteerDestination(
        bot_id=bot_id, user_id=user_id, turn_id=turn.id,
        source_message_id=turn.trigger_message_id, session_id=session_id,
    )
    joined_to, repeat = result.get("joined_to"), bool(result.get("duplicate"))
    # A repeat of a message others have joined must not save over their text.
    saved_in_row = join and (joined_to or repeat) and await add_to_waiting_input(
        service, destination=destination, message_id=request.message_id, joined_to=joined_to,
        message=message, attachment_refs=attachment_refs, subscriber=subscriber,
    )
    persisted = saved_in_row or await persist_accepted_input(
        service,
        destination=destination,
        message_id=request.message_id, message=message, author=author,
        subscriber=subscriber, persist_anchor=_persist_interrupt_anchor,
        content_offset=request.content_offset, attachment_refs=attachment_refs,
    )
    if steer_request_id is None:
        from ..delivery.into_running_turn import follow_composer
        from .approval_fanout import claim_fence

        await asyncio.to_thread(follow_composer, service, bot_id=bot_id, user_id=turn.user_id, turn_id=turn.id,
                                fence=claim_fence)

    return ChatSteerResponse(
        ok=True,
        detail="steered" if persisted else "steered_persistence_failed",
        turn_id=turn.id,
        message_id=request.message_id,
        persisted=persisted,
        joined_to=joined_to if saved_in_row else None,
        session_id=session_id,
        can_escalate=bool(result.get("can_escalate")) and request.priority == "next" and ESCALATE in caps,
        can_cancel=bool(result.get("can_cancel")) and request.priority == "next" and CANCEL_QUEUED in caps,
    )
