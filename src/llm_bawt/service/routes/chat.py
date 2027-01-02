"""OpenAI-compatible chat completion route."""

import asyncio
import json
import time
from typing import TYPE_CHECKING, Any, Literal

from agent_bridge.steer_contract import TAKEN_BACK_FIELD
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ...default_user import default_user_id, request_user_id
from ...request_identity import AdmissionUnavailable, IdentityConflict, InvalidIdentity
from ..dependencies import get_service
from ..logging import get_service_logger, request_summary
from ..http_errors import internal_error
from ..schemas import ChatCompletionRequest
from .bot_visibility import current_view
from .service_auth import LimitedTo, limited_to, web_user
from ...sessions.chat_pending_questions import UNANSWERED
from ...user_time_zone import save_user_time_zone
from ..steer_turn import ChatSteerRequest, ChatSteerResponse, _run_steer_caps, composer_lock, steer_active_turn
from ...statuses import TURN_RUNNING

if TYPE_CHECKING:
    pass

router = APIRouter()
log = get_service_logger(__name__)
_DISMISSED_QUESTION_RESULT = "[Question dismissed by user.]"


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


async def _note_key_request(http_request: Request, service, *, message_id: str | None, bot_id: str | None,
                            user_id: str | None, said: str) -> None:
    """Keep a signed-in admin's own message that asks for an API key to be added (TASK-4695)."""
    from ...providers.key_consent import asks_to_add_key, note_message
    from ..dependencies import get_effective_bot_id

    if not asks_to_add_key(said):
        return
    person = web_user(http_request)
    if person is None or limited_to(http_request) is not None:
        return
    owner = await request_user_id(service.config, (user_id or "").strip())
    if person.lower() == owner.lower():
        await asyncio.to_thread(note_message, service._turn_log_store.engine, message_id=message_id,
                                bot_id=get_effective_bot_id(bot_id), user_id=owner, said=said)


async def _turn_events(http_request: Request, service, request: ChatCompletionRequest):
    """The bot's live events for a caller that asked for them, read from before its message is admitted."""
    from ..dependencies import get_effective_bot_id
    from ..reply_stream.turn_events_stream import TURN_EVENTS_HEADER, TurnEvents

    if http_request.headers.get(TURN_EVENTS_HEADER) != "comment" or service._redis_subscriber is None:
        return None
    subscriber = service._redis_subscriber
    return await TurnEvents.open(subscriber._redis_url, get_effective_bot_id(request.bot_id),
                                 await request_user_id(service.config, request.user))


def _typed_words(request: ChatCompletionRequest) -> str:
    """The text of the message this request sends."""
    last = request.messages[-1] if request.messages else None
    if last is None or last.role != "user":
        return ""
    if isinstance(last.content, list):
        return "\n".join(str(part.get("text") or "") for part in last.content if part.get("type") == "text")
    return last.content or ""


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
    await asyncio.to_thread(current_view().require, turn.bot_id, "Turn not found")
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


@router.post("/v1/chat/steer", tags=["Agent Backends"])
async def chat_steer(request: ChatSteerRequest, http_request: Request) -> ChatSteerResponse:
    """Interrupt and redirect one active Claude SDK run in place.

    This is deliberately not another chat completion: the existing bridge
    subprocess, response stream, assistant bubble, and turn log remain active.
    """
    await _note_key_request(http_request, get_service(), message_id=request.message_id, bot_id=request.bot_id,
                            user_id=request.user_id, said=request.message)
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
    """Withdraw one still-queued user steer; never interrupt active work.

    ``user_text`` and ``user_attachments`` are the whole message taken back,
    with what was added to it from any window (TASK-4901); null when unknown.
    ``joined_to`` is the message this one was added to. Once the turn is over,
    only an answer the bridge gave before that can be returned.
    """
    service = get_service()
    turn = await asyncio.to_thread(service._turn_log_store.get_turn, request.turn_id)
    if turn is None:
        raise HTTPException(status_code=404, detail="Turn not found")
    over = HTTPException(status_code=409, detail="Turn is no longer active or ownership mismatch")
    if (turn.bot_id != request.bot_id.strip().lower()
            or (turn.user_id or "").lower() != request.user_id.strip().lower()):
        raise over
    request_id = f"cancel_{request.turn_id}_{request.message_id}"
    if turn.ended_at is not None or turn.status not in TURN_RUNNING:
        from ...agent_backends.agent_bridge import get_agent_subscriber

        subscriber = get_agent_subscriber()
        result = await subscriber.steer_result(request_id) if subscriber is not None else None
        if result is None:
            raise over
        return await _cancel_reply(request.message_id, result)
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
        # After any message still being added is saved, so none is saved later.
        async with composer_lock(request.turn_id):
            result = await subscriber.send_steer(
                session_key=turn.agent_session_key, message="", message_id=request.message_id,
                backend=backend, target_request_id=turn.agent_request_id,
                request_id=request_id,
                origin="user", cancel=True,
            )
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    return await _cancel_reply(request.message_id, result)


async def _cancel_reply(message_id: str, result: dict) -> dict:
    """The client's answer from the bridge's."""
    if not result.get("ok"):
        raise HTTPException(status_code=409, detail=str(result.get("error") or "cancellation rejected"))
    reply = {"ok": True, "detail": result.get("detail", "cancelled"), "message_id": message_id,
             "user_text": None, "user_attachments": None, "joined_to": result.get("joined_to")}
    if taken_back := result.get(TAKEN_BACK_FIELD):
        from ..attachments.shown import shown_attachments

        message = json.loads(taken_back)
        refs = [{"asset_id": asset_id} for asset_id in message["attachment_ids"]]
        reply["user_text"] = message["content"]
        [reply["user_attachments"]] = await asyncio.to_thread(shown_attachments, refs)
    return reply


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
    pq_store = service._pending_question_store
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
    current_view().require(row.bot_id, "Question not found for session")
    expired = store.expire_live(question_id)
    current = store.get(question_id)
    answered = current is not None and current.status == "answered"
    dismissed = current is not None and current.status in ("skipped", UNANSWERED)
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
    store = service._turn_log_store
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
    pq_store = service._pending_question_store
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
    pq_store = service._pending_question_store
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
    pq_store = service._pending_question_store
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
    - `narrated`: Whether another voice tells the user a short version of the reply, so the bot writes it in full (default: false)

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
        from ...calls.handover import apply_ticket
        from ..dependencies import get_effective_bot_id

        apply_ticket(request, bot_id=get_effective_bot_id(request.bot_id),
                     user_id=await request_user_id(service.config, request.user))

    if not (request.answered_question_id or request.parent_turn_id or internal_sender
            or request.inter_bot_delivery_id):
        await _note_key_request(http_request, service, message_id=request.user_message_id, bot_id=request.bot_id,
                                user_id=request.user, said=_typed_words(request))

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
        turn_events = await _turn_events(http_request, service, request)
        try:
            frames = completion_stream(
                service, request, admission_comment=admission_comment, extensions=extensions,
            )
            if extensions == "none":
                frames = mark_replaced_reply(frames)
            try:
                frames = await open_stream(frames)
            except BaseException:
                if turn_events is not None:
                    await turn_events.close()
                raise
            if turn_events is not None:
                frames = turn_events.beside(frames)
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



@router.post("/v1/chat/head-start", tags=["OpenAI Compatible"])
async def chat_head_start(request: ChatCompletionRequest) -> dict[str, bool]:
    """Start on the reply to a message that is likely to be sent in a moment.

    Takes the same body as ``/v1/chat/completions``. Nothing is saved or shown.
    If that request then comes and would ask the model the same thing, its reply
    begins at once; otherwise this is forgotten. ``started`` is false for a bot
    that gets none, such as an agent. With no messages it forgets the last one.
    """
    from ..dependencies import get_effective_bot_id
    from ..head_start import head_starts

    request.drop_server_fields()
    service = get_service()
    _reject_unknown_bot(service, request)
    bot_id = get_effective_bot_id(request.bot_id)
    user_id = await request_user_id(service.config, request.user)
    if request.session_id:
        from .sessions import _owned_session_or_404

        await _owned_session_or_404(request.session_id.strip(), bot_id, user_id)
    if not request.messages:
        head_starts.drop(bot_id, user_id)
        return {"started": False}
    return {"started": await asyncio.to_thread(
        head_starts.begin, service, request, bot_id=bot_id, user_id=user_id)}


# -------------------------------------------------------------------------
# Task Management Endpoints
# -------------------------------------------------------------------------
