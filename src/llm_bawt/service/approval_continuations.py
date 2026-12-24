"""Durable approval continuations and stranded-execution recovery.

MCP results and server-owned harness decisions use the same fenced outbox.
The legacy spawn helper remains import-compatible but resolve no longer uses
fire-and-forget dispatch. Generic uncertain side effects are never replayed.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import timedelta
from uuid import NAMESPACE_URL, uuid5
from ..approval_policies import KIND_HARNESS, KIND_MCP, REQ_APPROVED, REQ_DENIED, REQ_CANCELLED, REQ_RESPONDED, CONT_DISPATCHING
from ..approval_models import CONT_DELIVERED, CONT_FAILED, CONTINUATION_LEASE_SECONDS, OPS_RUN_TOOL, REQ_SUPERSEDED, _as_aware_utc, _utcnow, is_approved_ops_run
from ..approval_request_store import _continuation_id
from ..inter_bot_delivery_retry import bridge_command_never_sent
from ..ops.approved_admission import ops_receipt_is_error
from ..sessions.persistence import is_private_session
from ..mcp_result_envelope import (
    MCP_RESULT_ENVELOPE_PREFIX, append_reset_guidance, format_mcp_result_envelope,
)
from collections.abc import Callable, Collection
from typing import Any

from .dependencies import get_ops_service, get_service
from .approval_continuation_session import approval_delivery_session, approval_origin_session
from . import approval_continuation_steer as steer_lanes
from .approval_continuation_steer import notify_undelivered, request_steer, steer_lane
from .ops_blocked_notification import OpsBlockedNotifier
from .schemas import ChatCompletionRequest, ChatMessage, McpToolResultContinuation
from .tool_call_store import ToolCallStore
from .inter_bot_claims import turn_admission_claim
from .run_stream_retention import shorten_settled_runs
from .turn_admission import RESERVED, TargetBusy, turn_request_extensions


def _continuation_guidance(
    key: str, bot_id: str | None = None, *, variables: dict[str, Any] | None = None,
) -> str:
    """Resolve editable instructions at delivery, never from a module constant."""
    from ..prompt_text import prompt_text

    return prompt_text(key, bot_id, variables or {})


def build_mcp_result_prompt(payload: dict[str, Any], *, bot_id: str | None = None) -> str:
    """Carry an executed tool result in a versioned, user-message frame.

    Some CLI versions reject a second native ToolResultBlock for the same
    tool-use id; guidance is editable but the protocol frame is not.
    """
    return format_mcp_result_envelope(
        payload, _continuation_guidance("approvals.mcp_result_guidance", bot_id),
    )


def continuation_payload_from_row(row, *, result_override: Any = None) -> dict[str, Any]:
    if result_override is not None:
        result = result_override
    else:
        try:
            result = json.loads(row.result_json or "null")
        except json.JSONDecodeError:
            result = row.result_json
    terminal_error = ops_receipt_is_error(result_override)
    return {
        "kind": "mcp_tool_result",
        "approval_request_id": row.id,
        "original_tool_use_id": row.tool_use_id,
        "tool_name": row.tool_name,
        "result": result,
        "is_error": bool(row.result_is_error) or terminal_error,
    }


def _continuation_session(row):
    return approval_origin_session(row)


def _terminal_ops_result(service, row) -> dict[str, Any] | None:
    """Return terminal ops receipt, or None while the restart is still active.

    ``{}`` means the row carries no admitted job (not ops_run, or admission
    refused it); its stored result is the outcome.
    """
    if row.request_kind != KIND_MCP or row.tool_name != OPS_RUN_TOOL:
        return {}
    try:
        current = json.loads(row.result_json or "null")
    except json.JSONDecodeError:
        return {}
    if not isinstance(current, dict) or not current.get("job_id"):
        return {}
    ops = getattr(service, "_ops_service", None)
    if ops is None:
        ops = get_ops_service(service.config)
    # A read only: the ops reconciler owns reconciliation (TASK-1220).
    result = ops.get_job_status(
        str(current["job_id"]), output_tail_bytes=4096, reconcile_if_active=False,
    )
    if not result or not result.get("terminal"):
        if result:
            OpsBlockedNotifier(service).notify(row, result)
        return None
    return result


def _persist_terminal_ops_tool_result(service, row, result: Any) -> None:
    """Make the original tool card agree with the final ops outcome."""
    turn_store = getattr(service, "_turn_log_store", None)
    engine = getattr(turn_store, "engine", None)
    if engine is None or not row.tool_use_id:
        return
    try:
        ToolCallStore(engine).resolve_approval_result(
            tool_use_id=row.tool_use_id,
            approval_request_id=row.id,
            approval_status=row.status,
            result=result,
            is_error=ops_receipt_is_error(result),
        )
    except Exception:
        log.exception("Could not persist terminal ops tool result id=%s", row.id)


def _admission_card_result(row) -> Any:
    """The stored outcome of an approved ops_run that never became a job.

    Its resolve recorded the decision only, so the card still shows the
    approval placeholder until this result is written (TASK-1220).
    """
    if (not is_approved_ops_run(row) and not (
            row.request_kind == KIND_MCP and row.tool_name == OPS_RUN_TOOL and row.status == REQ_SUPERSEDED
    )) or row.result_json is None:
        return None
    try:
        return json.loads(row.result_json)
    except json.JSONDecodeError:
        return {"status": "failed", "error": row.result_json}


def _continuation_identity(row):
    if not row.continuation_id:
        raise ValueError("Approval continuation has no durable identity")
    # Message IDs are UUID-sized (VARCHAR(36)); continuation/outbox IDs are
    # not. Keep turn/request identities unchanged: the exact harness grant is
    # bound to that request ID, and existing turn receipts must remain visible.
    def message_id(role):
        return str(uuid5(NAMESPACE_URL, f"llm-bawt:approval:{row.continuation_id}:{role}"))

    # A resend changes continuation_id (TASK-3826), but the bridge honours a
    # harness grant only under the request ID derived from the approval itself.
    bridge_key = (_continuation_id(row.id) if getattr(row, "request_kind", None) == KIND_HARNESS
                  else row.continuation_id)
    return {"inter_bot_turn_id": "turn-" + row.continuation_id,
            "inter_bot_bridge_request_id": "req_delivery_approval_" + bridge_key,
            "user_message_id": message_id("user"),
            "assistant_message_id": message_id("assistant")}


def validate_approval_continuation_claim(service, request, claim, *, store=None):
    """Reuse existing deterministic transport fields, gated by a Python-only claim."""
    store = store if store is not None else service._tool_approval_policy_store
    row = store.get_request(claim[0])
    if (row is None or row.continuation_state != CONT_DISPATCHING
            or row.continuation_claim_token != claim[1]
            or row.bot_id != request.bot_id or row.user_id != request.user
            or row.turn_id != request.parent_turn_id
            or approval_delivery_session(service, row) != request.session_id
            or request.inter_bot_delivery_id is not None
            # TASK-1807: continuation_author reads the kind from payload presence.
            or (request.continuation_payload is not None) != (row.request_kind == KIND_MCP)
            or any(getattr(request, key) != value for key, value in _continuation_identity(row).items())
            or row.continuation_next_attempt_at is None
            or _as_aware_utc(row.continuation_next_attempt_at) < _utcnow() - timedelta(seconds=120)):
        raise ValueError("Invalid or stale approval continuation claim")


async def _send_harness_grant(service, store, row, *, claim_token):
    if row.status != REQ_APPROVED or row.grant_state == "sent":
        return
    from .routes.approval_policies import _subscriber
    subscriber = _subscriber()
    if subscriber is None:
        await asyncio.to_thread(store.set_grant_state, row.id, "failed", "Approval bridge unavailable")
        raise RuntimeError("Approval bridge unavailable; grant not sent")
    if not await asyncio.to_thread(store.claim_client_grant, row.id, continuation_claim_token=claim_token):
        raise RuntimeError("Approval grant dispatch uncertain; manual reconciliation required")
    try:
        await subscriber.send_approval_grant(
            session_key=row.session_key or "main", grant_key=row.grant_key,
            backend=row.backend, request_id=row.id)
    except Exception as exc:
        await asyncio.to_thread(store.set_grant_state, row.id, "uncertain", str(exc))
        raise
    await asyncio.to_thread(store.set_grant_state, row.id, "sent")
    await asyncio.sleep(0.75)


class ContinuationLeaseLost(RuntimeError):
    """The outbox claim was lost mid-dispatch; another worker may own it."""


class ContinuationStillRunning(RuntimeError):
    """This continuation's own turn has started and not ended yet (TASK-3823)."""


class ContinuationTurnAbandoned(RuntimeError):
    """This continuation's started turn is still open long after any run should have ended."""


# Terminal recovery ends a started turn once its run has ended, so a turn still
# open after this long has a run that never will (agent turns: max 99 min).
STARTED_TURN_LIMIT_S = 8 * 3600.0


# Waiting behind a running turn is normal; the poll interval backs off with
# the wait so a long turn (or an unresolved zombie row) never hot-loops.
ADMISSION_WAIT_WARN_S = 60.0


def _admission_wait_delay(row) -> float:
    since = getattr(row, "execution_finished_at", None) or getattr(row, "resolved_at", None)
    waited = (_utcnow() - _as_aware_utc(since)).total_seconds() if since else 0.0
    if waited < 300:
        return 2.0
    if waited < 3600:
        return 10.0
    return ADMISSION_WAIT_WARN_S


def _release_unstarted(turn_store, turn_id: str, claim) -> None:
    """Drop this claim's reservation if its turn never started.

    Fenced in the DB transaction by the reservation's owner token AND by the
    live outbox claim: a superseded worker cannot delete the reclaimer's
    re-armed reservation of the same deterministic id.
    """
    release = getattr(turn_store, "release_reservation", None)
    if release is None:
        return
    try:
        release(turn_id, owner=claim.owner, fence=claim.fence)
    except Exception:
        log.exception("Could not release approval continuation reservation %s", turn_id)


async def _renew_unsent_identity(store, turn_store, row):
    """Move a continuation off a failed turn that never reached the bridge (TASK-3826)."""
    if turn_store is None or not row.continuation_id:
        return row
    prior = await asyncio.to_thread(turn_store.get_turn, "turn-" + row.continuation_id)
    # The bot may have changed model since, so the turn itself must say it did nothing.
    if prior is None or not bridge_command_never_sent(prior, require_start_record=True):
        return row
    renewed = await asyncio.to_thread(
        store.renew_continuation_identity, row.id,
        claim_token=row.continuation_claim_token, failed_id=row.continuation_id,
    )
    if renewed is None:
        return row  # claim lost: the failed turn still refuses this worker
    log.warning("Approval continuation id=%s: turn-%s never reached its bridge (%s); resending as turn-%s",
                row.id, row.continuation_id, prior.error_text, renewed.continuation_id)
    return renewed


async def _after_attempt(service, store, row_id: str, identity) -> None:
    """Once the outbox row itself is final, cap the run stream (TASK-3899) and report a failure.

    A failed attempt is usually requeued, and a lost claim belongs to another
    worker; both reuse this request id, so their stream keeps its full TTL.
    """
    try:
        saved = await asyncio.to_thread(store.get_request, row_id)
    except Exception:
        log.warning("Could not read approval continuation id=%s; run stream keeps its TTL",
                    row_id, exc_info=True)
        return
    if saved is not None and saved.continuation_state in (CONT_DELIVERED, CONT_FAILED):
        await shorten_settled_runs(service, [identity["inter_bot_bridge_request_id"]])
    if saved is not None and saved.continuation_state == CONT_FAILED:
        await _report_undelivered(service, saved, identity)


async def _report_undelivered(service, row, identity) -> None:
    """Tell the bot its result is lost, unless the user stopped it or the chat is private."""
    try:
        if await asyncio.to_thread(is_private_session, _continuation_session(row)):
            return  # a delivery row would save the notice
        turn_store = getattr(service, "_turn_log_store", None)
        turn = (await asyncio.to_thread(turn_store.get_turn, identity["inter_bot_turn_id"])
                if turn_store is not None else None)
        if turn is not None and turn.status == "aborted":
            return
        await asyncio.to_thread(notify_undelivered, service, row)
    except Exception:
        log.exception("Could not report undelivered approval result id=%s", row.id)


async def dispatch_mcp_result_continuation(
    service, store, row, *, result_override: Any = None, on_admitted: Callable[[], None] | None = None,
) -> None:
    """Deliver MCP results or harness decisions with a fenced, renewable claim.

    ``on_admitted`` is called once this delivery holds the bot's idle slot.
    """
    token = row.continuation_claim_token
    turn_store = getattr(service, "_turn_log_store", None)
    row = await _renew_unsent_identity(store, turn_store, row)
    identity = _continuation_identity(row)
    payload = (
        continuation_payload_from_row(row, result_override=result_override)
        if row.request_kind == KIND_MCP else None
    )

    def render_prompt() -> str:
        return (build_mcp_result_prompt(payload, bot_id=row.bot_id) if payload else
                build_respond_prompt(row.resolution_message, row.subject, row.tool_name, bot_id=row.bot_id)
                if row.status == REQ_RESPONDED else
                build_continuation_prompt(row.status == REQ_APPROVED, row.subject, row.tool_name,
                                          tool_arguments_json=row.tool_arguments_json, bot_id=row.bot_id))

    # TASK-2819: prompt templates resolve from the DB; render off the loop.
    prompt = await asyncio.to_thread(render_prompt)
    request = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content=prompt)], bot_id=row.bot_id, user=row.user_id,
        stream=True, parent_turn_id=row.turn_id, session_id=_continuation_session(row),
        continuation_payload=McpToolResultContinuation(**payload) if payload else None, **identity,
    )
    request._internal_approval_claim = (row.id, token)

    async def heartbeat():
        while True:
            await asyncio.sleep(20)
            if not await asyncio.to_thread(store.renew_continuation_claim, row.id, token):
                raise ContinuationLeaseLost("Approval continuation lease lost")

    # One trusted claim fences reservation, consumption (save_turn) and release.
    admission_claim = await asyncio.to_thread(turn_admission_claim, service, request, store=store)

    async def drive():
        # A committed successful deterministic turn needs only its outbox ack.
        prior = (await asyncio.to_thread(turn_store.get_turn, identity["inter_bot_turn_id"])
                 if turn_store is not None else None)
        if prior is not None and prior.ended_at is not None:
            if prior.status in ("ok", "completed") and not prior.error_text:
                return
            raise RuntimeError("Previous continuation turn failed; manual reconciliation required")
        # A bare reservation wrote no messages. A started turn (an app restart
        # interrupted its worker, not the turn) already carries this result:
        # wait for it to end, never submit its id again.
        if prior is not None and prior.status != RESERVED:
            open_for = (_utcnow() - _as_aware_utc(prior.created_at)).total_seconds()
            if open_for > STARTED_TURN_LIMIT_S:
                raise ContinuationTurnAbandoned(
                    f"Continuation turn {identity['inter_bot_turn_id']} never ended after "
                    f"{open_for / 3600:.0f}h; manual reconciliation required")
            raise ContinuationStillRunning(f"turn {identity['inter_bot_turn_id']} is still running")
        # TASK-1357: once a steer exists, it owns the result until it ends
        # in an absorbing state that proves it never reached the bridge.
        lane = await asyncio.to_thread(steer_lane, service, row)
        if lane == steer_lanes.UNCERTAIN:
            log.warning("Approval continuation id=%s: steer outcome uncertain; not resending", row.id)
        if lane in (steer_lanes.LANDED, steer_lanes.UNCERTAIN):
            return
        if lane == steer_lanes.PENDING:
            raise TargetBusy(f"steer for '{row.bot_id}' not settled")
        # Waiting behind a running turn is the common case; skip the
        # session-lineage reads (MCP round trips) until the target looks
        # idle. Advisory only: reserve_idle_turn below stays the authority.
        peek = getattr(turn_store, "peek_target_state", None)
        state = await asyncio.to_thread(
            peek, row.bot_id, exclude_turn_id=identity["inter_bot_turn_id"],
        ) if peek is not None else None
        if state is not None and not state.idle:
            raise TargetBusy(f"target '{row.bot_id}' is {state.describe()}")
        target_session = await asyncio.to_thread(approval_delivery_session, service, row)
        if target_session != request.session_id:
            request.session_id = target_session
            guidance = await asyncio.to_thread(
                _continuation_guidance, "approvals.continuation_reset_guidance", row.bot_id,
            )
            if payload:
                request.messages[0].content = append_reset_guidance(request.messages[0].content, guidance)
            else:
                request.messages[0].content += "\n" + guidance
        # Fail fast on a superseded claim before ANY side effect; the DB fences
        # on reserve/grant/release close the remaining check-then-act window.
        await asyncio.to_thread(
            validate_approval_continuation_claim, service, request,
            request._internal_approval_claim, store=store,
        )
        # TASK-1082: claim the idle target through the shared admission
        # authority BEFORE any external side effect (the one-shot harness
        # grant). Busy -> TargetBusy -> deferred, and no grant is sent.
        # While reserved, ordinary starts and other producers lose.
        # Fail closed: no admission authority means no unfenced dispatch.
        reserve = getattr(turn_store, "reserve_idle_turn", None)
        if reserve is None or not await asyncio.to_thread(
            reserve,
            turn_id=identity["inter_bot_turn_id"],
            bot_id=row.bot_id,
            user_id=row.user_id,
            user_prompt=request.messages[0].content,
            request_json={
                "messages": [{"role": "user", "content": request.messages[0].content}],
                "session_id": request.session_id,
                **turn_request_extensions(request),
            },
            trigger_message_id=identity["user_message_id"],
            owner=admission_claim.owner,
            fence=admission_claim.fence,
            assistant_message_id=identity["assistant_message_id"],
        ):
            raise RuntimeError("Turn admission unavailable; refusing unfenced continuation")
        if on_admitted is not None:
            on_admitted()
        from ..content_provenance import ContentTurn
        from .content_lineage import inherit_approval

        await asyncio.to_thread(
            inherit_approval, service, row,
            ContentTurn(row.bot_id, row.user_id, identity["inter_bot_turn_id"], identity["user_message_id"]),
        )
        if row.request_kind != KIND_MCP:
            await _send_harness_grant(service, store, row, claim_token=token)
        await (await service.start_turn(request)).wait()
        if turn_store is not None:
            turn = await asyncio.to_thread(turn_store.get_turn, identity["inter_bot_turn_id"])
            if turn is None or turn.ended_at is None:
                raise RuntimeError("Approval continuation did not finalize")
            if turn.status not in ("ok", "completed") or turn.error_text:
                raise RuntimeError(turn.error_text or f"Continuation ended with {turn.status}")

    renewal = asyncio.create_task(heartbeat())
    driver = asyncio.create_task(drive())
    try:
        done, _ = await asyncio.wait((renewal, driver), return_when=asyncio.FIRST_COMPLETED)
        if renewal in done:
            await renewal
        await driver
        await asyncio.to_thread(store.mark_continuation_delivered, row.id, claim_token=token)
        await _after_attempt(service, store, row.id, identity)
    except asyncio.CancelledError:
        raise
    except ContinuationStillRunning as running:
        # Not an attempt, and nothing to steer: the running turn has the result.
        log.info("Approval continuation id=%s: %s; waiting for it to end", row.id, running)
        await asyncio.to_thread(
            store.defer_continuation_claim,
            row.id, claim_token=token, reason=str(running), delay_seconds=_admission_wait_delay(row),
        )
    except ContinuationTurnAbandoned as abandoned:
        # Final at once: a retry could only find the same open turn, and the
        # bot may already have acted on the result, so it is never resent.
        log.warning("Approval continuation id=%s failed: %s", row.id, abandoned)
        await asyncio.to_thread(
            store.mark_continuation_failed,
            row.id, error=str(abandoned), claim_token=token, max_attempts=0,
        )
        await _after_attempt(service, store, row.id, identity)
    except TargetBusy as busy:
        # Not an attempt: the target is executing (or reserved/ambiguous).
        # Nothing was started; save_turn already dropped its own reservation.
        await asyncio.to_thread(
            _release_unstarted, turn_store, identity["inter_bot_turn_id"], admission_claim,
        )
        # TASK-1357: also offer the result to the running turn. Delivered only
        # once that steer starts (checked on the next pass); else idle as before.
        # A private session's result waits for idle: a steer row would save it.
        if not await asyncio.to_thread(is_private_session, request.session_id):
            await asyncio.to_thread(request_steer, service, row, prompt)
        delay = _admission_wait_delay(row)
        if delay >= ADMISSION_WAIT_WARN_S:
            log.warning("Approval continuation id=%s still waiting for idle target: %s", row.id, busy)
        await asyncio.to_thread(
            store.defer_continuation_claim,
            row.id, claim_token=token, reason=f"waiting for idle target: {busy}",
            delay_seconds=delay,
        )
    except Exception as error:
        if not isinstance(error, ContinuationLeaseLost):
            # The heartbeat already proved this worker lost authority.
            await asyncio.to_thread(
                _release_unstarted, turn_store, identity["inter_bot_turn_id"], admission_claim,
            )
        await asyncio.to_thread(
            store.mark_continuation_failed, row.id, error=str(error), claim_token=token,
        )
        await _after_attempt(service, store, row.id, identity)
        raise
    finally:
        for task in (renewal, driver):
            task.cancel()
        await asyncio.gather(renewal, driver, return_exceptions=True)


async def recover_approval_requests(store):
    """Recover committed approvals, never blindly replay generic side effects."""
    from .routes.approval_policies import _resolve_mcp_request
    for row in await asyncio.to_thread(store.find_recoverable_mcp_requests):
        try:
            await _resolve_mcp_request(store, row,
                outcome={REQ_APPROVED: "approve", REQ_DENIED: "deny", REQ_CANCELLED: "cancel", REQ_RESPONDED: "respond"}.get(row.status, "deny"),
                message=row.resolution_message, resolved_by=row.resolved_by)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Approval execution recovery failed id=%s", row.id)
    for row in await asyncio.to_thread(store.find_stranded_mcp_results):
        await asyncio.to_thread(store.enqueue_continuation, row.id)
    # Repair the approval-commit / enqueue gap for server-owned harness decisions.
    for row in await asyncio.to_thread(store.find_stranded_harness_continuations):
        await asyncio.to_thread(store.prepare_harness_continuation, row.id)


async def _deliver_claimed(service, store, claimed, *, result_override, wake, admitting: dict[str, str]) -> None:
    """Deliver one claimed continuation; its failure is recorded on its own row."""
    def settle() -> None:
        """Let the bot's next result go, and let the loop see it or a new retry time."""
        if admitting.get(claimed.bot_id) == claimed.id:
            del admitting[claimed.bot_id]
        if wake is not None:
            wake.set()

    try:
        await dispatch_mcp_result_continuation(
            service, store, claimed, result_override=result_override, on_admitted=settle)
    except Exception:
        log.exception("Approval continuation failed id=%s", claimed.id)
    finally:
        settle()


async def dispatch_due_continuations_once(
    service, store, *, deliveries: asyncio.TaskGroup, admitting: dict[str, str],
    wake: asyncio.Event | None = None,
    limit: int = 20, exclude_ids: Collection[str] = (),
) -> dict[str, Any]:
    """Run one recover/dispatch pass for the durable continuation outbox.

    Each claimed row is delivered in its own task in ``deliveries``: a delivery
    lasts as long as the bot's whole follow-up turn, and one bot's turn must
    not hold back another bot's approval. A second result for the same bot
    finds it busy and is offered to the running turn as a steer.

    ``admitting`` maps each bot to the row now trying for its idle slot. The
    bot's later rows stay unclaimed until that is decided, so its results
    arrive in order. They aren't returned, so the loop comes straight back.

    Returns every other inspected id with the retry stamp it had. Rows still due
    afterwards with that stamp unchanged wait on
    something that wakes the loop itself (an ops job still active, a failed
    status lookup); the loop schedules only other due rows for an immediate
    pass and does not spin on these.
    ``exclude_ids`` skips rows parked earlier in the same drain, so a full
    batch of parked rows cannot hide a runnable row behind it.
    """
    await recover_approval_requests(store)
    due = await asyncio.to_thread(store.find_pending_continuations, limit=limit,
                                  exclude_ids=exclude_ids)
    parked: dict[str, Any] = {}
    behind: set[str] = set()  # bots with a row skipped here: their later rows wait too
    for pending in due:
        if pending.bot_id in admitting or pending.bot_id in behind:
            behind.add(pending.bot_id)
            continue
        # Every inspected row counts: one that stays due (a failed dispatch
        # that wrote no backoff) must not spin the drain either.
        parked[pending.id] = pending.continuation_next_attempt_at
        # An approved restart starts before its continuation. Claiming the
        # continuation while the job is active creates an in-flight agent turn
        # that the restart can kill. Wait for the durable terminal job receipt,
        # then start a fresh continuation from the recovered app/bridge process
        # with that final receipt as its result.
        try:
            terminal_ops_result = await asyncio.to_thread(
                _terminal_ops_result, service, pending,
            )
        except Exception:
            # Keep this receipt pending for retry; one failed warning/status
            # lookup must not starve unrelated terminal continuations.
            log.exception("Ops continuation status/notification failed id=%s", pending.id)
            continue
        if terminal_ops_result is None:
            continue
        card_result = terminal_ops_result or _admission_card_result(pending)
        if card_result:
            await asyncio.to_thread(
                _persist_terminal_ops_tool_result,
                service,
                pending,
                card_result,
            )
        claimed = await asyncio.to_thread(
            store.claim_continuation, pending.id, lease_seconds=CONTINUATION_LEASE_SECONDS,
        )
        if claimed is None:
            continue
        admitting[claimed.bot_id] = claimed.id
        deliveries.create_task(_deliver_claimed(
            service, store, claimed, result_override=terminal_ops_result or None, wake=wake,
            admitting=admitting))
    return parked


async def run_mcp_continuation_outbox(service, store, *, idle_seconds: float = 2.0) -> None:
    """Lifespan recovery and outbox loop; DB outages do not kill the worker.

    TASK-2108: woken by each commit (an approval resolving, an ops job ending);
    otherwise it sleeps until the next retry/lease expiry is due, at most the
    backstop, which only repairs a missed notification.
    """
    from .commit_wake import backstop, subscribe, wait_for_wake
    from .runtime_health import this_loop

    health = this_loop()
    wake = subscribe(service)
    held: dict[str, Any] = {}  # id -> stamp inspected this drain; rechecked once it ends
    admitting: dict[str, str] = {}
    # Cancelling the loop (shutdown) also cancels and awaits running deliveries.
    async with asyncio.TaskGroup() as deliveries:
        while True:
            delay = idle_seconds
            draining = False
            try:
                held.update(await dispatch_due_continuations_once(
                    service, store, deliveries=deliveries, admitting=admitting, wake=wake, exclude_ids=held))
                if wake is not None:
                    delay = backstop(service, idle_seconds)
                    due = await asyncio.to_thread(store.seconds_until_next_continuation, exclude_ids=held)
                    if due is not None:
                        draining = due <= 0
                        delay = min(delay, max(due, 0.05))
                health.succeeded()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                health.failed(exc)
            if not draining:
                held = {}  # the next pass (wake, retry due or backstop) rechecks parked rows
            await wait_for_wake(wake, delay)


log = logging.getLogger(__name__)


def spawn_continuation(
    *,
    bot_id: str,
    user_id: str,
    prompt: str,
    parent_turn_id: str | None,
    grant_settle_s: float = 0.0,
) -> None:
    """Dispatch the post-resolution continuation turn SERVER-SIDE.

    This is the fix for the "approving did nothing" gap: the continuation that
    re-issues the approved call (or tells the agent it was denied) used to
    depend on the *client* making a second /v1/chat/completions call. Surfaces
    that only resolve — the admin page, the API, a script — never messaged the
    bot, so the approved command silently never ran and the grant expired.

    We drive the real streaming pipeline detached (fire-and-forget) so all the
    normal side effects happen — turn log, persistence, and the unified Redis
    SSE events the chat UI renders. The HTTP resolve response returns
    immediately; the turn streams into the chat on its own.

    ``grant_settle_s`` gives the bridge a beat to store the one-shot approval
    grant (sent on a different Redis stream than chat.send) before the re-issued
    tool call arrives, so it isn't re-gated by a race.
    """
    try:
        service = get_service()
        req = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content=prompt)],
            bot_id=bot_id,
            user=user_id,
            stream=True,
            parent_turn_id=parent_turn_id,
        )

        async def _drive() -> None:
            try:
                if grant_settle_s:
                    await asyncio.sleep(grant_settle_s)
                await (await service.start_turn(req)).wait()
            except Exception:  # noqa: BLE001
                log.exception(
                    "server-side continuation dispatch failed (bot=%s parent_turn=%s)",
                    bot_id, parent_turn_id,
                )

        asyncio.create_task(_drive())
    except Exception:  # noqa: BLE001
        # Never let a dispatch failure break the resolve response itself.
        log.exception(
            "failed to spawn continuation (bot=%s parent_turn=%s)",
            bot_id, parent_turn_id,
        )


HARNESS_CONTINUATION_MARKER = "[LLM_BAWT_HARNESS_CONTINUATION_V1]"


def _frame_harness_guidance(rendered: str, *, kind: str, tool_name: str) -> str:
    """Keep the legacy opening while carrying UI identity outside editable text."""
    metadata = json.dumps({"kind": kind, "tool_name": tool_name}, ensure_ascii=False, sort_keys=True)
    return f"{rendered}\n{HARNESS_CONTINUATION_MARKER}\n{metadata}"


def build_continuation_prompt(
    approved: bool, subject: str, tool_name: str, *, tool_arguments_json: str | None = None,
    bot_id: str | None = None,
) -> str:
    # Approved retries must reproduce the complete invocation. Truncating the
    # command or omitting timeout/cwd options makes the exact grant unusable.
    shown = subject if approved or len(subject) <= 400 else subject[:397] + "…"
    if approved and tool_arguments_json:
        arguments = json.loads(tool_arguments_json)
        if not isinstance(arguments, dict):
            raise ValueError("Stored approved tool arguments must be an object")
        shown = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
    key = "approvals.approved_guidance" if approved else "approvals.denied_guidance"
    rendered = _continuation_guidance(key, bot_id, variables={"tool_name": tool_name, "shown": shown})
    if shown and shown not in rendered:
        raise ValueError(f"Continuation guidance {key} omitted the original call")
    return _frame_harness_guidance(rendered, kind="approved" if approved else "denied", tool_name=tool_name)


def build_respond_prompt(
    message: str, subject: str, tool_name: str, *, bot_id: str | None = None,
) -> str:
    """Continue with the user's guidance, or a neutral note when none was given."""
    shown = subject if len(subject) <= 400 else subject[:397] + "…"
    msg = (message or "").strip()
    key = "approvals.responded_guidance" if msg else "approvals.no_response_guidance"
    rendered = _continuation_guidance(
        key, bot_id, variables={"tool_name": tool_name, "shown": shown, "message": msg},
    )
    if msg and (shown not in rendered or msg not in rendered):
        raise ValueError(f"Continuation guidance {key} omitted the original request or reply")
    return _frame_harness_guidance(rendered, kind="responded" if msg else "reviewed", tool_name=tool_name)


__all__ = [
    "MCP_RESULT_ENVELOPE_PREFIX",
    "spawn_continuation",
    "build_continuation_prompt",
    "build_respond_prompt",
    "build_mcp_result_prompt",
    "continuation_payload_from_row",
    "dispatch_mcp_result_continuation",
    "run_mcp_continuation_outbox",
]
