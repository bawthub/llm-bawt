"""Settle one approval card: run the approved call once and record its result."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import HTTPException
from mcp.types import CallToolResult

from ..agent_backends.agent_bridge import get_agent_subscriber
from ..approvals.models import (
    CONT_DELIVERED, CONT_DISPATCHING, CONT_PENDING, EXEC_FAILED, EXEC_SKIPPED, EXEC_SUCCEEDED, KIND_MCP,
    KIND_ORCHESTRATION,
    REQ_APPROVED, REQ_CANCELLED, REQ_DENIED, REQ_PENDING, REQ_RESPONDED, RESOLVED_VIA_USER,
    awaits_ops_admission, decode_stored_mcp_result, is_approved_ops_run,
)
from ..mcp_server import registry as mcp_registry
from ..mcp_server.approval_interceptor import ApprovedCallerContext
from ..ops.approved_admission import OPS_FAILURE_STATES, TOOL_ERROR_RESULT
from ..sessions.approval_events import publish_approval_resolved
from .approval_execution import ApprovalExecutionLeaseLost, run_with_execution_lease
from .dependencies import get_turn_log_store
from ..sessions.persistence import persistence_for_turn
from ..sessions.tool_call_store import ToolCallStore

log = logging.getLogger(__name__)


# Shown while an approved ops_run waits for the ops reconciler (TASK-1220).
# Response/display only: never persisted as the request's result.
OPS_ADMISSION_PENDING_MESSAGE = "Approved; waiting for the ops reconciler to start it."


def _decode_stored_args(row) -> dict[str, Any]:
    try:
        value = json.loads(row.tool_arguments_json or "{}")
    except (json.JSONDecodeError, TypeError) as error:
        raise RuntimeError("stored MCP tool arguments are malformed") from error
    if not isinstance(value, dict):
        raise RuntimeError("stored MCP tool arguments are not an object")
    return value


def _normalize_mcp_result(result: Any) -> Any:
    """Convert FastMCP content blocks/results into a durable JSON value."""
    if isinstance(result, CallToolResult):
        # mcp 2.x returns the whole result; store its content blocks as before.
        result = list(result.content)
    if isinstance(result, dict):
        return result
    if isinstance(result, (str, int, float, bool)) or result is None:
        return result
    if isinstance(result, (list, tuple)):
        normalized: list[Any] = []
        for block in result:
            text_value = getattr(block, "text", None)
            if isinstance(text_value, str):
                try:
                    normalized.append(json.loads(text_value))
                except json.JSONDecodeError:
                    normalized.append(text_value)
                continue
            model_dump = getattr(block, "model_dump", None)
            normalized.append(model_dump() if callable(model_dump) else str(block))
        return normalized[0] if len(normalized) == 1 else normalized
    model_dump = getattr(result, "model_dump", None)
    return model_dump() if callable(model_dump) else str(result)


def _mcp_result_is_error(result: Any) -> bool:
    if getattr(result, "isError", False) or getattr(result, "is_error", False):
        return True
    if isinstance(result, dict):
        if (result.get("isError") or result.get("is_error") or result.get("error")
                or result.get("success") is False or result.get("ok") is False
                or result.get("status") in ("failed", "error", "denied")
                or result.get("state") in OPS_FAILURE_STATES):
            return True
        return any(_mcp_result_is_error(result[key]) for key in ("content", "structuredContent") if key in result)
    if isinstance(result, (list, tuple)):
        return any(_mcp_result_is_error(item) for item in result)
    text = getattr(result, "text", None)
    if isinstance(text, str):
        try:
            return _mcp_result_is_error(json.loads(text))
        except json.JSONDecodeError:
            pass
    return False


def _stored_mcp_resolution(row) -> dict[str, Any]:
    """The resolve/result contract for an MCP request.

    An approved ``ops_run`` the reconciler has not admitted yet is a successful
    resolution with a non-terminal ``execution_state`` and NO ``result`` key:
    clients must not finalize the tool card from it (TASK-1220).
    """
    awaiting = awaits_ops_admission(row)
    result = decode_stored_mcp_result(row.result_json)
    response = {
        "ok": awaiting or (row.execution_state in (EXEC_SUCCEEDED, EXEC_SKIPPED) and not bool(row.result_is_error)),
        "detail": "already_resolved",
        "status": row.status,
        "request_id": row.id,
        "tool_use_id": row.tool_use_id,
        "bot_id": row.bot_id,
        "parent_turn_id": row.turn_id,
        "already_resolved": True,
        "request_kind": KIND_MCP,
        "execution_state": row.execution_state,
        "result": result,
        "result_is_error": bool(row.result_is_error),
        "continuation_prompt": None,
        "server_dispatched": row.continuation_state in (CONT_PENDING, CONT_DISPATCHING, CONT_DELIVERED),
        "continuation_status": row.continuation_state,
    }
    if awaiting:
        del response["result"]
        response["awaiting_admission"] = True
        response["pending_message"] = OPS_ADMISSION_PENDING_MESSAGE
    return response


async def resolve_mcp_request(store, row, *, outcome: str, message: str, resolved_by: str | None,
                               resolved_via: str = RESOLVED_VIA_USER,
                               resolved_turn_id: str | None = None):
    """Resolve and claim one MCP invocation; replay only idempotent operations."""
    new_status = {
        "approve": REQ_APPROVED,
        "deny": REQ_DENIED,
        "cancel": REQ_CANCELLED,
        "respond": REQ_RESPONDED,
    }[outcome]
    already_resolved = row.status != REQ_PENDING
    # Store calls commit synchronously (and fire system_events hooks): keep them off the loop.
    updated = await asyncio.to_thread(
        store.requests.resolve_request, row.id, status=new_status, resolved_by=resolved_by, message=message,
        continuation_owner="server", resolved_via=resolved_via, resolved_turn_id=resolved_turn_id)
    if updated is None:
        raise HTTPException(status_code=404, detail="Request disappeared during resolve")

    # Concurrent opposing resolvers must obey the persisted winner, not their body.
    row = updated
    outcome = {REQ_APPROVED: "approve", REQ_DENIED: "deny", REQ_CANCELLED: "cancel", REQ_RESPONDED: "respond"}.get(row.status, "deny")
    message = row.resolution_message
    if row.execution_state in (EXEC_SUCCEEDED, EXEC_FAILED, EXEC_SKIPPED):
        return _stored_mcp_resolution(row)
    if outcome != "approve":
        if outcome == "cancel":
            payload = {"status": "cancelled", "message": "The MCP call was cancelled."}
        elif outcome == "respond":
            payload = {
                "status": "responded",
                "message": message or "The user chose not to run the MCP call.",
            }
        else:
            payload = {"status": "denied", "message": "The MCP call was denied."}
        completed = await asyncio.to_thread(
            store.mcp.complete_mcp_execution,
            row.id,
            result_json=json.dumps(payload, ensure_ascii=False),
            is_error=outcome != "cancel",
            skipped=True,
        )
    elif is_approved_ops_run(row):
        # The ops reconciler admits it from this row (ops/approved_admission.py);
        # the app never imports or runs the tool for it (TASK-1220).
        if already_resolved:
            return _stored_mcp_resolution(row)
        completed = row
    else:
        claimed = await asyncio.to_thread(store.mcp.claim_mcp_execution, row.id)
        if claimed is None:
            current = await asyncio.to_thread(store.requests.get_request, row.id)
            return _stored_mcp_resolution(current or updated)
        try:
            stored_args = _decode_stored_args(claimed)
            result = await run_with_execution_lease(store, claimed, mcp_registry.mcp.call_approved_tool(
                claimed.tool_name,
                stored_args,
                expected_invocation_hash=claimed.invocation_hash or "",
                # Provenance the tool records in its own ledger. Read from the
                # persisted row, never from agent-supplied input.
                caller_context=ApprovedCallerContext(
                    bot_id=claimed.bot_id or "",
                    user_id=claimed.user_id or "",
                    turn_id=claimed.turn_id or "",
                    session_key=claimed.session_key or "",
                    backend=claimed.backend or "",
                    approval_request_id=claimed.id,
                ),
            ))
            payload = _normalize_mcp_result(result)
            is_error = _mcp_result_is_error(result) or _mcp_result_is_error(payload)
            execution_error = TOOL_ERROR_RESULT if is_error else None
        except ApprovalExecutionLeaseLost:
            raise
        except Exception as error:  # noqa: BLE001
            log.exception("Approved MCP execution failed id=%s", row.id)
            payload = {"status": "failed", "error": str(error)}
            is_error, execution_error = True, str(error)
        # Persistence failures are not tool failures; leave the claim for safe recovery.
        completed = await asyncio.to_thread(
            store.mcp.complete_mcp_execution,
            row.id, result_json=json.dumps(payload, ensure_ascii=False, default=str),
            is_error=is_error, error=execution_error, claim_token=claimed.execution_claim_token,
        )
    if completed is None:
        raise HTTPException(status_code=500, detail="Could not persist MCP execution result")
    response = _stored_mcp_resolution(completed)
    response["detail"] = completed.status
    response["already_resolved"] = False
    return response


async def resolve_mcp_card(store, row, *, outcome: str, message: str, resolved_by: str | None,
                           resolved_via: str = RESOLVED_VIA_USER,
                           resolved_turn_id: str | None = None):
    """Resolve one MCP approval, reconcile its tool card and publish the event.

    Every MCP resolver goes through here: a person through the decide route and
    a bot holding ``approve_ops`` (``routes/ops_approvals.py``). Returns the
    resolve contract and the persisted row; a resolver that lost the
    compare-and-set gets the winner's decision, resolver and reason.
    """
    result = await resolve_mcp_request(
        store, row, outcome=outcome, message=message, resolved_by=resolved_by,
        resolved_via=resolved_via, resolved_turn_id=resolved_turn_id,
    )
    # The SDK call already ended with an ``approval_required`` placeholder.
    # Replace that exact card's persisted result with the server-owned
    # execution outcome. Approval IDs and SDK tool-use IDs are distinct on
    # this path; never assume request_id is the tool identity. An ops_run
    # awaiting admission has no outcome yet: record the decision only; the
    # continuation outbox writes the real result (TASK-1220).
    awaiting = bool(result.get("awaiting_admission"))

    def _reconcile_card_and_reread():
        try:
            engine = get_turn_log_store().engine
            cards = ToolCallStore(persistence_for_turn(row.turn_id).tool_engine(row.turn_id, engine))
            if awaiting:
                cards.mark_approval_status(
                    tool_use_id=row.tool_use_id or "",
                    approval_request_id=row.id,
                    approval_status=result["status"],
                )
            else:
                cards.resolve_approval_result(
                    tool_use_id=row.tool_use_id or "",
                    approval_request_id=row.id,
                    approval_status=result["status"],
                    result=result.get("result"),
                    is_error=bool(result.get("result_is_error")),
                )
        except Exception:
            log.debug("Could not reconcile MCP approval tool card %s", row.id, exc_info=True)
        return store.requests.get_request(row.id) or row

    final = await asyncio.to_thread(_reconcile_card_and_reread)
    await publish_approval_resolved(
        approval_subscriber(), row.bot_id, row.user_id, row.id, row.turn_id, result["status"],
        tool_use_id=row.tool_use_id,
        result=result.get("result"),
        is_error=bool(result.get("result_is_error")),
        execution_state=result.get("execution_state"),
        has_result=not awaiting,
        resolver=final,
    )
    return result, final


async def cancel_request(store, row, *, reason: str, resolved_by: str, resolved_via: str,
                         resolved_turn_id: str | None = None):
    """Take back a pending tool approval nobody needs to decide; the persisted row.

    The bot isn't told: its call ended when it asked. A resolver that got there
    first keeps its decision.
    """
    if row.request_kind == KIND_ORCHESTRATION:
        raise ValueError("the server owns this request's follow-up")
    if row.request_kind == KIND_MCP:
        _result, final = await resolve_mcp_card(
            store, row, outcome="cancel", message=reason, resolved_by=resolved_by,
            resolved_via=resolved_via, resolved_turn_id=resolved_turn_id)
        return final
    final = await asyncio.to_thread(
        store.requests.resolve_request, row.id, status=REQ_CANCELLED, resolved_by=resolved_by, message=reason,
        continuation_owner="none", resolved_via=resolved_via, resolved_turn_id=resolved_turn_id)
    if final is None:
        raise HTTPException(status_code=404, detail="Request disappeared during resolve")
    if (final.resolved_via, final.resolved_by) != (resolved_via, resolved_by):
        return final  # the winner stamps its card and tells the windows
    try:
        await asyncio.to_thread(
            get_turn_log_store().set_approval_status,
            tool_use_id=row.id, approval_request_id=row.id, approval_status=final.status)
    except Exception:
        log.debug("Could not stamp approval tool card %s", row.id, exc_info=True)
    await publish_approval_resolved(approval_subscriber(), row.bot_id, row.user_id, row.id, row.turn_id,
                                    final.status, resolver=final)
    return final


def approval_subscriber():
    try:
        return get_agent_subscriber()
    except Exception:  # noqa: BLE001
        return None
