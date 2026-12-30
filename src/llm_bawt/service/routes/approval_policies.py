"""Approval-gated tool policy admin + resolve routes (TASK-293).

Source of truth for the feature. CRUD over the policy rules, the compiled
bundle bridges fetch, the audit list of gated requests, and the resolve
endpoint a user hits to approve/deny a pending request (which grants the bridge
a one-shot allow and returns a continuation prompt the client dispatches).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from agent_bridge.approval import _tool_tail, derive_subject, evaluate
from ...approvals.validation import candidate_policy
from ...approvals.mcp_store import _SENTINEL_IDENTITIES
from ...sessions.approval_events import publish_approval_resolved
from ...approvals.models import (
    ApprovalStoreUnavailable, BOT_RESOLVER_PREFIX, CONT_DELIVERED, CONT_DISPATCHING, CONT_PENDING, KIND_MCP,
    KIND_ORCHESTRATION, REQ_APPROVED, REQ_CANCELLED, REQ_DENIED, REQ_RESPONDED,
)

from ..approval_continuations import (
    build_continuation_prompt,
    build_respond_prompt,
)
from .bot_visibility import current_view
from .service_auth import LimitedTo, change_limited_to, require_service_token
from ..dependencies import (
    get_service,
    get_tool_approval_policy_store,
    get_turn_log_store,
)
from ..approval_resolution import _stored_mcp_resolution, approval_subscriber, resolve_mcp_card

log = logging.getLogger(__name__)

#: Tools whose card only an admin may approve, and what the refusal says they do.
ADMIN_ONLY_TOOLS = {"provider_key": "change API keys", "admin_change": "approve this change"}

router = APIRouter()
# Writes, the live request list and resolution are BawtHub-server only (TASK-2370).
_SERVICE = [Depends(require_service_token)]


def _store():
    service = get_service()
    store = get_tool_approval_policy_store(service.config)
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Approval policy database unavailable")
    return store


# ---------------------------------------------------------------------------
# Request/response schemas
# ---------------------------------------------------------------------------

class PolicyUpsert(BaseModel):
    enabled: bool | None = None
    backend_scope: str | None = None
    tool_name: str | None = None
    matcher_type: str | None = None
    pattern: str | None = None
    field: str | None = None
    action: str | None = None
    severity: str | None = None
    category: str | None = None
    approval_prompt: str | None = None
    order: int | None = None
    order_index: int | None = None

    def writable(self) -> dict:
        # A sent null clears the two optional texts; for the rest it means "not given".
        return {
            k: v for k, v in self.model_dump(exclude_unset=True).items()
            if v is not None or k in ("category", "approval_prompt")
        }


class ResolveRequest(BaseModel):
    decision: str = Field(..., description="'approve', 'deny', 'cancel', or 'respond'")
    bot_id: str = Field("", description="Bot slug (for tab fanout)")
    user_id: str = Field("", description="Approval owner id, bound by the trusted caller; required to resolve")
    resolved_by: str | None = None
    # 'respond' only: the user's own guidance sent to the agent instead of the
    # canned refusal. Optional — empty falls back to a neutral "not run" note.
    message: str = Field("", description="Custom continuation text for 'respond'")
    # When True (default), the SERVER dispatches the continuation turn so the bot
    # is reliably told "approved, run exactly this" regardless of which surface
    # resolved the request (admin page, API, script — not just the chat card).
    # A client that dispatches its own continuation must pass False to avoid a
    # double turn.
    dispatch_continuation: bool = Field(
        True, description="Server owns continuation by default; chat clients that dispatch must explicitly pass false",
    )


# ---------------------------------------------------------------------------
# Policy CRUD
# ---------------------------------------------------------------------------

CODEX_NOT_COVERED = "This rule doesn't apply to bots that run on Codex."


def _policy_view(row) -> dict[str, Any]:
    """The rule as answered to callers; ``note`` is never part of the stored revision."""
    covers_codex = (row.backend_scope or "*").strip().lower() in ("*", "codex")
    return {**row.to_api(), "note": CODEX_NOT_COVERED if covers_codex else None}


@router.get("/v1/tool-approval-policies", tags=["Approval Policies"])
def list_policies():
    store = _store()
    rows = store.list_all()
    return {"policies": [_policy_view(r) for r in rows], "total": len(rows)}


@router.get("/v1/tool-approval-policies/bundle", tags=["Approval Policies"])
def get_bundle(etag: str | None = None):
    """Compiled bundle a bridge fetches. If ``etag`` matches, returns
    ``{unchanged: true}`` so the bridge can skip re-parsing."""
    store = _store()
    try:
        bundle = store.compile_bundle()
    except (ApprovalStoreUnavailable, SQLAlchemyError) as exc:
        raise HTTPException(status_code=503, detail="Approval policy database unavailable") from exc
    if etag and etag == bundle.etag:
        return {"unchanged": True, "etag": bundle.etag, "version": bundle.version}
    return bundle.to_dict()


@router.post("/v1/tool-approval-policies", tags=["Approval Policies"], status_code=201,
             dependencies=_SERVICE)
def create_policy(body: PolicyUpsert):
    store = _store()
    try:
        row = store.create(body.writable())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _policy_view(row)


@router.post("/v1/tool-approval-policies/seed-defaults", tags=["Approval Policies"], dependencies=_SERVICE)
def seed_defaults():
    store = _store()
    seeded = store.seed_defaults()
    return {"seeded": seeded, "total": len(store.list_all())}


class PolicyPreview(BaseModel):
    backend: str = Field(min_length=1, max_length=64)
    tool_name: str = Field(min_length=1, max_length=128)
    tool_input: dict[str, Any]
    policies: list[dict[str, Any]] | None = Field(default=None, max_length=1000)


@router.post("/v1/tool-approval-policies/preview", tags=["Approval Policies"])
def preview_policy(body: PolicyPreview):
    if _tool_tail(body.tool_name) == "ops_run":
        from ...ops.approval_prompt import DEFAULT_PROMPT
        from ...ops.approved_admission import ops_run_arguments_valid
        from ...ops.validation import display_args
        from .ops import _service

        if not ops_run_arguments_valid(body.tool_input):
            raise HTTPException(status_code=422, detail="Invalid ops_run arguments")
        operation = _service().store.get_operation_by_slug(body.tool_input["operation"])
        if operation is None or not operation.enabled or operation.soft_deleted_at is not None:
            return {"action": "deny", "severity": "medium", "policy_id": None,
                    "subject": body.tool_input["operation"], "reason": "Catalog operation unavailable"}
        shown = {**body.tool_input, "args": display_args(body.tool_input.get("args") or {},
                                                       operation.args_schema_json)}
        return {"action": "require_approval" if operation.approval_required is not False else "allow",
                "severity": operation.risk_level, "policy_id": None,
                "subject": derive_subject("ops_run", shown, None),
                "prompt": operation.approval_prompt_prefix or DEFAULT_PROMPT,
                "reason": "Operation catalog approval setting; target-specific safety guards still apply"}
    try:
        policies = (_store().compile_bundle().policies if body.policies is None else
                    [candidate_policy(item, index) for index, item in enumerate(body.policies)])
        decision = evaluate(policies, body.backend, body.tool_name, body.tool_input)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (ApprovalStoreUnavailable, SQLAlchemyError) as exc:
        raise HTTPException(status_code=503, detail="Approval policy database unavailable") from exc
    return {"action": decision.action.value, "severity": decision.severity.value,
            "policy_id": decision.policy.id if decision.policy else None,
            "subject": decision.subject,
            "reason": "First matching policy" if decision.policy else f"No matching policy; default {decision.action.value}"}


@router.get("/v1/tool-approval-policies/status", tags=["Approval Policies"])
def policy_status():
    store = get_tool_approval_policy_store(get_service().config)
    try:
        bundle = store.compile_bundle()
        available, etag = True, bundle.etag
    except (ApprovalStoreUnavailable, SQLAlchemyError):
        available, etag = False, None
    return {
        "database_available": available, "bundle_etag": etag, "default_action": "allow",
        "coverage": [
            {"backend": "mcp", "enforcement": "not covered by these rules", "scope": "operations use their own approval setting; a few tools, such as sending email, always ask", "configured": True},
            {"backend": "claude-code", "enforcement": "bridge_hooks", "scope": "shell tools (Bash, BashOutput, Shell)", "configured": None},
            {"backend": "codex", "enforcement": "unsupported", "configured": None},
            {"backend": "direct", "enforcement": "unsupported", "configured": None},
        ],
        "notes": ["Bridge runtime configuration and reload acknowledgements are not reported by this API.",
                  "Decision audit covers Claude bridge gate events and BawtHub tools that always ask; other BawtHub tools, Codex native tools and direct clients are uncovered.",
                  "Claude audit uses best-effort Redis delivery and app-side database commits; transport outages, app loss or exhausted persistence retries can leave gaps. Audit failure never changes a bridge gate decision.",
                  "Audit subjects are fully redacted; invocation hashes correlate exact calls without storing their inputs.",
                  "Published reload means Redis accepted invalidation, not that any bridge installed this bundle.",
                  "Policy edits do not rewrite already-approved MCP snapshots; Claude retries re-evaluate current policies and hard deny still wins.",
                  "Approved operations use immutable snapshots; disabled/deleted operations block new invocations only."],
    }


@router.get("/v1/tool-approval-policies/{policy_id}/revisions", tags=["Approval Policies"])
def policy_revisions(policy_id: str, limit: int = 50, offset: int = 0):
    limit, offset = min(max(limit, 1), 200), max(0, offset)
    try:
        rows, total = _store().page_revisions(policy_id, limit=limit, offset=offset)
    except (ApprovalStoreUnavailable, SQLAlchemyError) as exc:
        raise HTTPException(status_code=503, detail="Approval policy database unavailable") from exc
    return {"revisions": [row.to_api() for row in rows], "total": total,
            "limit": limit, "offset": offset}


@router.get("/v1/tool-approval-decisions", tags=["Approval Policies"])
def list_decisions(limit: int = 50, offset: int = 0, limited: LimitedTo = None):
    limit, offset = min(max(limit, 1), 200), max(0, offset)
    rows, total = _store().list_decisions(limit=limit, offset=offset, user_id=limited)
    return {"decisions": [row.to_api() for row in rows], "total": total, "limit": limit, "offset": offset}


@router.get("/v1/tool-approval-policies/{policy_id}", tags=["Approval Policies"])
def get_policy(policy_id: str):
    store = _store()
    row = store.get(policy_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Policy '{policy_id}' not found")
    return _policy_view(row)


@router.patch("/v1/tool-approval-policies/{policy_id}", tags=["Approval Policies"], dependencies=_SERVICE)
def update_policy(policy_id: str, body: PolicyUpsert):
    store = _store()
    try:
        row = store.update(policy_id, body.writable())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if row is None:
        raise HTTPException(status_code=404, detail=f"Policy '{policy_id}' not found")
    return _policy_view(row)


@router.delete("/v1/tool-approval-policies/{policy_id}", tags=["Approval Policies"], dependencies=_SERVICE)
def delete_policy(policy_id: str):
    store = _store()
    if not store.delete(policy_id):
        raise HTTPException(status_code=404, detail=f"Policy '{policy_id}' not found")
    return {"success": True, "id": policy_id}


@router.post("/v1/admin/reload-tool-approval-policies", tags=["Admin"], dependencies=_SERVICE)
async def reload_policies():
    """Publish cache invalidation; delivery is not a bridge installation ACK.

    Claude also refreshes on its cache TTL. Other bridges have no gate here.
    """
    store = _store()
    try:
        bundle = await asyncio.to_thread(store.compile_bundle)
    except (ApprovalStoreUnavailable, SQLAlchemyError) as exc:
        raise HTTPException(status_code=503, detail="Approval policy database unavailable") from exc
    published, subscribers = False, None
    try:
        sub = approval_subscriber()
        if sub is not None:
            subscribers = await sub.publish_approval_reload()
            # None from an older implementation is not proof of publication.
            published = isinstance(subscribers, int) and not isinstance(subscribers, bool)
    except Exception:  # noqa: BLE001
        log.warning("Approval reload publish failed")
    return {"status": "published" if published else "publish_failed",
            "published": published, "subscribers": subscribers,
            "bridge_installed": "unknown", "etag": bundle.etag,
            "policies": len(bundle.policies)}


# ---------------------------------------------------------------------------
# Request audit + resolve
# ---------------------------------------------------------------------------


@router.get("/v1/tool-approval-requests", tags=["Approval Policies"], dependencies=_SERVICE)
def list_requests(status: str | None = None, bot_id: str | None = None, limit: int = 50, offset: int = 0,
                  user_id: str | None = None):
    store = _store()
    limit, offset = min(max(limit, 1), 200), max(offset, 0)
    rows = store.requests.list_requests(status=status, bot_id=bot_id, user_id=user_id, limit=limit, offset=offset)
    return {"requests": [r.to_api() for r in rows],
            "total": store.requests.count_requests(status=status, bot_id=bot_id, user_id=user_id), "limit": limit, "offset": offset}


@router.get("/v1/tool-approval-requests/{request_id}/result", tags=["Approval Policies"])
def request_result(request_id: str, user_id: str | None = None):
    row = _store().requests.get_request(request_id)
    if row is None or (user_id is not None and user_id != row.user_id):
        raise HTTPException(status_code=404, detail="Approval request not found")
    current_view().require(row.bot_id, "Approval request not found")
    return _stored_mcp_resolution(row)


@router.post("/v1/chat/approvals/{request_id}/resolve", tags=["Approval Policies"], dependencies=_SERVICE)
async def resolve_approval(request_id: str, body: ResolveRequest, request: Request):
    """Approve, deny, cancel, or respond to a pending gated tool call.

    On approve: record it, grant the bridge a one-shot allow keyed by the
    request's grant_key, and return a continuation prompt the client dispatches
    so the model re-issues the now-allowed call. On deny: record it and return a
    prompt telling the model it was refused. On cancel: record it and return a
    null continuation — the request is silently dropped without warning the
    agent (no grant, no token-costing acknowledgement). On respond: the tool is
    NOT run (no grant), but the user's own ``message`` becomes the continuation
    instead of the canned refusal — for correcting false-positive gates with
    bespoke guidance. Idempotent on already-resolved.
    """
    store = _store()
    # Store calls commit synchronously and fire system_events hooks: run them off the loop.
    row = await asyncio.to_thread(store.requests.get_request, request_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"No approval request id={request_id}")
    await asyncio.to_thread(current_view().require, row.bot_id, f"No approval request id={request_id}")
    # Browser callers bind this scope at the existing trusted identity boundary.
    # Missing/legacy sentinel identities never imply internal resolver authority.
    # Delegated bots use ops_approvals.py; in-process owners use the store directly.
    if (not body.user_id.strip() or body.user_id.strip().lower() in _SENTINEL_IDENTITIES
            or body.user_id != row.user_id):
        raise HTTPException(status_code=403, detail="Approval owner mismatch")
    # The bot prefix marks a grant holder's decision; a body can't claim one.
    if (body.resolved_by or "").strip().lower().startswith(BOT_RESOLVER_PREFIX):
        raise HTTPException(status_code=400, detail={
            "code": "reserved_resolver",
            "message": f"resolved_by may not start with {BOT_RESOLVER_PREFIX!r}"})
    if body.resolved_by is not None and body.resolved_by != body.user_id:
        raise HTTPException(status_code=403, detail="Resolver must match approval owner")
    resolved_by = body.user_id

    decision = (body.decision or "").strip().lower()
    if decision in ("approve", "approved", "allow"):
        outcome = "approve"
    elif decision in ("deny", "denied", "reject"):
        outcome = "deny"
    elif decision in ("cancel", "cancelled", "canceled", "abort", "dismiss"):
        outcome = "cancel"
    elif decision in ("respond", "reply", "guide", "message"):
        outcome = "respond"
    else:
        raise HTTPException(
            status_code=400,
            detail="decision must be 'approve', 'deny', 'cancel', or 'respond'",
        )
    approved = outcome == "approve"
    if approved and row.tool_name in ADMIN_ONLY_TOOLS and change_limited_to(request) is not None:
        # TASK-4695, TASK-4792: these change the whole install, so who may do it in Settings decides here too.
        raise HTTPException(status_code=403, detail={
            "code": "admin_required",
            "message": f"Only an admin can {ADMIN_ONLY_TOOLS[row.tool_name]}. Ask one to do it."})

    bot_id = row.bot_id
    user_id = row.user_id
    message = (body.message or "").strip()

    if row.request_kind == KIND_ORCHESTRATION:
        # The server owns the follow-up: never grant an agent tool, send a
        # continuation or run the operation here.
        already_resolved = row.status != "pending"
        new_status = {"approve": REQ_APPROVED, "deny": REQ_DENIED,
                      "cancel": REQ_CANCELLED, "respond": REQ_RESPONDED}[outcome]
        row = await asyncio.to_thread(
            store.requests.resolve_request,
            request_id, status=new_status, resolved_by=resolved_by,
            message=message, continuation_owner="none",
        )
        if row is None:
            raise HTTPException(status_code=404, detail="Request disappeared during resolve")
        await publish_approval_resolved(approval_subscriber(), bot_id, user_id, request_id, row.turn_id, row.status,
                                        resolver=row)
        return {
            "ok": True, "detail": "already_resolved" if already_resolved else row.status,
            "status": row.status, "request_id": request_id, "bot_id": bot_id,
            "continuation_prompt": None, "parent_turn_id": row.turn_id,
            "already_resolved": already_resolved,
            "cancelled": row.status == REQ_CANCELLED,
            "server_dispatched": False, "continuation_owner": "none",
        }

    if row.request_kind == KIND_MCP:
        # MCP approvals are server-owned: execute the exact stored invocation
        # once, persist its actual result, and never ask the model to re-issue.
        result, _final = await resolve_mcp_card(
            store, row, outcome=outcome, message=message, resolved_by=resolved_by,
        )
        return result

    already_resolved = row.status != "pending"
    new_status = {"approve": REQ_APPROVED, "deny": REQ_DENIED,
                  "cancel": REQ_CANCELLED, "respond": REQ_RESPONDED}[outcome]
    expected_status = row.status if already_resolved else new_status
    expected_message = row.resolution_message if already_resolved else message

    def continuation_prompt(status: str, resolution_message: str | None) -> str | None:
        if status == REQ_CANCELLED:
            return None
        if status == REQ_RESPONDED:
            return build_respond_prompt(resolution_message or "", row.subject, row.tool_name, bot_id=bot_id)
        return build_continuation_prompt(
            status == REQ_APPROVED, row.subject, row.tool_name,
            tool_arguments_json=row.tool_arguments_json, bot_id=bot_id,
        )

    prompt = continuation_prompt(expected_status, expected_message)
    row = await asyncio.to_thread(
        store.requests.resolve_request,
        request_id, status=new_status, resolved_by=resolved_by, message=message,
        continuation_owner="server" if body.dispatch_continuation else "client",
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Request disappeared during resolve")
    approved = row.status == REQ_APPROVED
    if row.status != expected_status or (row.status == REQ_RESPONDED and row.resolution_message != expected_message):
        # Another resolver won the compare-and-set. Return its actual decision.
        prompt = continuation_prompt(row.status, row.resolution_message)
    try:
        await asyncio.to_thread(
            get_turn_log_store().set_approval_status,
            tool_use_id=request_id, approval_request_id=request_id, approval_status=row.status)
    except Exception:
        log.debug("Could not stamp approval tool card %s", request_id, exc_info=True)

    if prompt and row.continuation_owner == "server":
        row = await asyncio.to_thread(store.requests.prepare_harness_continuation, request_id)
    elif approved and row.continuation_owner == "client" and row.grant_state != "sent":
        subscriber = approval_subscriber()
        if subscriber is None:
            await asyncio.to_thread(store.requests.set_grant_state, request_id, "failed", "Approval bridge unavailable")
            raise HTTPException(status_code=503, detail="Approval recorded, but bridge grant unavailable; retry resolution")
        if await asyncio.to_thread(store.requests.claim_client_grant, request_id):
            try:
                await subscriber.send_approval_grant(
                    session_key=row.session_key or "main", grant_key=row.grant_key,
                    backend=row.backend, request_id=request_id)
            except Exception as exc:
                # Redis may have accepted a send whose response was lost. Never blindly re-grant.
                await asyncio.to_thread(store.requests.set_grant_state, request_id, "uncertain", str(exc))
                raise HTTPException(status_code=503, detail="Approval grant delivery uncertain; manual reconciliation required") from exc
            await asyncio.to_thread(store.requests.set_grant_state, request_id, "sent")
        else:
            row = await asyncio.to_thread(store.requests.get_request, request_id)
            if row.grant_state != "sent":
                raise HTTPException(status_code=503, detail="Approval grant is dispatching or uncertain; do not dispatch continuation")
    await publish_approval_resolved(approval_subscriber(), bot_id, user_id, request_id, row.turn_id, row.status,
                                    resolver=row)
    server_owned = row.continuation_owner == "server" and prompt is not None
    return {
        "ok": True, "detail": "already_resolved" if already_resolved else row.status,
        "status": row.status, "request_id": request_id, "bot_id": bot_id,
        "continuation_prompt": None if server_owned else prompt, "parent_turn_id": row.turn_id,
        "already_resolved": already_resolved, "cancelled": row.status == REQ_CANCELLED,
        "server_dispatched": server_owned and row.continuation_state in (CONT_PENDING, CONT_DISPATCHING, CONT_DELIVERED),
        "continuation_status": row.continuation_state, "continuation_owner": row.continuation_owner,
    }
