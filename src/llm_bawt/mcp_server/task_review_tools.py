"""MCP tools for a task's append-only review history (TASK-1147, TASK-1615).

Split from task_tools so the review contract can grow without growing that
module past the monolith gate. Imported by server.py to register the tools.

A review from a signed turn goes to BawtHub's bearer-protected internal
listener, which stores it as INTERNAL_SIGNED (TASK-1615 slice 2). Only such a
review can be rechecked, and rechecks and finding resolutions are written
there alone. An unsigned review keeps the public route.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Literal, NotRequired, TypedDict

import httpx
from agent_bridge.shared_tls import shared_tls

from llm_bawt.service_urls import internal_url
from llm_bawt.bot_access import BotAccessError

from ..bawthub_auth import service_auth
from .review_provenance import SIGNED_TURN, resolve_review_provenance, signed_review_turn
from .inter_bot_sender import settle_bot_id
from .registry import mcp
from .tool_access import Access
from mcp.types import ToolAnnotations
from .task_api import (
    TIMEOUT,
    api_get as _api_get,
    api_post as _api_post,
    headers as _headers,
    http_error as _http_error,
    json_body as _json_body,
    path_id,
)

logger = logging.getLogger(__name__)
_GIT_REVIEW_PIN = re.compile(
    r"(?:(?:bawthub|llm-bawt|agent-skills|bawthub-cli|bawthub-public-site|bawthub-skills|"
    r"bawthub-android-app|deployment|frontend|backend)(?:\s*[:=]\s*|\s+))?(`?)[0-9a-f]{7,40}\1",
    re.IGNORECASE,
)
_OPS_REVIEW_PIN = re.compile(r"ops-catalog:[a-z0-9_-]+@v[1-9][0-9]*#sha256:[0-9a-f]{64}")


def _review_target_is_verifiable(target: str) -> bool:
    value = target.strip()
    return bool(_OPS_REVIEW_PIN.fullmatch(value)) or all(
        _GIT_REVIEW_PIN.fullmatch(part.strip()) for part in re.split(r"[;+,]|\s+[&/]\s+", value)
    )

# The same internal listener as task association and initiative state.
_INTERNAL_URL = internal_url()


class InternalReviewRouteMissing(Exception):
    """BawtHub answered a plain-text 404: its build predates the internal review routes."""


async def _internal_post(path: str, json: dict) -> Any:
    async with httpx.AsyncClient(
        verify=shared_tls(),
        base_url=_INTERNAL_URL, timeout=TIMEOUT, auth=service_auth()
    ) as client:
        response = await client.post(path, json=json)
    # A missing route is the framework's text 404. The routes' own 404s
    # (task_not_found, review_not_found) are JSON and are real answers.
    content_type = response.headers.get("content-type", "")
    if response.status_code == 404 and "application/json" not in content_type:
        raise InternalReviewRouteMissing(path)
    return _json_body(response)


def _internal_error(error: httpx.HTTPStatusError) -> dict:
    """The HTTP error with BawtHub's stable ``code`` and ``details`` kept."""
    out = _http_error(error)
    try:
        body = error.response.json()
    except Exception:
        return out
    if isinstance(body, dict):
        for key in ("code", "details"):
            if body.get(key) is not None:
                out[key] = body[key]
    return out


def _internal_path(task_id: str, *parts: str) -> str:
    segments = [path_id(part) for part in (task_id, "reviews", *parts)]
    return "/internal/tasks/" + "/".join(segments)


@mcp.tool(
    name="tasks_reviews_list",
    access=Access.NOT_HISTORY,
    description="Task reviews, newest first; cursor paginates. Not response.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def list_task_reviews(
    task_id: str,
    limit: int = 20,
    cursor: str | None = None,
) -> dict:
    """Read a task's append-only review history, newest first.

    Args:
        task_id: Task ID (cuid) or shortId (e.g. "TASK-42").
        limit: Page size (default 20, capped at 50).
        cursor: Opaque next-page cursor from the previous response.

    Returns:
        The task-scoped review page and continuation cursor as returned by
        BawtHub, or an error dict. Reviews are separate from task response.
    """
    params = {"limit": str(max(1, min(limit, 50)))}
    if cursor is not None:
        params["cursor"] = cursor
    try:
        return await _api_get(f"/tasks/{path_id(task_id)}/reviews", params=params)
    except httpx.HTTPStatusError as error:
        return _http_error(error)


async def _review_task_refs(task_id: str) -> list[str]:
    """The reviewed task's cuid and shortId, so either form matches a delivery."""
    try:
        task = await _api_get(f"/tasks/{path_id(task_id)}")
    except Exception:
        logger.warning("review provenance: task %s unavailable", task_id, exc_info=True)
        return []
    if not isinstance(task, dict):
        return []
    return [ref for ref in (task.get("id"), task.get("shortId")) if isinstance(ref, str) and ref]


class ReviewFindingInput(TypedDict):
    # One structured review finding (TASK-1615). A comment, not a docstring:
    # a docstring would ship in every catalog read as a schema description.
    severity: Literal["BLOCKER", "SHOULD_FIX", "NIT", "QUESTION", "PRE_EXISTING"]
    title: str
    detail: str
    file: NotRequired[str | None]
    line: NotRequired[int | None]
    failure_scenario: NotRequired[str | None]


Resolution = Literal["FIXED", "DEFERRED", "WITHDRAWN"]


class FindingResolutionInput(TypedDict):
    # FIXED: revision, or DESIGN note without revision. DEFERRED: task (not
    # a Blocker); WITHDRAWN: reviewer acknowledgement.
    finding_id: str
    resolution: Resolution
    revision: NotRequired[str | None]
    task: NotRequired[str | None]
    note: NotRequired[str | None]


class FindingDeferralInput(TypedDict):
    # Scoped r2 evidence, not a resolution: a deferred Blocker stays OPEN.
    finding_id: str
    task: str
    scope_step: str


_FINDING_OPTIONAL = frozenset({"file", "line", "failure_scenario"})
_RESOLUTION_OPTIONAL = frozenset({"revision", "task", "note"})


def _present(entry: dict, optional: frozenset[str]) -> dict:
    # Strict-schema clients send every optional key, as null or "". Either
    # means absent; BawtHub rejects e.g. a task on a FIXED resolution.
    # Required keys pass through untouched, so BawtHub validates them.
    return {
        key: value for key, value in entry.items()
        if key not in optional or (value is not None and value != "")
    }


def _finding_payload(finding: ReviewFindingInput) -> dict:
    """BawtHub's wire shape. Validation stays in BawtHub, the one source of truth."""
    out = _present(dict(finding), _FINDING_OPTIONAL)
    if "failure_scenario" in out:
        out["failureScenario"] = out.pop("failure_scenario")
    return out


def _resolution_payload(resolution: FindingResolutionInput) -> dict:
    out = _present(dict(resolution), _RESOLUTION_OPTIONAL)
    out["findingId"] = out.pop("finding_id")
    return out


def _deferral_payload(deferral: FindingDeferralInput) -> dict:
    out = dict(deferral)
    out["findingId"] = out.pop("finding_id")
    out["scopeStep"] = out.pop("scope_step")
    return out


@mcp.tool(
    name="tasks_reviews_add",
    access=Access.NOT_HISTORY,
    description=(
        "Append review, not response/status. Author: own bot_id; retry: stable "
        "idempotency_key."
    ),
)
async def add_task_review(
    task_id: str,
    stage: Literal["DESIGN", "IMPLEMENTATION"],
    verdict: Literal["APPROVE", "APPROVE_WITH_CHANGES", "REQUEST_CHANGES", "COMMENT"],
    body: str,
    bot_id: str,
    target_revision: str | None = None,
    idempotency_key: str | None = None,
    findings: list[ReviewFindingInput] | None = None,
    rechecks_review_id: str | None = None,
    resolutions: list[FindingResolutionInput] | None = None,
    deferrals: list[FindingDeferralInput] | None = None,
) -> dict:
    """Append a review decision or comment without overwriting the executor response.

    Args:
        task_id: Task ID (cuid) or shortId (e.g. "TASK-42").
        stage: DESIGN or IMPLEMENTATION; design reviews can happen before REVIEW.
        verdict: APPROVE, APPROVE_WITH_CHANGES, REQUEST_CHANGES, or COMMENT.
        body: Non-empty review text; for an approval without notes use a short rationale.
        bot_id: Your own bot ID, sent as actor context, not as a review author field.
        target_revision: For code, the exact reviewed commit SHA(s). Put packet
            and patch digests in the body. For an ops catalog revision, use the
            same canonical tagged reference as FIXED.revision.
        idempotency_key: Stable key to safely retry the same submission.
        findings: Optional, in order (max 40). BLOCKER needs REQUEST_CHANGES
            and failure_scenario; line needs file.
        rechecks_review_id: Your r1's id; records this as its one r2 (signed turn, idempotency_key).
        resolutions: r2 resolutions for r1 findings; Blockers FIXED or WITHDRAWN before APPROVE.
            IMPLEMENTATION FIXED needs revision; DESIGN FIXED may instead use
            a 1-2000 character note without revision. Revision: bare 7-64 hex
            Git SHA or ops-catalog:<slug>@v<positive-version>#sha256:<64-hex>.
            Catalog evidence is format-validated, not existence-checked.
        deferrals: Signed r2 only (rechecks_review_id); finding_id, follow-up task,
            scope_step evidence. BawtHub validates evidence. COMMENT may defer
            a Blocker, which stays OPEN and still prevents APPROVE.

    Returns:
        The review receipt as returned by BawtHub, or an error dict. This does
        not change the task's status, description, response, or assignee.
        A recorded review is delivered to the task's owner (TASK-2056).
    """
    bot_id = settle_bot_id(bot_id)[0] or ""
    result = await _record_review(
        task_id, stage, verdict, body, bot_id, target_revision, idempotency_key,
        findings, rechecks_review_id, resolutions, deferrals,
    )
    if isinstance(result, dict) and not result.get("error"):
        if await notify_review_owner(task_id, bot_id, result):
            result = {**result, "ownerNotified": (
                "The task's owner was sent this verdict and text. Don't message them about it too."
            )}
        if (stage == "IMPLEMENTATION" and verdict in ("APPROVE", "APPROVE_WITH_CHANGES")
                and target_revision is not None and not _review_target_is_verifiable(target_revision)):
            return {**result, "targetRevisionWarning": (
                "Review recorded. For code approvals, set target_revision to the exact reviewed Git commit SHA(s); "
                "put packet and patch digests in the body."
            )}
    return result


#: Longest review text carried in the owner notice; the rest is one read away.
_CALLBACK_BODY_CHARS = 1500


def review_callback_message(task: dict, reviewer: str, review: dict) -> str:
    """The owner notice: verdict, target, finding counts, reviewer, review id and
    the review's text, so the reviewer needn't send a second message (TASK-4820)."""
    counts: dict[str, int] = {}
    findings = review.get("findings") or []
    for finding in findings:
        if isinstance(finding, dict):
            severity = str(finding.get("severity") or "finding").upper()
            counts[severity] = counts.get(severity, 0) + 1
    tally = ", ".join(f"{count} {name}" for name, count in sorted(counts.items())) or "no findings"
    ref = task.get("shortId") or task.get("id")
    stage = review.get("stage")
    target = review.get("targetRevision")
    body = str(review.get("body") or "").strip()
    cut = len(body) > _CALLBACK_BODY_CHARS
    if cut:
        body = body[:_CALLBACK_BODY_CHARS].rstrip() + "…"
    return (f"Review recorded on {ref}: {review.get('verdict')}"
            + (f" ({stage})" if stage else "")
            + (f" of {target}" if target else "")
            + f" by {reviewer}; {tally}. Review id {review.get('id')}."
            + (" Open it with tasks_reviews_list." if findings or cut or not body else "")
            + (f"\n\n{body}" if body else ""))


async def notify_review_owner(task_id: str, reviewer: str, review: dict) -> dict | None:
    """Durably tell the task's owner a review was recorded (TASK-2056).

    One delivery per review id (its idempotency key), skipped when the
    reviewer owns the task or the task has no owner. Never fails the review.
    """
    review_id = review.get("id")
    if not review_id:
        return None
    try:
        task = await _api_get(f"/tasks/{path_id(task_id)}")
        owner = str((task or {}).get("agentBotId") or "").strip().lower()
        if not owner or owner == reviewer.strip().lower():
            return None
        from .inter_bot_tools import _enqueue_durable

        return await _enqueue_durable(
            prefer_steer=True, auto=True, target_bot_id=owner,
            message=review_callback_message(task, reviewer, review),
            sender_bot_id=reviewer, max_tokens=None, temperature=0.7,
            timeout_seconds=300, idempotency_key=f"review-callback:{review_id}",
            project_id=None, task_id=task.get("shortId") or task_id,
            message_kind=None, metadata={"review_callback": {"review_id": review_id}},
            session_policy=None, reset_session_before_delivery=None,
            retain_history=None, reset_reason=None,
        )
    except Exception:
        logger.warning("Review callback failed for %s review %s", task_id, review_id, exc_info=True)
        return None


async def _record_review(
    task_id, stage, verdict, body, bot_id, target_revision, idempotency_key,
    findings, rechecks_review_id, resolutions, deferrals,
) -> dict:
    if not bot_id.strip():
        return {"error": "bot_id is required for review attribution"}
    recheck = rechecks_review_id is not None
    # Clients that fill every optional field send [] for "none"; that is not
    # a resolution list, so only a recheck keeps an empty one.
    if not recheck:
        resolutions = resolutions or None
        deferrals = deferrals or None
    if resolutions is not None and not recheck:
        return {"error": "resolutions need rechecks_review_id", "code": "invalid_review"}
    if deferrals is not None and not recheck:
        return {"error": "deferrals need rechecks_review_id", "code": "invalid_review"}
    if recheck and idempotency_key is None:
        return {"error": "a recheck needs idempotency_key", "code": "invalid_review"}
    payload = {"stage": stage, "verdict": verdict, "body": body}
    if target_revision is not None:
        payload["targetRevision"] = target_revision
    if idempotency_key is not None:
        payload["idempotencyKey"] = idempotency_key
    if findings is not None:
        payload["findings"] = [_finding_payload(finding) for finding in findings]
    # TASK-1249: models come from the caller's signed turn, never from
    # arguments or the body. A bad or foreign credential is refused.
    try:
        turn = signed_review_turn(bot_id)
    except BotAccessError as error:
        return {"error": error.code}
    if recheck and turn is None:
        # Checked before any request: an unsigned r2 could clear Blockers.
        return {"error": "recheck_requires_signed_turn", "code": "recheck_requires_signed_turn"}
    task_refs = await _review_task_refs(task_id) if turn is not None else []
    payload.update(await asyncio.to_thread(resolve_review_provenance, turn, task_refs, target_revision))
    if turn is None:
        try:
            return await _api_post(
                f"/tasks/{path_id(task_id)}/reviews", json=payload, headers=_headers(bot_id)
            )
        except httpx.HTTPStatusError as error:
            return _http_error(error)
    internal = {**payload, "actorBotId": bot_id}
    if recheck:
        path = _internal_path(task_id, rechecks_review_id, "recheck")
        internal["resolutions"] = [_resolution_payload(item) for item in resolutions or []]
        if deferrals is not None:
            internal["deferrals"] = [_deferral_payload(item) for item in deferrals]
    else:
        path = _internal_path(task_id)
    try:
        return await _internal_post(path, internal)
    except InternalReviewRouteMissing:
        if recheck:
            return {"error": "This BawtHub build cannot record rechecks yet",
                    "code": "recheck_unavailable"}
        # A BawtHub build from before the internal route still records a
        # signed review on its public route, as it did before slice 2.
        logger.info("internal review route missing; using the public route for %s", task_id)
        try:
            return await _api_post(
                f"/tasks/{path_id(task_id)}/reviews", json=payload, headers=_headers(bot_id)
            )
        except httpx.HTTPStatusError as error:
            return _http_error(error)
    except httpx.HTTPStatusError as error:
        return _internal_error(error)


@mcp.tool(
    name="tasks_reviews_resolve_finding",
    access=Access.NOT_HISTORY,
    description="Settle one non-Blocker finding: FIXED (revision), DEFERRED (task) or WITHDRAWN.",
)
async def resolve_review_finding(
    task_id: str,
    review_id: str,
    finding_id: str,
    resolution: Resolution,
    bot_id: str,
    revision: str | None = None,
    task: str | None = None,
    note: str | None = None,
) -> dict:
    """Settle one non-Blocker review finding outside a recheck. Needs a signed turn.

    Args:
        task_id: Task ID or shortId.
        review_id: Review holding the finding.
        finding_id: Finding to settle.
        resolution: IMPLEMENTATION FIXED needs revision; DESIGN FIXED also
            accepts a required note without revision. DEFERRED needs task;
            only the reviewer withdraws.
        bot_id: Your own bot ID.
        revision: Bare 7-64 hex Git SHA or canonical
            ops-catalog:<slug>@v<positive-version>#sha256:<64-hex-command-script-hash>.
            The case-sensitive slug matches [A-Za-z0-9][A-Za-z0-9._-]{0,127};
            only hex is lowercased. Format validation does not prove existence.
        task: Existing follow-up task.
        note: Reason; required for DESIGN FIXED without revision (1-2000 chars).

    Returns:
        The updated finding as returned by BawtHub, or an error dict.
    """
    if not bot_id.strip():
        return {"error": "bot_id is required for review attribution"}
    bot_id = settle_bot_id(bot_id)[0] or ""
    try:
        turn = signed_review_turn(bot_id)
    except BotAccessError as error:
        return {"error": error.code}
    if turn is None:
        return {"error": "resolve_requires_signed_turn", "code": "resolve_requires_signed_turn"}
    body: dict[str, Any] = {"actorBotId": bot_id, "resolution": resolution, "provenance": SIGNED_TURN}
    body.update(_present({"revision": revision, "task": task, "note": note}, _RESOLUTION_OPTIONAL))
    path = _internal_path(task_id, review_id, "findings", finding_id, "resolve")
    try:
        return await _internal_post(path, body)
    except InternalReviewRouteMissing:
        return {"error": "This BawtHub build cannot resolve findings yet",
                "code": "resolve_unavailable"}
    except httpx.HTTPStatusError as error:
        return _internal_error(error)
