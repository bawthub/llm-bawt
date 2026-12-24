"""Generic ops MCP tools (TASK-639).

Three tools, deliberately narrow so the agent surface stays stable as the
catalog grows:

* :func:`ops_list_operations` — discover what operations exist right now.
* :func:`ops_run` — invoke one by slug with validated args. Never accepts a
  raw command string; the executable command comes from the DB row.
* :func:`ops_job_status` — poll a running/terminal job.
* :func:`ops_quiesce_ack` — a held turn answers a quiesce steer (TASK-1233).

These tools do NOT own their own approval gating — the approval-aware
FastMCP interceptor (Slice E) evaluates a policy against every call before
the function runs. Until the interceptor is wired the tools remain
approval-agnostic: the operator can gate the same three tools via a
classic bridge-hook policy on ``ops_run``/``ops_job_status`` names.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Annotated, Any

from pydantic import Field

from ..ops.quiesce_prompts import FINISHED_DEFINITION, FINISHED_NOTE_RULE
from ..ops.approved_admission import dispatch_error_text, ops_run_receipt
from ..ops.service import OpsDispatchError
from ..task_turn_context import open_task_turn_context
from .approval_interceptor import current_approved_caller_context
from .registry import mcp
from .tool_access import Access
from .task_association import current_task_turn_capability, current_task_turn_context
from mcp.types import ToolAnnotations

logger = logging.getLogger(__name__)


_CONFIG_SINGLETON = None


def _get_ops_service():
    """Lazy accessor — resolve via a module-cached ``Config`` (the same
    singleton pattern as :mod:`profile_tools` and :mod:`storage`).

    ``get_service()`` is not usable here: the MCP server runs as its own
    process, so the FastAPI service singleton is never set in it and the
    accessor raises ``Service not initialized``.

    The ``Config`` must be cached, not constructed per call. The store cache
    in ``service.dependencies`` is keyed on ``id(config)``, so a fresh
    ``Config()`` each call misses the cache and rebuilds every ops store —
    re-running schema bootstrap DDL on every invocation, and (before the
    lock was made re-entrant) deadlocking the MCP event loop outright.
    Caching also avoids ``id()`` reuse aliasing a store to a dead config.
    """
    global _CONFIG_SINGLETON
    if _CONFIG_SINGLETON is None:
        from ..utils.config import Config

        _CONFIG_SINGLETON = Config()
    from ..service.dependencies import get_ops_service

    return get_ops_service(_CONFIG_SINGLETON)


# ---------------------------------------------------------------------------
# ops_list_operations
# ---------------------------------------------------------------------------

@mcp.tool(
    name="ops_list_operations",
    access=Access.NOT_HISTORY,
    description=(
        "List ops before ops_run; slug= gives its schema; include_disabled grants no run "
        "permission."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def ops_list_operations(include_disabled: bool = False, slug: str | None = None) -> dict:
    """List ops you can invoke via ``ops_run``: compact rows (args ``*`` =
    required). slug= returns that op's full row incl. args_schema."""
    ops = await asyncio.to_thread(_get_ops_service)
    rows = await asyncio.to_thread(ops.list_operations_for_agent, include_disabled=include_disabled)
    if slug is not None:
        match = next((row for row in rows if row["slug"] == slug), None)
        if match is None:
            return {"error": f"unknown or disabled operation: {slug}"}
        return {"operation": match}
    return {
        "operations": [_compact_operation(row) for row in rows],
        "total": len(rows),
        "detail": "ops_list_operations(slug=...) for description and args_schema",
    }


def _compact_operation(row: dict) -> dict:
    """TASK-1151: the catalog repeats ~15k chars of descriptions and schemas
    on every read; list rows keep what picks an operation, detail by slug."""
    schema = row.get("args_schema") or {}
    required = set(schema.get("required") or ())
    args = [name + ("*" if name in required else "") for name in (schema.get("properties") or {})]
    description = (row.get("description") or "").strip()
    summary = description.split(". ", 1)[0].split("\n", 1)[0]
    if len(summary) > 140:
        summary = summary[:139].rstrip() + "…"
    out = {"slug": row["slug"], "title": row.get("title"), "summary": summary,
           "risk_level": row.get("risk_level"), "category": row.get("category")}
    if args:
        out["args"] = args
    if row.get("enabled") is False:
        out["enabled"] = False
    return out


# ---------------------------------------------------------------------------
# ops_run
# ---------------------------------------------------------------------------

def _caller_provenance() -> dict[str, str]:
    """Who is running a directly allowed job, for the ``ops_jobs.caller_*`` columns.

    Read from the agent's signed per-turn capability on the contextvar stack,
    never from tool arguments: caller identity must not be forgeable through
    the public MCP schema. Returns ``{}`` when none is present (manual/generic
    MCP clients), leaving the columns null rather than guessing. Approved calls
    never reach this tool; ops admission records their provenance from the
    persisted approval row (TASK-1220).
    """
    try:
        # Raises (never returns None) when no capability is present.
        turn = open_task_turn_context(current_task_turn_capability())
    except Exception:  # noqa: BLE001 — provenance is best-effort, never fatal
        return {}
    return {
        "caller_bot_id": turn.bot_id or None,
        "caller_user_id": turn.user_id or None,
        "caller_turn_id": turn.turn_id or None,
        # Not a column: the session a direct quiesce job's receipt returns to.
        "caller_session_id": None if turn.identity_only else (turn.session_id or None),
    }


def _caller_instruction(ops, result: dict, bot_id: str | None) -> dict | None:
    """End-your-turn instruction while a quiesce job holds the caller's own
    bot (TASK-1233), else ``None``. Never fails the call: an ops_run whose job
    already exists must not read as an error an agent would retry."""
    from ..ops.models import JOB_QUIESCING
    from ..ops.quiesce import caller_instruction

    if result.get("state") != JOB_QUIESCING:
        return None
    try:
        return caller_instruction(ops.store.engine, result["id"], bot_id)
    except Exception:  # noqa: BLE001 - advisory; the job itself is unaffected
        logger.warning("quiesce caller instruction unavailable for %s", result.get("id"), exc_info=True)
        return None


@mcp.tool(
    name="ops_run",
    access=Access.NOT_HISTORY,
    description=(
        "Run a discovered op with validated args and idempotency_key. Approval/queued is not "
        "success; verify ops_job_status and target health. Never bypass a denial."
    ),
)
async def ops_run(
    operation: str,
    args: dict[str, Any] | None = None,
    idempotency_key: str | None = None,
) -> dict:
    """Run a catalogued operation.

    The agent supplies a slug + validated args — the executable command
    itself lives in the DB and is authored by the operator. Unknown args
    are rejected before any script runs.

    Args:
        operation: Operation slug (e.g. ``"llm-bawt.restart-app"``). Get
            valid slugs from ``ops_list_operations``.
        args: Arguments matching the operation's declared JSON Schema.
        idempotency_key: Optional stable key. A retry with the same key
            returns the pre-existing job without re-dispatching.

    Returns:
        Job metadata (`job_id`, optional `release_id`, state). Errors carry
        a machine-readable code; inspect it rather than retrying blindly.
    """
    if not operation or not isinstance(operation, str):
        raise ValueError("operation slug is required")
    if current_approved_caller_context() is not None:
        # An approved ops_run is admitted by the ops reconciler from the
        # persisted approval row, never replayed through this tool (TASK-1220).
        raise RuntimeError("[admission_owned] approved ops_run is admitted by the ops reconciler, not executed here")
    ops = await asyncio.to_thread(_get_ops_service)
    idem = (idempotency_key or "").strip() or uuid.uuid4().hex
    provenance = _caller_provenance()
    try:
        result = await asyncio.to_thread(
            ops.dispatch_job,
            operation_slug=operation,
            args={} if args is None else args,
            idempotency_key=idem,
            require_catalog_free=True,
            **provenance,
        )
    except OpsDispatchError as exc:
        # Surface a structured error the agent can parse. MCP tools
        # signal errors by raising; the caller sees a tool_result with
        # is_error=True and the message text.
        raise RuntimeError(dispatch_error_text(exc)) from exc
    instruction = await asyncio.to_thread(_caller_instruction, ops, result, provenance.get("caller_bot_id"))
    return ops_run_receipt(result, idem, caller_instruction=instruction)


# ---------------------------------------------------------------------------
# ops_job_status
# ---------------------------------------------------------------------------

#: Shortest job-id prefix ops_job_status resolves (TASK-2910).
JOB_PREFIX_MIN = 6


def _resolve_job_id(ops, job_id: str) -> str:
    """The full id for ``job_id``, or a unique prefix of it; else unchanged."""
    if ops.store.get_job(job_id) is not None or len(job_id) < JOB_PREFIX_MIN:
        return job_id
    matches = ops.store.job_ids_with_prefix(job_id)
    if len(matches) > 1:
        raise LookupError(f"job id prefix {job_id!r} matches more than one job; give more characters")
    return matches[0] if matches else job_id


@mcp.tool(
    name="ops_job_status",
    access=Access.NOT_HISTORY,
    description=(
        "Read-only ops job state and exit code; the reconciler records progress. job_id: "
        "full id or unique 6+ char prefix. output_tail_bytes: bounded output."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def ops_job_status(
    job_id: str,
    output_tail_bytes: int | None = None,
) -> dict:
    """Read a job's current status. A read only: the ops reconciler records
    progress, so ``observed_at`` vs ``last_reconcile_at`` shows how fresh it is.

    Args:
        job_id: Job id from a prior ``ops_run`` call, or a unique prefix of
            at least 6 characters (the short id bots quote).
        output_tail_bytes: When non-null, include the last N bytes of the
            job's combined stdout/stderr in the response. Default: omit.

    Returns:
        Full job metadata dict including ``state``, ``exit_code``,
        ``terminal`` flag, ``started_at`` / ``finished_at``, and
        ``output_tail`` when requested.
    """
    job_id = (job_id or "").strip()
    if not job_id:
        raise ValueError("job_id is required")
    ops = await asyncio.to_thread(_get_ops_service)
    job_id = await asyncio.to_thread(_resolve_job_id, ops, job_id)
    result = await asyncio.to_thread(
        ops.get_job_status,
        job_id,
        output_tail_bytes=output_tail_bytes,
        reconcile_if_active=False,
    )
    if result is None:
        raise LookupError(f"no job with id {job_id!r}")
    result["caller_instruction"] = await asyncio.to_thread(
        _caller_instruction, ops, result, _caller_provenance().get("caller_bot_id"))
    return result


# ---------------------------------------------------------------------------
# ops_job_cancel
# ---------------------------------------------------------------------------

@mcp.tool(
    name="ops_job_cancel",
    access=Access.NOT_HISTORY,
    description=(
        "Cancel a test-run job you submitted: queued ends now; running stops and frees its "
        "capacity; its receipt still arrives."
    ),
)
async def ops_job_cancel(job_id: str, reason: str | None = None) -> dict:
    """Cancel your own test-run job (TASK-2905): a queued one ends at once; a
    running one stops, its containers and test capacity are freed, and its
    receipt arrives as usual. Only the bot that submitted it may cancel.
    ``job_id`` may be a unique prefix of at least 6 characters."""
    job_id = (job_id or "").strip()
    if not job_id:
        raise ValueError("job_id is required")
    bot_id = _caller_provenance().get("caller_bot_id")
    if not bot_id:
        raise PermissionError("ops_job_cancel needs a signed bot turn")
    note = (reason or "").strip()[:200] or None
    ops = await asyncio.to_thread(_get_ops_service)
    job_id = await asyncio.to_thread(_resolve_job_id, ops, job_id)
    outcome, job = await asyncio.to_thread(ops.cancel_own_job, job_id, bot_id=bot_id, reason=note)
    if outcome == "missing":
        raise LookupError(f"no job with id {job_id!r}")
    if outcome == "not_cancellable":
        raise PermissionError("only test-run jobs can be cancelled with ops_job_cancel")
    if outcome == "not_yours":
        raise PermissionError("only the bot that submitted this test run can cancel it")
    return {"outcome": outcome, "job": job}


# ---------------------------------------------------------------------------
# ops_quiesce_ack
# ---------------------------------------------------------------------------

def _record_quiesce_ack(bot_id: str, turn_id: str, status: str, note: str | None) -> int | None:
    from ..ops.quiesce import record_ack

    return record_ack(_get_ops_service().store.engine, bot_id=bot_id, turn_id=turn_id,
                      status=status, note=note)


QuiesceAckStatus = Annotated[str, Field(description=(
    "finished|stopping|cannot_stop; definitions in the tool description. In doubt: stopping."))]
QuiesceAckNote = Annotated[str | None, Field(description=(
    "Required for finished: what wakes you next. stopping: where you stopped, what's next. "
    "cannot_stop: what you are waiting on."))]


@mcp.tool(
    name="ops_quiesce_ack",
    access=Access.NOT_HISTORY,
    # TASK-2121: the user required their "finished" definition verbatim here; this
    # is the one tool exempt from the 100-token cap.
    description=(
        "Answer the quiesce holding this turn: finished|stopping|cannot_stop, with a note. "
        "A stopping bot is resumed with its note, so it needs no wake-up of its own; "
        "a finished bot is not.\n"
        + FINISHED_DEFINITION + "\n" + FINISHED_NOTE_RULE
    ),
)
async def ops_quiesce_ack(status: QuiesceAckStatus, note: QuiesceAckNote = None) -> dict:
    """Answer a quiesce request for your current turn.

    An operation is waiting for your turn to end before it runs. ``"finished"``:
    nothing is left to resume (TASK-2121; the user's definition is in the catalog description), so you are
    not woken when the operation ends; it needs a ``note`` naming what wakes
    you next. ``"stopping"``: you pause mid-work and are resumed with your note, so
    you need no wake-up or message to yourself for it.
    ``"cannot_stop"``: you cannot stop safely; the note says why.

    Returns:
        ``{"recorded": true, "gate_id": ...}``.
    """
    from ..ops.quiesce import ACK_FINISHED, ACK_STATUSES, AckNoteRequired

    if status not in ACK_STATUSES:
        raise ValueError(f"status must be one of {list(ACK_STATUSES)}")
    if status == ACK_FINISHED and not (note or "").strip():
        raise AckNoteRequired(FINISHED_NOTE_RULE)
    # Identity comes only from the signed per-turn capability, never from args.
    turn = await asyncio.to_thread(current_task_turn_context)
    gate_id = await asyncio.to_thread(_record_quiesce_ack, turn.bot_id, turn.turn_id, status, note)
    if gate_id is None:
        raise LookupError("this turn is not held by an active quiesce")
    return {"recorded": True, "gate_id": gate_id}


# ---------------------------------------------------------------------------
# ops_catalog_edit (TASK-2630)
# ---------------------------------------------------------------------------

def _catalog_read(slug: str) -> dict:
    from ..ops.catalog_proposals import EDITABLE

    row = _get_ops_service().store.get_operation_by_slug(slug)
    if row is None or row.soft_deleted_at is not None:
        raise LookupError(f"no such operation: {slug}")
    return {"slug": row.slug, "version": row.version,
            "fields": {k: getattr(row, k) for k in sorted(EDITABLE)}}


def _catalog_propose(items: list, reason: str, bot_id: str, turn_id: str | None) -> dict:
    from ..ops import catalog_proposals

    return catalog_proposals.propose(_get_ops_service().store, items=items, reason=reason,
                                     proposed_by=bot_id, proposer_turn_id=turn_id)


@mcp.tool(
    name="ops_catalog_edit",
    access=Access.NOT_HISTORY,
    description=(
        "read an op's version and editable fields; propose one batch of exact changes for "
        "the user to approve. You never apply; stale needs re-read."
    ),
)
async def ops_catalog_edit(
    action: Annotated[str, Field(description="read|propose")],
    slug: Annotated[str | None, Field(description="read: the operation to read")] = None,
    items: Annotated[list[dict] | None, Field(description=(
        "propose: [{slug, expect_version, changes: {field: new value}}]; one batch"))] = None,
    reason: Annotated[str | None, Field(description="propose: one line the user sees")] = None,
) -> dict:
    """Propose ops catalog edits for the user to approve; you never apply them.

    ``read`` returns an operation's version and editable fields. ``propose``
    records one batch of exact changes against the versions you read; the user
    approves or rejects the whole batch. A moved version makes it stale:
    read again and propose again.
    """
    if action not in ("read", "propose"):
        raise ValueError("action must be read or propose")
    # Both actions need a signed bot turn: read returns full command scripts,
    # including disabled rows. Identity never comes from args.
    turn = await asyncio.to_thread(current_task_turn_context)
    if not turn.bot_id:
        raise PermissionError("catalog edits need a signed bot turn")
    if action == "read":
        if not slug:
            raise ValueError("read needs slug")
        return await asyncio.to_thread(_catalog_read, slug)
    result = await asyncio.to_thread(_catalog_propose, items or [], reason or "", turn.bot_id,
                                     turn.turn_id or None)
    result["next"] = ("The user approves in Approvals; the decision wakes you on this card. "
                      "Do not apply it yourself.")
    return result


__all__ = ["ops_list_operations", "ops_run", "ops_job_status", "ops_job_cancel", "ops_quiesce_ack",
           "ops_catalog_edit"]
