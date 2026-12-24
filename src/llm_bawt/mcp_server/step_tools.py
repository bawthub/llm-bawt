"""MCP tools for task step CRUD.

Imported by server.py to register the step tool group.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from .registry import mcp
from .tool_access import Access
from .task_step_types import (
    STEP_STATUS_GUIDE,
    StepStatus,
    TaskStepInput,
    normalize_step_inputs,
    step_status_error,
    validate_step_inputs,
    validate_step_updates,
)
from .task_api import (
    api_delete as _api_delete,
    api_get as _api_get,
    api_patch as _api_patch,
    api_post as _api_post,
    api_put as _api_put,
    count_by_status,
    headers as _headers,
    http_error as _http_error,
    path_id,
)

logger = logging.getLogger(__name__)

# TASK-1343: steps_set([]) used to delete every step silently when a caller
# meant to edit one. Clearing now needs an explicit clear=true.
EMPTY_STEPS_SET_ERROR = (
    "steps_set with an empty list would delete every step; nothing was changed. "
    "Pass clear=true to clear the checklist, or use steps_update to edit one step."
)


# Step writes answer with a compact receipt (TASK-1494): BawtHub returns whole
# step rows, outputs included, and the batch/replace routes return every step
# of the task, which reached 78k characters. The writer already holds what it
# wrote, so it gets back ids, titles, statuses and the task's status counts.

def _brief(step: Any) -> dict[str, Any]:
    if not isinstance(step, dict):
        return {"step": step}
    return {key: step.get(key) for key in ("id", "title", "status")}


def _receipt(task_id: str, touched: list, counts: dict[str, int] | None) -> dict[str, Any]:
    receipt: dict[str, Any] = {"task_id": task_id, "steps": [_brief(s) for s in touched]}
    if counts is not None:
        receipt["stepStatusCounts"] = counts
    return receipt


async def _fetched_counts(task_id: str) -> dict[str, int] | None:
    """The task's step status counts, or None if the read fails (the write already succeeded)."""
    try:
        task = await _api_get(f"/tasks/{path_id(task_id)}")
    except httpx.HTTPError:
        logger.debug("step receipt: status count read failed for %s", task_id, exc_info=True)
        return None
    steps = task.get("steps") if isinstance(task, dict) else None
    return count_by_status(steps) if isinstance(steps, list) else None

@mcp.tool(
    name="steps_update",
    access=Access.NOT_HISTORY,
    description=(
        "Patch step or batch (step_id required); nonempty updates overrides scalars. Status: "
        f"{STEP_STATUS_GUIDE}."
    ),
)
async def update_step(
    task_id: str,
    step_id: str | None = None,
    status: StepStatus | None = None,
    output: str | None = None,
    updates: list[dict] | None = None,
    bot_id: str | None = None,
) -> dict[str, Any]:
    """Update one step, or many steps in a single call.

    Call this as you work through each step:
    1. Set status="RUNNING" when you start the step.
    2. Set status="COMPLETED", output="what you did" when done.
    3. Set status="FAILED", output="error details" if it fails.
    4. Set status="SKIPPED", output="reason" to skip.

    BATCH: to update several steps at once (e.g. mark five steps COMPLETED),
    pass ``updates`` instead of the scalar args — one MCP call, one DB
    transaction, instead of N separate steps_update calls. Each entry needs
    ``step_id`` plus any of ``status``/``output``/``title``/``type``/
    ``file_path``. Steps not belonging to ``task_id`` are ignored.

    Valid statuses are exactly PENDING, RUNNING, COMPLETED, FAILED, SKIPPED
    (not IN_PROGRESS, DONE or BLOCKED); anything else is rejected before
    BawtHub is called.

    Args:
        task_id: Parent task ID (cuid) or shortId (e.g. "TASK-42").
        step_id: Step ID (cuid) (single-update mode).
        status: PENDING, RUNNING, COMPLETED, FAILED, or SKIPPED (single mode).
        output: Summary of what was done or error details (single mode).
        updates: List of dicts for batch mode, each {"step_id": ..., "status"?:
                 ..., "output"?: ..., ...}. Overrides the scalar args.
        bot_id: Your bot ID for activity attribution.

    Returns:
        A compact receipt: ``task_id``, ``steps`` (id/title/status of each
        updated step) and ``stepStatusCounts`` for the whole task. Outputs are
        not echoed. Error dict on failure.
    """
    if updates:
        logger.debug("MCP tool invoked: tools/update_step task=%s batch=%d", task_id, len(updates))
        validation_error = validate_step_updates(updates)
        if validation_error:
            return {"error": validation_error}
        norm: list[dict[str, Any]] = []
        for u in updates:
            entry: dict[str, Any] = {"stepId": u.get("step_id") or u.get("stepId")}
            for key in ("status", "output", "title", "type"):
                if u.get(key) is not None:
                    entry[key] = u[key]
            fp = u.get("file_path", u.get("filePath"))
            if fp is not None:
                entry["filePath"] = fp
            norm.append(entry)
        try:
            result = await _api_patch(
                f"/tasks/{path_id(task_id)}/steps",
                json={"updates": norm},
                headers=_headers(bot_id),
            )
        except httpx.HTTPStatusError as e:
            return _http_error(e)
        if not isinstance(result, list):
            return result if isinstance(result, dict) else {"result": result}
        ids = {entry["stepId"] for entry in norm}
        touched = [s for s in result if isinstance(s, dict) and s.get("id") in ids]
        return _receipt(task_id, touched, count_by_status(result))

    if not step_id:
        return {"error": "Provide step_id (single) or updates (batch)"}

    logger.debug("MCP tool invoked: tools/update_step task=%s step=%s status=%s", task_id, step_id, status)
    status_error = step_status_error(status, "status")
    if status_error:
        return {"error": status_error}
    body: dict[str, Any] = {}
    if status is not None:
        body["status"] = status
    if output is not None:
        body["output"] = output

    if not body:
        return {"error": "No fields to update"}

    try:
        result = await _api_patch(
            f"/tasks/{path_id(task_id)}/steps/{path_id(step_id)}",
            json=body,
            headers=_headers(bot_id),
        )
    except httpx.HTTPStatusError as e:
        return _http_error(e)
    if not isinstance(result, dict) or "error" in result:
        return result if isinstance(result, dict) else {"result": result}
    return _receipt(task_id, [result], await _fetched_counts(task_id))


@mcp.tool(
    name="steps_delete",
    access=Access.NOT_HISTORY,
    description=(
        "Permanently delete step_id or nonempty step_ids (batch wins). Prefer SKIPPED via "
        "steps_update to preserve the audit trail."
    ),
)
async def delete_step(
    task_id: str,
    step_id: str | None = None,
    step_ids: list[str] | None = None,
    bot_id: str | None = None,
) -> dict[str, Any]:
    """Delete one step, or many steps in a single call.

    WARNING: This permanently removes the step(s). Prefer setting status to
    SKIPPED via steps_update unless the step is genuinely a mistake — the
    audit trail is more useful than a silently-deleted row.

    BATCH: to remove several steps at once, pass ``step_ids`` instead of
    ``step_id`` — one MCP call and one DB transaction instead of N separate
    steps_delete calls. Ids not belonging to ``task_id`` are ignored. (To
    replace a task's entire checklist, prefer ``steps_set``.)

    Args:
        task_id: Parent task ID (cuid) or shortId.
        step_id: Step ID (cuid) to delete (single mode).
        step_ids: List of step IDs (cuids) to delete (batch mode). Overrides step_id.
        bot_id: Your bot ID for activity attribution.

    Returns:
        Confirmation dict, or error dict.
    """
    if step_ids:
        logger.debug("MCP tool invoked: tools/delete_step task=%s batch=%d", task_id, len(step_ids))
        try:
            return await _api_delete(
                f"/tasks/{path_id(task_id)}/steps",
                json={"stepIds": step_ids},
                headers=_headers(bot_id),
            )
        except httpx.HTTPStatusError as e:
            return _http_error(e)

    if not step_id:
        return {"error": "Provide step_id (single) or step_ids (batch)"}

    logger.debug(
        "MCP tool invoked: tools/delete_step task=%s step=%s",
        task_id,
        step_id,
    )
    try:
        return await _api_delete(
            f"/tasks/{path_id(task_id)}/steps/{path_id(step_id)}",
            headers=_headers(bot_id),
        )
    except httpx.HTTPStatusError as e:
        return _http_error(e)


@mcp.tool(
    name="steps_add",
    access=Access.NOT_HISTORY,
    description=f"Append titled steps (default PLAN/PENDING). Status: {STEP_STATUS_GUIDE}.",
)
async def add_steps(
    task_id: str,
    steps: list[TaskStepInput],
    bot_id: str | None = None,
) -> dict[str, Any]:
    """Add new steps to a task.

    Steps are appended after existing steps. Use when planning work
    or when you discover additional steps mid-execution.

    Args:
        task_id: Task ID (cuid) or shortId (e.g. "TASK-42").
        steps: List of step dicts. Each needs "title" (str).
               Optional: "type" (default "PLAN") and "status"
               (default "PENDING").
               Types: PLAN, READ_FILE, EDIT_FILE, CREATE_FILE,
               DELETE_FILE, RUN_COMMAND, SEARCH, ASK_USER, REVIEW.
               Statuses: PENDING, RUNNING, COMPLETED, FAILED, SKIPPED.
        bot_id: Your bot ID for activity attribution.

    Returns:
        A compact receipt: ``task_id``, ``steps`` (id/title/status of each
        created step) and ``stepStatusCounts`` for the whole task; or an
        error dict.
    """
    logger.debug("MCP tool invoked: tools/add_steps task=%s count=%d", task_id, len(steps))
    validation_error = validate_step_inputs(steps)
    if validation_error:
        return {"error": validation_error}
    try:
        result = await _api_post(
            f"/tasks/{path_id(task_id)}/steps",
            json=normalize_step_inputs(steps),
            headers=_headers(bot_id),
        )
    except httpx.HTTPStatusError as e:
        return _http_error(e)
    if not isinstance(result, list):
        return result if isinstance(result, dict) else {"result": result}
    return _receipt(task_id, result, await _fetched_counts(task_id))


@mcp.tool(
    name="steps_set",
    access=Access.NOT_HISTORY,
    description=(
        "Atomically replace ENTIRE checklist, deleting old steps; title required; [] needs "
        f"clear=true. Status: {STEP_STATUS_GUIDE}."
    ),
)
async def set_steps(
    task_id: str,
    steps: list[TaskStepInput],
    clear: bool = False,
    bot_id: str | None = None,
) -> dict[str, Any]:
    """Replace a task's ENTIRE step list in one atomic call.

    Deletes all existing steps and recreates them from ``steps``, reindexed
    from 0. This is the right tool for rewriting a checklist: instead of N
    steps_delete + M steps_add calls (a wall of tool invocations), set the whole
    plan in a single transaction. The task title/description are untouched.
    To change one step, use steps_update instead.

    Args:
        task_id: Task ID (cuid) or shortId (e.g. "TASK-42").
        steps: The full ordered list of step dicts. Each needs "title" (str);
               optional "type" (default "PLAN"), "status" (default "PENDING"),
               "output", "filePath".
               Types: PLAN, READ_FILE, EDIT_FILE, CREATE_FILE, DELETE_FILE,
               RUN_COMMAND, SEARCH, ASK_USER, REVIEW.
               Statuses: PENDING, RUNNING, COMPLETED, FAILED, SKIPPED.
        clear: Must be true to pass an empty ``steps`` list and delete every
               step. An empty list without it is refused, nothing changes.
        bot_id: Your bot ID for activity attribution.

    Returns:
        A compact receipt: ``task_id``, ``steps`` (id/title/status of every
        step, in order, after the replace) and ``stepStatusCounts``; or an
        error dict. A rejected replace leaves the existing steps untouched.
    """
    logger.debug("MCP tool invoked: tools/set_steps task=%s count=%d", task_id, len(steps))
    if not steps and not clear:
        return {"error": EMPTY_STEPS_SET_ERROR}
    validation_error = validate_step_inputs(steps)
    if validation_error:
        return {"error": validation_error}
    try:
        result = await _api_put(
            f"/tasks/{path_id(task_id)}/steps",
            json=normalize_step_inputs(steps),
            headers=_headers(bot_id),
        )
    except httpx.HTTPStatusError as e:
        return _http_error(e)
    if not isinstance(result, list):
        return result if isinstance(result, dict) else {"result": result}
    return _receipt(task_id, result, count_by_status(result))


@mcp.tool(
    name="steps_reorder",
    access=Access.NOT_HISTORY,
    description=(
        "Reorder existing steps, preserving IDs/outputs. Use the full nonempty unique "
        "step_ids list; foreign IDs ignored, omitted indices unchanged (ties possible)."
    ),
)
async def reorder_steps(
    task_id: str,
    step_ids: list[str],
    bot_id: str | None = None,
) -> dict[str, Any]:
    """Reorder existing steps without replacing their IDs, outputs or statuses.

    Supply the full list of step IDs in the desired order for an unambiguous
    checklist order. The existing server endpoint assigns listed IDs indices
    starting at zero, ignores IDs belonging to other tasks, and leaves omitted
    steps' indices unchanged. A partial list can therefore produce tied indices.

    Args:
        task_id: Parent task ID (cuid) or shortId (e.g. "TASK-42").
        step_ids: Nonempty list of unique, nonblank step IDs in desired order.
        bot_id: Your bot ID for activity attribution.

    Returns:
        Compact receipt with every resulting step's id/title/status in server
        order and stepStatusCounts. Outputs are not echoed. Error dict on failure.
    """
    if (
        not isinstance(step_ids, list)
        or not step_ids
        or any(not isinstance(step_id, str) or not step_id.strip() for step_id in step_ids)
    ):
        return {"error": "step_ids must be a nonempty list of nonblank step IDs"}
    if len(set(step_ids)) != len(step_ids):
        return {"error": "step_ids must contain unique step IDs"}
    logger.debug("MCP tool invoked: tools/reorder_steps task=%s count=%d", task_id, len(step_ids))
    try:
        result = await _api_post(
            f"/tasks/{path_id(task_id)}/steps/reorder",
            json={"stepIds": step_ids},
            headers=_headers(bot_id),
        )
    except httpx.HTTPStatusError as e:
        return _http_error(e)
    if not isinstance(result, list):
        return result if isinstance(result, dict) else {"result": result}
    return _receipt(task_id, result, count_by_status(result))
