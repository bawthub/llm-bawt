"""MCP tools for projects, activity, and formatted task context.

Imported by server.py to register the project/context tool group.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from .registry import mcp
from .tool_access import Access
from .task_reads import ReadBudget, ReadCursor, ReadOffset, ReadPath, ReadVersion, read_task
from mcp.types import ToolAnnotations
from .task_api import (
    API_PREFIX as _API_PREFIX,
    api_delete as _api_delete,
    api_get as _api_get,
    api_patch as _api_patch,
    api_post as _api_post,
    compact_project_list_payload as _compact_project_list_payload,
    get_client as _get_client,
    headers as _headers,
    http_error as _http_error,
    path_id,
)

logger = logging.getLogger(__name__)

@mcp.tool(
    name="projects_list",
    access=Access.NOT_HISTORY,
    description="List compact projects with task counts; projects_get returns full context and tasks.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def list_projects() -> list[dict] | dict:
    """List all agent projects with task counts.

    Returns projects sorted by most recently updated.
    Use get_project() for full details including tasks and context.

    Returns:
        Compact project rows with id, name, agentBotId, taskCount, and metadata.
        Use projects_get for full context prompt and tasks.
    """
    logger.debug("MCP tool invoked: tools/list_projects")
    try:
        return _compact_project_list_payload(await _api_get("/projects"))
    except httpx.HTTPStatusError as e:
        return _http_error(e)


@mcp.tool(
    name="projects_get",
    access=Access.NOT_HISTORY,
    description="Read project context and tasks by project ID (cuid).",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_project(
    project_id: str,
) -> dict:
    """Get a project's details including context prompt and all tasks.

    The contextPrompt contains project-specific instructions and
    conventions. Read this before working on tasks in the project.

    Args:
        project_id: Project ID (cuid).

    Returns:
        Project with name, description, contextPrompt, tasks
        (with steps and dependencies), and configuration.
    """
    logger.debug("MCP tool invoked: tools/get_project id=%s", project_id)
    try:
        return await _api_get(f"/projects/{path_id(project_id)}")
    except httpx.HTTPStatusError as e:
        return _http_error(e)


@mcp.tool(
    name="projects_create",
    access=Access.NOT_HISTORY,
    description=(
        "Create a project; context_prompt carries shared instructions and agent_bot_id is "
        "its assigned bot."
    ),
)
async def create_project(
    name: str,
    description: str | None = None,
    color: str = "#3b82f6",
    icon: str = "layers",
    context_prompt: str | None = None,
    agent_bot_id: str | None = None,
    bot_id: str | None = None,
) -> dict:
    """Create a new agent project.

    Projects group related tasks and carry a context prompt that agents
    read before working on tasks in the project.

    Args:
        name: Project name (required).
        description: Short description of the project's purpose.
        color: Hex color for the project badge (default "#3b82f6").
        icon: Lucide icon name for the project (default "layers").
        context_prompt: Instructions and conventions for agents working
                        on tasks in this project. Agents load this
                        automatically via get_task_context.
        agent_bot_id: Default bot assigned to new tasks in this project.
        bot_id: Your bot ID for activity attribution.

    Returns:
        Created project object with id, name, description, color,
        icon, contextPrompt, and agentBotId.
    """
    logger.debug("MCP tool invoked: tools/create_project name=%s", name)
    body: dict[str, Any] = {
        "name": name,
        "color": color,
        "icon": icon,
    }
    if description is not None:
        body["description"] = description
    if context_prompt is not None:
        body["contextPrompt"] = context_prompt
    if agent_bot_id is not None:
        body["agentBotId"] = agent_bot_id

    try:
        return await _api_post("/projects", json=body, headers=_headers(bot_id))
    except httpx.HTTPStatusError as e:
        return _http_error(e)


@mcp.tool(
    name="projects_update",
    access=Access.NOT_HISTORY,
    description="Patch provided project fields by project ID (cuid); omitted fields remain unchanged.",
)
async def update_project(
    project_id: str,
    name: str | None = None,
    description: str | None = None,
    color: str | None = None,
    icon: str | None = None,
    context_prompt: str | None = None,
    agent_bot_id: str | None = None,
    bot_id: str | None = None,
) -> dict:
    """Update an existing project. Only provided fields are changed.

    Args:
        project_id: Project ID (cuid) (required).
        name: Updated project name.
        description: Updated description.
        color: Updated hex color (e.g. "#ef4444").
        icon: Updated Lucide icon name (e.g. "folder", "code").
        context_prompt: Updated instructions for agents working on
                        tasks in this project.
        agent_bot_id: Updated default bot for new tasks.
        bot_id: Your bot ID for activity attribution.

    Returns:
        Updated project object, or error dict.
    """
    logger.debug("MCP tool invoked: tools/update_project id=%s", project_id)
    body: dict[str, Any] = {}
    if name is not None:
        body["name"] = name
    if description is not None:
        body["description"] = description
    if color is not None:
        body["color"] = color
    if icon is not None:
        body["icon"] = icon
    if context_prompt is not None:
        body["contextPrompt"] = context_prompt
    if agent_bot_id is not None:
        body["agentBotId"] = agent_bot_id

    if not body:
        return {"error": "No fields to update"}

    try:
        return await _api_patch(
            f"/projects/{path_id(project_id)}",
            json=body,
            headers=_headers(bot_id),
        )
    except httpx.HTTPStatusError as e:
        return _http_error(e)


@mcp.tool(
    name="projects_get_context",
    access=Access.NOT_HISTORY,
    description="Read only the project's name and instruction briefing, without its task list.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_project_context(
    project_id: str,
) -> str:
    """Get a project's context as a plain-text markdown briefing.

    Returns the project name and contextPrompt formatted as readable
    markdown. Use this for a lightweight read of project conventions
    when you don't need the full task list (which projects_get returns).

    Args:
        project_id: Project ID (cuid).

    Returns:
        Markdown text with the project name as an H1 heading and the
        contextPrompt under a "## Context" section, or ``{"error": ...}``
        if the project is not found.
    """
    logger.debug("MCP tool invoked: tools/get_project_context id=%s", project_id)
    client = _get_client()
    url = f"{_API_PREFIX}/projects/{path_id(project_id)}/context"
    try:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.text
    except httpx.HTTPStatusError as e:
        return json.dumps({"error": f"Could not fetch project context: HTTP {e.response.status_code}"})


@mcp.tool(
    name="projects_delete",
    access=Access.NOT_HISTORY,
    description="Permanently delete a project; its tasks remain but become unassigned.",
)
async def delete_project(
    project_id: str,
    bot_id: str | None = None,
) -> dict:
    """Delete an agent project.

    WARNING: This permanently deletes the project. Tasks in the project
    are NOT deleted — they become unassigned.

    Args:
        project_id: Project ID (cuid) (required).
        bot_id: Your bot ID for activity attribution.

    Returns:
        Confirmation dict {"ok": true}, or error dict.
    """
    logger.debug("MCP tool invoked: tools/delete_project id=%s", project_id)
    try:
        return await _api_delete(
            f"/projects/{path_id(project_id)}",
            headers=_headers(bot_id),
        )
    except httpx.HTTPStatusError as e:
        return _http_error(e)


# ---------------------------------------------------------------------------
# Activity Tool
# ---------------------------------------------------------------------------


def _compact_activity(row: dict[str, Any]) -> dict[str, Any]:
    """One event without its nested task/project objects (TASK-1534)."""
    out = {k: row.get(k) for k in ("id", "type", "actorType", "actorId", "meta", "createdAt")}
    task = row.get("task")
    if isinstance(task, dict) and task.get("shortId"):
        out["task"] = task["shortId"]
    project = row.get("project")
    if isinstance(project, dict) and project.get("name"):
        out["project"] = project["name"]
    return out


@mcp.tool(
    name="activity_get",
    access=Access.NOT_HISTORY,
    description="Read task/project change history; next_cursor pages, limit ≤100.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_activity(
    task_id: str | None = None,
    project_id: str | None = None,
    limit: int = 20,
    cursor: str | None = None,
) -> dict:
    """Get task/project change history, newest first.

    Status changes, assignments, field edits (task.updated meta.changes:
    small values as from/to, free text only as "changed"), dependencies,
    reviews, steps and dispatches.

    Args:
        task_id: Filter to one task, by TASK-N or cuid.
        project_id: Filter to a specific project ID (cuid).
        limit: Maximum entries to return (default 20, max 100).
        cursor: next_cursor from a previous call, for the next older page.
            Stable while new events arrive.

    Returns:
        Dict with "activities", "total" and "next_cursor" (null on the last page).
    """
    logger.debug("MCP tool invoked: tools/get_activity task=%s project=%s", task_id, project_id)
    params: dict[str, str] = {"limit": str(max(1, min(limit, 100)))}
    if task_id:
        params["taskId"] = task_id
    if project_id:
        params["projectId"] = project_id
    if cursor:
        params["cursor"] = cursor
    try:
        payload = await _api_get("/activity", params=params)
    except httpx.HTTPStatusError as e:
        return _http_error(e)
    rows = payload.get("activities") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return payload
    return {
        "activities": [_compact_activity(r) for r in rows if isinstance(r, dict)],
        "total": payload.get("total"),
        "next_cursor": payload.get("nextCursor"),
    }


# ---------------------------------------------------------------------------
# Context Tool
# ---------------------------------------------------------------------------


@mcp.tool(
    name="tasks_get_context",
    access=Access.NOT_HISTORY,
    description=(
        "Compact task/project briefing by cuid/TASK-N before work; excerpts marked, not full "
        "history. path=/task, /reviews or /project/contextPrompt opens lossless bounded "
        "detail. Follow next, then next_page; changed versions refuse splicing."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_task_context(
    task_id: str,
    path: ReadPath = None,
    offset: ReadOffset = 0,
    max_chars: ReadBudget = 8000,
    cursor: ReadCursor = None,
    version: ReadVersion = None,
) -> dict:
    """Read a bounded task/project briefing before starting work.

    Same summary and lossless detail contract as tasks_get, with project
    description/instructions included in the default briefing. This replaces
    the unbounded markdown string with a structured summary. Excerpts carry
    complete=false and an exact path, including oversized individual fields.
    Read paths /task, /task/steps/0/output, /reviews, /project/contextPrompt
    explicitly. Follow next (character offset + version) until next_offset is
    null; concatenate text, then decode JSON only when encoding=json. A changed
    version refuses continuation. Review pages also carry next_page.
    max_chars caps the complete serialized reply at 2000-8000 characters.
    No service activation or writes occur.
    """
    return await read_task(_api_get, task_id, tool="tasks_get_context", path=path,
                           offset=offset, max_chars=max_chars, cursor=cursor,
                           version=version, include_project=True)
