"""MCP tools for BawtHub task CRUD and dependency operations.

Imported by server.py to register the task tool group.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Any, Literal

import httpx
from pydantic import Field

from llm_bawt.bot_tags import BotTags

from .inter_bot_sender import set_identity_note, settle_bot_id
from .registry import mcp
from .tool_access import Access
from .task_association import associate_current_task
from .task_creation_credit import credit_human_request
from .task_reads import ReadBudget, ReadCursor, ReadOffset, ReadPath, ReadVersion, read_task
from .task_board_state import (
    _ARCHIVE,
    _FOCUS,
    FocusAction,
    FocusPosition,
    _focus_patch,
    _patch_error,
)
from .task_images import (
    LABELS_UNSUPPORTED as IMAGE_LABELS_UNSUPPORTED,
    UNSUPPORTED as IMAGE_EDIT_UNSUPPORTED,
    ImageEdit,
    ImageRefError,
    current_image_urls,
    image_edit,
    image_label_set,
    linked_turn_images,
    newly_added,
    resolve_image_refs,
    stored_urls,
)
from .task_step_types import (
    BLOCKED_DEFINITION,
    BLOCKED_GUIDE,
    CHECK_LINKS_DOC,
    SPEC_ARTIFACTS_DOC,
    TASK_STATUSES,
    WAITING_DEFINITION,
    CheckLinkInput,
    ReleaseComponent,
    SpecArtifactInput,
    TaskStepInput,
    WaitingOn,
    normalize_step_inputs,
    validate_step_inputs,
)
from .task_assignment_warning import busy_assignment_warning
from mcp.types import ToolAnnotations
from .task_api import (
    API_PREFIX as _API_PREFIX,
    NotJsonResponse,
    api_delete as _api_delete,
    api_get as _api_get,
    api_patch as _api_patch,
    api_post as _api_post,
    compact_task as _compact_task,
    compact_task_list_payload as _compact_task_list_payload,
    get_client as _get_client,
    headers as _headers,
    http_error as _http_error,
    json_body as _json_body,
    path_id,
)

logger = logging.getLogger(__name__)

#: TASK-2494: what an image on the card is for (task_images.IMAGE_ROLES).
ImageRole = Literal["requirement", "result", "history"]

# TASK-1555: lookup defaults sized for "find the one task to open", not a dump.
TASKS_LIST_DEFAULT_LIMIT = 10
TASKS_LIST_MAX_LIMIT = 25
SEMANTIC_DEFAULT_LIMIT = 10
SEMANTIC_MAX_LIMIT = 25

OUTCOME_MAX_CHARS = 400
OutcomeText = Annotated[
    str | None,
    Field(description=(
        "Shown as What changed: 1-3 plain sentences, max 400 chars, on what's "
        "different for the user. No task IDs, receipts, tests, file names or "
        "review steps; use response/check_links."
    )),
]


LABELS_UNSUPPORTED = "this BawtHub has no task labels yet"


def _outcome_error(outcome: str | None) -> dict | None:
    if outcome is not None and len(outcome) > OUTCOME_MAX_CHARS:
        return {"error": (
            f"outcome exceeds {OUTCOME_MAX_CHARS} characters. Keep What changed "
            "to 1-3 plain sentences; put technical details/test receipts in "
            "response and review steps in check_links."
        )}
    return None


def _task_status_docs(function):
    """Render the shared enum before FastMCP captures the function docstring."""
    function.__doc__ = (
        (function.__doc__ or "")
        .replace("{task_statuses}", ", ".join(TASK_STATUSES))
        .replace("{blocked_definition}", BLOCKED_DEFINITION)
        .replace("{waiting_definition}", WAITING_DEFINITION)
        .replace("{check_links_doc}", CHECK_LINKS_DOC)
        .replace("{spec_artifacts_doc}", SPEC_ARTIFACTS_DOC)
    )
    return function


@mcp.tool(
    name="tasks_list",
    access=Access.NOT_HISTORY,
    description=(
        "Rows; active work: tasks_board(q=). Literal q, project_id='none' "
        f"unassigned. status: {'|'.join(TASK_STATUSES)}. Omitted excludes DELETED. "
        "focused=true: ranked focus; archived=false hides archived; tasks_update "
        "edits both."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
@_task_status_docs
async def list_tasks(
    status: str | None = None,
    project_id: str | None = None,
    q: str | None = None,
    limit: int = TASKS_LIST_DEFAULT_LIMIT,
    focused: bool | None = None,
    archived: bool | None = None,
    detail: bool = False,
    label: str | None = None,
) -> dict:
    """List agent tasks with optional filters.

    Use this to find tasks by status, project, or keyword search.
    Returns tasks sorted by most recently updated, except focused=true, which
    returns the user's focus list in rank order (focusRank 1 first).
    Archived tasks are included unless archived=False.

    Args:
        status: One task status: {task_statuses}. No comma lists.
                Omitted or empty filter excludes DELETED.
        project_id: Filter to tasks in a specific project (cuid).
                    Use "none" for unassigned tasks.
        q: Search query - matches title, description, shortId and labels;
           label:name or label:"two words" in it asks for that label.
        limit: Maximum tasks to return (default 10, max 25).
        focused: True for focused tasks only, in focus order; False for
                 unfocused tasks only (the backlog). Combines with the other
                 filters. Change focus with tasks_update(focus=...).
        archived: True for archived (finished, off the board) tasks only;
                  False to leave them out. Change it with
                  tasks_update(archived=...).
        detail: True for detail rows (ids, project, timestamps, url and
                description/step/dependency counts) instead of lean rows.
        label: Only tasks with this label.

    Returns:
        Dict with "tasks", "total" (every match) and "more" (true when total
        exceeds the rows returned: narrow the filters).
        Each task is a lean row: shortId, title, status, priority,
        agentBotId, updatedAt and project name. Focused tasks also carry
        focusRank and focusedAt, archived tasks archivedAt, labeled tasks
        labels.
        Use tasks_get or tasks_get_context for compact briefings and explicit detail pages.
    """
    logger.debug(
        "MCP tool invoked: tools/list_tasks status=%s project=%s q=%s focused=%s archived=%s",
        status, project_id, q, focused, archived,
    )
    params: dict[str, str] = {
        "limit": str(max(1, min(limit, TASKS_LIST_MAX_LIMIT))),
        "sort": "focus" if focused else "updated",
    }
    if status:
        params["status"] = status
    if project_id:
        params["projectId"] = project_id
    if q:
        params["q"] = q
    if label:
        params["label"] = label
    filters = {
        param: (state, value)
        for param, state, value in (("focused", _FOCUS, focused), ("archived", _ARCHIVE, archived))
        if value is not None
    }
    for param, (_state, value) in filters.items():
        params[param] = "true" if value else "false"
    try:
        payload = await _api_get("/tasks", params=params)
    except httpx.HTTPStatusError as e:
        return _http_error(e)
    for param, (state, value) in filters.items():
        if not state.filter_applied(payload, value):
            # A BawtHub without the state ignores the filter and returns every
            # task; never present that as the filtered list.
            return {"error": f"{state.unsupported}; the {param}={str(value).lower()} list was not read."}
    if label and isinstance(payload, dict) and not payload.get("labelFilter"):
        return {"error": f"{LABELS_UNSUPPORTED}; the label={label!r} list was not read."}
    compact = _compact_task_list_payload(payload, detail=detail)
    if isinstance(compact, dict) and isinstance(compact.get("tasks"), list):
        total = compact.get("total")
        compact["more"] = isinstance(total, int) and total > len(compact["tasks"])
    return compact


BoardView = Literal["kanban", "status"]
#: BawtHub's UPDATED_WINDOWS ids (frontend/src/lib/taskBoard.ts). The board
#: falls back to its default for an unknown value, as the page does; the
#: schema rejects one up front and the reply-echo check below catches drift.
BoardUpdated = Literal["1h", "6h", "24h", "48h", "7d", "30d", "all"]
BoardRows = Literal["active", "all", "finished"]
BOARD_DEFAULT_LIMIT = 5
BOARD_MAX_LIMIT = 50
#: TASK-3929: finished rows are lean, so a whole busy day (about 140) fits one reply.
BOARD_FINISHED_LIMIT = 200
#: TASK-3532: the published schema carries no docstring Args, so a model saw a
#: bare optional enum and filled it on every call. Say "omit" in the schema.
#: TASK-3601: models still filled it on nearly every call, because the sibling
#: filters have an "all" value and this one had none. "ALL" is now the default.
BoardWaiting = Annotated[Literal["ALL", "RESTART", "RELEASE", "DECISION", "EXTERNAL"], Field(description=(
    "ALL (default) = the whole board. Any other value shows ONLY WAITING cards parked on that event."
))]


def _board_mismatch(reply: dict, asked: dict[str, str | None]) -> str | None:
    """An error when the board did not apply an arg it was given, else None."""
    for key, value in asked.items():
        if value and reply.get(key) != value:
            return (f"the board did not apply {key}={value!r} (it used {reply.get(key)!r}); "
                    "that board is not returned.")
    return None


@mcp.tool(
    name="tasks_board",
    access=Access.NOT_HISTORY,
    description=(
        "Start here for active work: q=<keyword>. Default 5 rows per open lane, including "
        "searches; counts stay whole. Completed/history cards require rows=all. \"What did "
        "you all do today\": rows=finished lists every card finished in 24h (or updated=) by "
        "bot; pass next as cursor. limit max 50 per lane. Args mirror the board URL."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def tasks_board(
    view: BoardView | None = None,
    updated: BoardUpdated | None = None,
    bot: str | None = None,
    q: str | None = None,
    project: str | None = None,
    priority: str | None = None,
    limit: int | None = None,
    rows: BoardRows | None = None,
    waiting: BoardWaiting = "ALL",
    cursor: str | None = None,
    label: str | None = None,
) -> dict:
    """The task board as data: the lanes BawtHub's /tasks/board lays out.

    TASK-1460: a thin forwarder to BawtHub's GET /api/tasks/board, which lays
    the board out with the page's own lane rules, so the same filters give
    the same lanes, cards and counts as the page with every column shown.
    Hiding a column is a browser preference the endpoint never sees, so a
    column the page hides by default (the status view's Cancelled) is
    included. The args are the board URL's params; a view or updated value
    the board did not apply is an error, never a silently different board.

    Args:
        view: "kanban" (default) or "status".
        updated: The Updated time filter (default 7d). Applies to windowed
                 lanes only.
        bot: Assigned bot slug.
        q: Search over TASK-ID, title, project name, bot and labels;
           label:name or label:"two words" in it asks for that label.
        project: Project id (cuid), or "none" for unassigned tasks.
        priority: One priority, e.g. HIGH.
        limit: Rows per lane (default 5, max 50); counts stay whole. With
               rows="finished", cards per page (default and max 200).
        rows: "active" sends cards only for open columns (kanban: Blocked,
              To do, Doing, Review); drawers and closed lanes (Backlog,
              Done, Archived) keep their counts with rowsOmitted. "all"
              sends every lane's cards, including completed/history matches.
              Default: "active", even when q is supplied.
              "finished" (TASK-3929) answers "what did you all do today":
              only cards finished in the window (`updated`, default 24h
              here), archived ones included, one lane per bot, no open lanes.
        waiting: "ALL" (default) for the whole board. Set only to list WAITING tasks parked on one
                 event (RESTART, RELEASE, DECISION or EXTERNAL); it hides
                 every other task. WAITING tasks sit in Doing (kanban)
                 or their own Waiting lane (status view).
        cursor: rows="finished" only: the previous reply's `next`.
        label: Only cards with this label.

    Returns:
        With rows="finished": total, archived (how many of total; the rest
        are the board's Done count), returned, next (only when more cards
        follow) and lanes, each a bot with shown and rows (shortId, title,
        finishedAt; status only when not COMPLETED). finishedAt is when the
        card entered its finished status, not its last edit; `approximate`
        marks a card with no recorded status change, which uses updatedAt.
        Otherwise:
        Dict with view, updated, q, filters, rows, now and lanes: every
        column in order, each followed by the drawers it shows (`in` names
        the column). Each lane has id, label, windowed, active, shown, older
        (left out by the time filter) and compact rows (shortId, title,
        status, priority, agentBotId, focusRank, archivedAt, updatedAt,
        blockedReason, labels; WAITING rows add waitingOn, waitingReason and
        waitingSince). Null and empty row fields are omitted; waitingReason
        is cut to about 120 chars (tasks_get has it whole).
        Use tasks_get_context for one task's description and steps.
    """
    rows_scope = rows or "active"
    finished = rows_scope == "finished"
    if cursor and not finished:
        return {"error": 'cursor pages rows="finished" only.'}
    waiting = None if not waiting or waiting == "ALL" else waiting
    params = {
        key: value
        for key, value in (
            ("view", view), ("updated", updated), ("bot", bot),
            ("q", q), ("project", project), ("priority", priority),
            ("waiting", waiting), ("cursor", cursor), ("label", label),
        )
        if value
    }
    default, most = (BOARD_FINISHED_LIMIT,) * 2 if finished else (BOARD_DEFAULT_LIMIT, BOARD_MAX_LIMIT)
    params["limit"] = str(max(1, min(default if limit is None else limit, most)))
    params["rows"] = rows_scope
    try:
        reply = await _api_get("/board", params=params)
    except httpx.HTTPStatusError as e:
        return _http_error(e)
    except NotJsonResponse as e:
        return {"error": str(e)}
    if not isinstance(reply, dict):
        return reply
    mismatch = _board_mismatch(reply, {"view": view, "updated": updated})
    if mismatch:
        return {"error": mismatch}
    if label and not (reply.get("filters") or {}).get("label"):
        return {"error": f"{LABELS_UNSUPPORTED}; that board is not returned."}
    if finished:
        if reply.get("next"):
            reply["note"] = (
                f"INCOMPLETE: {reply.get('returned')} of {reply.get('total')} cards are here. "
                "Call again with the same arguments plus cursor=next for the rest."
            )
        return reply
    if waiting and (reply.get("filters") or {}).get("waiting") != waiting:
        return {"error": f"the board did not apply waiting={waiting!r}; that board is not returned."}
    if rows_scope == "active" and reply.get("rows") != rows_scope:
        # A BawtHub build before TASK-1555 ignores rows and sends every card.
        reply["note"] = f"this BawtHub build ignores rows={rows_scope}; every lane's cards are included."
    if waiting:
        matched = sum(
            lane.get("shown") or 0 for lane in reply.get("lanes") or [] if isinstance(lane, dict)
        )
        reply["filtered"] = (
            f"Filtered to WAITING on {waiting}: {matched} task(s). This is NOT the whole board; "
            'call again with waiting="ALL" for it.'
        )
    _note_empty_board(reply, {"q": q, "bot": bot, "project": project, "priority": priority, "waiting": waiting, "label": label})
    return _compact_board(reply)


def _note_empty_board(reply: dict, filters: dict[str, Any]) -> None:
    """TASK-3528: say plainly when nothing matched, so a model stops re-polling.

    A model handed an all-zero board kept calling it with small variations of
    the same narrowing filters (one run passed waiting=EXTERNAL every time).
    The result is final: name the filters that narrowed it and the next move.
    """
    lanes = reply.get("lanes")
    if not isinstance(lanes, list) or not lanes:
        return
    if any(
        not isinstance(lane, dict) or lane.get("rows") or lane.get("shown") or lane.get("older")
        for lane in lanes
    ):
        return
    applied = [f"{key}={value!r}" for key, value in filters.items() if value]
    if applied:
        hint = (
            f"No tasks match {', '.join(applied)}. This answer is final; calling again "
            "with similar filters returns the same. Drop the narrowing filters "
            "(waiting in particular) only if you need them gone, otherwise "
            "answer or act without a task."
        )
    else:
        hint = "The board is empty: this installation has no tasks. Answer or act without one."
    reply["empty"] = hint


BOARD_WAITING_REASON_CHARS = 120


def _compact_row(row: Any) -> Any:
    if not isinstance(row, dict):
        return row
    out = {k: v for k, v in row.items() if v not in (None, "", [], {})}
    reason = out.get("waitingReason")
    if isinstance(reason, str) and len(reason) > BOARD_WAITING_REASON_CHARS:
        out["waitingReason"] = reason[:BOARD_WAITING_REASON_CHARS - 1].rstrip() + "…"
    return out


def _compact_board(reply: dict) -> dict:
    """TASK-2249: board rows drop null/empty fields and cap waitingReason."""
    lanes = reply.get("lanes")
    if not isinstance(lanes, list):
        return reply
    reply["lanes"] = [
        {**lane, "rows": [_compact_row(r) for r in lane["rows"]]}
        if isinstance(lane, dict) and isinstance(lane.get("rows"), list) else lane
        for lane in lanes
    ]
    return reply


@mcp.tool(
    name="tasks_search_semantic",
    access=Access.NOT_HISTORY,
    description=(
        "Semantic task search by concept; try tasks_board(q=) first. mode reports keyword "
        "fallback. Exact filters: tasks_list."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def search_tasks_semantic(
    query: str,
    limit: int = SEMANTIC_DEFAULT_LIMIT,
) -> dict:
    """Find tasks by meaning, not just keywords (semantic / vector search).

    Ranks tasks by how close their content is to your query using embeddings,
    so "auth is broken" surfaces a task titled "login returns 500" even with no
    shared words. Prefer this over ``tasks_list(q=...)`` when you're looking for
    related work by concept; use ``tasks_list`` when you need exact status/project
    filters or a literal substring match.

    Searches across BOTH the task's title+description and its completed-work
    response, returning whichever is the closer match. If the embedding service
    is unavailable it transparently degrades to a keyword scan (``mode`` tells
    you which ran).

    Args:
        query: Natural-language description of what you're looking for.
        limit: Maximum tasks to return (default 10, max 25).

    Returns:
        Dict with:
          - ``mode``: "semantic" (vector search) or "keyword" (fallback).
          - ``results``: ranked list of compact task rows, each with id,
            shortId, title, descriptionChars, status, priority, projectId,
            and ``score`` (cosine similarity in [0,1], higher = closer; 0 for
            keyword-fallback rows).
        Use tasks_get_context for one task's description, response and steps.
    """
    logger.debug("MCP tool invoked: tools/search_tasks_semantic q=%s limit=%s", query, limit)
    if not query or not query.strip():
        return {"error": "query is required"}
    body = {"query": query, "limit": max(1, min(limit, SEMANTIC_MAX_LIMIT))}
    try:
        payload = await _api_post("/tasks/search/semantic", json=body)
    except httpx.HTTPStatusError as e:
        return _http_error(e)
    return _without_descriptions(payload)


def _without_descriptions(payload: Any) -> Any:
    """TASK-1555: semantic rows carry the full description; send its length."""
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        return payload
    results = []
    for row in payload["results"]:
        if isinstance(row, dict) and "description" in row:
            row = dict(row)
            row["descriptionChars"] = len(str(row.pop("description") or ""))
        results.append(row)
    return {**payload, "results": results}


@mcp.tool(
    name="tasks_get",
    access=Access.NOT_HISTORY,
    description=(
        "Compact task by cuid/TASK-N: owner/blocker, current response, recent steps/reviews. "
        "Not full history. path=/task or /task/steps/0/output opens lossless bounded detail. "
        "Follow next, then next_page; changed versions refuse splicing."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_task(
    task_id: str,
    path: ReadPath = None,
    offset: ReadOffset = 0,
    max_chars: ReadBudget = 8000,
    cursor: ReadCursor = None,
    version: ReadVersion = None,
) -> dict:
    """Read a bounded task summary or a lossless detail page.

    Default: owner/status/blocker, description/current response excerpts, current
    and recent steps, recent reviews and exact detail paths. Excerpts are marked.
    path is a JSON pointer under /task, /reviews or /project; e.g.
    /task/description or /task/steps/0/output. /task pages the complete raw task.
    Details return text (encoding=text or json), total_chars, next_offset and a
    next call carrying the version guard. Follow next before joining text; a
    changed version requires restarting at offset 0. /reviews also returns
    next_page for the next backend review page, after reading all current chunks.
    max_chars bounds the whole serialized reply (clamped to 2000-8000), not just
    source text. offset counts characters. cursor applies only to /reviews.
    No unbounded full-history mode exists; complete detail stays retrievable.
    """
    return await read_task(_api_get, task_id, tool="tasks_get", path=path,
                           offset=offset, max_chars=max_chars, cursor=cursor, version=version)


@mcp.tool(
    name="tasks_associate_current",
    access=Access.NOT_HISTORY,
    description=(
        "Link trusted turn when actually working a task, never from a mention. Supply cuid "
        "or TASK-N; unsupported context fails closed."
    ),
)
async def associate_task_to_current_turn(task_id: str) -> dict:
    """Associate the trusted current chat session and exact turn to a task.

    Call this when you actually begin or resume work on an existing task during
    ordinary chat. Supply only the task ID (cuid) or shortId; the server obtains the
    session, turn, trigger-message, bot, and user identifiers from a signed
    current-turn capability. Never infer association merely because TASK-N text
    appears in a prompt, quote, or negative reference.

    This capability is currently available on Claude SDK/proxy turns. Calls from
    a harness without trusted request-local MCP headers fail closed.
    """
    logger.debug("MCP tool invoked: tasks_associate_current id=%s", task_id)
    try:
        return await associate_current_task(task_id)
    except httpx.HTTPStatusError as error:
        return _http_error(error)
    except (httpx.HTTPError, ValueError) as error:
        # Callers may already have saved the task: always answer, never raise.
        return {"error": str(error) or type(error).__name__}


@mcp.tool(
    name="tasks_update",
    access=Access.NOT_HISTORY,
    description=(
        "Patch. Done → REVIEW: the app tells the coordinator, who closes COMPLETED. "
        "NEEDS_USER + check_links: only the user can act. BUG is "
        "human-locked. BLOCKED (rare) needs blocked_reason: what the user must "
        "do/decide; rules in tasks_create. Own bot_id fills missing owner; "
        "associate_current_turn links work and its images."
    ),
    published_fields=(
        "task_id", "title", "description", "priority", "focus", "archived",
        "status", "response", "outcome", "waiting_on", "waiting_reason",
        "blocked_reason", "associate_current_turn", "bot_id", "agent_bot_id", "coordinator_bot_id", "add_image_urls",
        "image_role", "image_captions", "replace_current_results", "check_links",
        "add_spec_artifacts", "release", "release_components", "add_labels", "remove_labels",
    ),
)
@_task_status_docs
async def update_task(
    task_id: str,
    status: str | None = None,
    response: str | None = None,
    model_id: str | None = None,
    title: str | None = None,
    description: str | None = None,
    outcome: OutcomeText = None,
    priority: str | None = None,
    planned: bool | None = None,
    project_id: str | None = None,
    agent_bot_id: str | None = None,
    coordinator_bot_id: str | None = None,
    bot_id: str | None = None,
    associate_current_turn: bool = False,
    blocked_reason: str | None = None,
    waiting_on: WaitingOn | None = None,
    waiting_reason: str | None = None,
    check_links: list[CheckLinkInput] | None = None,
    focus: Annotated[
        FocusAction | None,
        Field(description="User's focus list: on (default bottom; a focused task stays put) or off."),
    ] = None,
    focus_position: Annotated[
        FocusPosition | None,
        Field(description="Place in the focus list; implies focus on."),
    ] = None,
    focus_anchor: Annotated[
        str | None,
        Field(description="Task cuid/TASK-N for before/after; must be focused."),
    ] = None,
    archived: Annotated[
        bool | None,
        Field(description="True takes a finished task off the board; false restores it."),
    ] = None,
    add_image_urls: list[str] | None = None,
    remove_image_urls: list[str] | None = None,
    attach_turn_images: bool = True,
    image_role: ImageRole | None = None,
    image_captions: dict[str, str] | None = None,
    replace_current_results: bool = False,
    add_spec_artifacts: list[SpecArtifactInput] | None = None,
    remove_spec_artifacts: list[str] | None = None,
    release: Annotated[
        str | None,
        Field(description='"next" or a name; moves a planned tag. "none" untags.'),
    ] = None,
    release_components: Annotated[
        list[ReleaseComponent] | None,
        Field(description="Images it changes (llm-bawt: app, agent-bridge, ops-worker)."),
    ] = None,
    hold: bool = False,
    add_labels: list[str] | None = None,
    remove_labels: list[str] | None = None,
) -> dict:
    """Update a task's fields. Only provided fields are changed.

    Common patterns:
    - Start work: status="IN_PROGRESS", model_id="claude-opus-4-6"
    - Finished work: status="REVIEW", with review (Tier 0: self-check),
      attributable commit (pushed only if the work calls for it) and
      test/live check in response. BawtHub
      tells the card's coordinator, who verifies them and closes
      status="COMPLETED"; don't message the coordinator too.
    - Only the user can take the next step: status="NEEDS_USER",
      check_links=[...], outcome="Plain-language change"
    - Report failure: status="FAILED", response="What went wrong"

    Images: attach every relevant image from the conversation (screenshots,
    mockups, error captures). Images reach every bot that works the task;
    don't make them re-capture with Playwright. Linking the current turn
    attaches that message's own images automatically.

    Started work has an owner: moving an unowned task to PLANNING, IN_PROGRESS,
    WAITING, REVIEW or NEEDS_USER makes you its owner. An owned task never changes hands
    that way; pass agent_bot_id only to deliberately hand it to a different bot.

    IMPORTANT: NEEDS_USER is only for a step or decision that needs the user
    in person, and needs check_links; it shows the card on their Home.
    Leave incomplete work open with its blocker recorded. No agent may move
    a task out of BUG status.

    BUG status is human-locked: you may SET a task to BUG (to flag a defect for
    the user), but you CANNOT move a task OUT of BUG — the server rejects such
    transitions from agents. Only a human can clear BUG status.

    {blocked_definition} Example: status="BLOCKED", blocked_reason="Approve
    the shared-DB migration, then ship." While BLOCKED, blocked_reason alone
    updates the reason.

    {waiting_definition} Example: status="WAITING", waiting_on="RESTART",
    waiting_reason="App restart that loads the new title worker." While
    WAITING, either field alone updates it; waitingSince is kept.

    Focus is the user's ordered list of work they chose to get done. When
    they say "focus X", "put Y first" or "drop Z", set it here in one call:
    any bot or user may, and BawtHub records who did. Examples: focus="on" (append at the
    bottom), focus_position="top", focus_position="after",
    focus_anchor="TASK-42", focus="off". A task that is or becomes
    COMPLETED/FAILED/CANCELLED/DELETED can't be focused (409); the server also
    clears focus when a task finishes. A 409 includes "focused", the current
    order, so you can re-anchor. Read the list with tasks_list(focused=True).

    Archive takes Done tasks off the board when the user says "archive the
    done tasks": archived=True works only when the task is or becomes
    COMPLETED/FAILED/CANCELLED (otherwise 400; 409 if its status changed
    meanwhile, so re-read before retrying); reopening or deleting a task
    unarchives it. Archived tasks stay in tasks_list unless archived=False.

    Args:
        task_id: Task ID (cuid) or shortId (e.g. "TASK-42").
        status: New task status: {task_statuses}. You may set BUG,
                but cannot transition a task out of BUG (human-only).
        response: Summary text - your final answer / work output.
        model_id: Model identifier (e.g. "claude-opus-4-6").
        title: Updated task title.
        description: Updated description / spec.
        outcome: Plain-language behavior change for a non-engineer (1-3
                 sentences, no file names/checklists). Draft when planning;
                 overwrite with what actually shipped at REVIEW/COMPLETED.
        priority: URGENT, HIGH, MEDIUM, LOW, or NONE.
        planned: True after writing spec + steps.
        project_id: Move task to a different project (cuid).
        agent_bot_id: Assign task to a specific bot; "" explicitly unassigns,
                      while None leaves ownership unchanged. Assigning hands
                      the card to that bot (see handoff in the result); don't
                      also message it. Defaults to you when you start an unowned
                      task. Explicitly unassigning while entering REVIEW is
                      rejected.
        coordinator_bot_id: The coordinator that checks the card when it
                      reaches REVIEW. Leave it out unless the user or the
                      card names one: the app gives the card to the
                      coordinator with the fewest open cards when a bot is
                      assigned, and it stays. "" picks again.
        bot_id: YOUR bot ID (the actor) for activity attribution. Never pass
                another bot's id.
        associate_current_turn: Also link this trusted current chat turn to the
                task. Use when claiming/starting ordinary-chat work. The server
                supplies all correlation IDs; unsupported harnesses fail closed.
        blocked_reason: What the user must do or decide. Required with
                        status="BLOCKED"; rejected unless the task is or becomes
                        BLOCKED. Cleared automatically when the task leaves BLOCKED.
        waiting_on: RESTART, RELEASE, DECISION or EXTERNAL. Required with
                    status="WAITING"; rejected unless the task is or becomes
                    WAITING. Cleared when the task leaves WAITING.
        waiting_reason: The event that releases a WAITING task. Same rules
                        as waiting_on.
        check_links: {check_links_doc}
        add_spec_artifacts: {spec_artifacts_doc} Adds to the list; an id
                  already listed gets the new revision/caption.
        remove_spec_artifacts: Playground ids (pg_...) to drop from the spec.
        focus: "on" or "off". "on" without a position puts an unfocused task
               at the bottom and leaves a focused task where it is.
        focus_position: "top", "bottom", "before" or "after"; implies "on".
        focus_anchor: Task (cuid or TASK-N) to place before/after; it must
                      be focused itself.
        archived: True archives a finished task; False unarchives it.
                  Combines with status in the same update.
        add_image_urls: Images to attach: chat upload ids (ma_...) or upload
                  URLs. Unknown ids are refused. Already attached = no-op.
        remove_image_urls: Images to detach, same forms. Missing = no-op.
                  Only the change is sent, so images someone else attaches
                  meanwhile are kept.
        attach_turn_images: With associate_current_turn, also attach the
                  images on the message that started this turn (default True;
                  listed in turnImagesAttached). False opts out.
        image_role: What add_image_urls are for: "requirement" (spec,
                  reference, bug capture), "result" (current acceptance
                  evidence) or "history". Naming an attached image relabels it.
                  Unlabelled images show as Unsorted.
        image_captions: Short caption per image ref, saying what and state:
                  e.g. "Task card, phone 390px, dev" or "Menu open, desktop,
                  house preview". Never call a preview dev acceptance.
                  "" clears.
        replace_current_results: Start a new acceptance round: current
                  results not labelled "result" in this call move to History.
                  Nothing is removed. Without it, a new result joins the
                  current set.
        release: Tag this card to a release ("next" or its name, e.g.
                 "v0.1.144"); tagging again adds components. Another planned
                 release moves the card there, components included. "none"
                 takes it off planned releases; shipped ones stay as history.
        release_components: Components it changes in that release.
        hold: With agent_bot_id, assign without handing the card over
              (deliberately parked; it is not delivered later either).
        add_labels: Free-form labels to put on the card, any words; case and
                  extra spaces don't matter. Reuse one already in use where it
                  fits. Labels you don't name stay.
        remove_labels: Labels to take off. Missing = no-op.

    Returns:
        Compact updated task summary, or error dict. Use tasks_get for full detail.
        handoff, when this call assigned a bot: delivered, queued_behind
        (delivered when that bot's current card ends), already_on_it (its
        running turn or your message covers the card), held or failed.
    """
    if error := _outcome_error(outcome):
        return error
    logger.debug("MCP tool invoked: tools/update_task id=%s status=%s", task_id, status)
    if image_role is not None and not add_image_urls:
        return {"error": "image_role labels add_image_urls; name the images to label there"}
    focus_body, focus_error = _focus_patch(focus, focus_position, focus_anchor)
    if focus_error:
        return {"error": focus_error}
    bot_id, other = settle_bot_id(bot_id)
    if other and agent_bot_id is None:
        set_identity_note(f"bot_id is always you ({bot_id}); recorded under you and not assigned "
                          f"to {other}. Use agent_bot_id to hand the card over.")
    body = _given(
        status=status, response=response, modelId=model_id, title=title, description=description,
        outcome=outcome, priority=priority, planned=planned, projectId=project_id,
        blockedReason=blocked_reason, waitingOn=waiting_on, waitingReason=waiting_reason,
        checkLinks=check_links, focus=focus_body, archived=archived,
        # TASK-3558: applied to the stored list under the row lock.
        specArtifactsAdd=add_spec_artifacts or None, specArtifactsRemove=remove_spec_artifacts or None,
        replaceResults=replace_current_results or None,
        labelsAdd=add_labels or None, labelsRemove=remove_labels or None,
        hold=True if hold and agent_bot_id else None,
    )
    # Unnamed, BawtHub decides the owner under its row lock: a bot starting an
    # unowned card gets it (TASK-2244, TASK-4591).
    if agent_bot_id is not None:
        body["agentBotId"] = agent_bot_id or None  # "" unassigns
    if coordinator_bot_id is not None:
        body["coordinatorBotId"] = coordinator_bot_id or None

    turn_urls, turn_error = await linked_turn_images(associate_current_turn, attach_turn_images)
    try:
        image_body, edit = await _image_changes(
            task_id, add_image_urls, remove_image_urls, turn_urls, image_role, image_captions)
    except ImageRefError as error:
        return {"error": str(error)}
    except httpx.HTTPStatusError as error:
        return _http_error(error)
    body.update(image_body)

    tagged: dict | None = None
    if release or release_components:  # An empty value is a field left blank, not a tag.
        tagged = await _tag_release(task_id, release, release_components or [])
        if "error" in tagged:
            return tagged
    if not body:
        if not associate_current_turn:
            return tagged or {"error": "No fields to update"}
        association = await associate_task_to_current_turn(task_id)
        if tagged:
            return {**tagged, "currentTurnAssociation": association}
        return _turn_images(association, [], turn_error)

    try:
        updated = await _api_patch(f"/tasks/{path_id(task_id)}", json=body, headers=_headers(bot_id))
    except httpx.HTTPStatusError as error:
        return _update_failed(_patch_error(error), tagged, refused=error.response.status_code < 500)
    except (httpx.HTTPError, ValueError) as error:
        if tagged is None:
            raise
        return _update_failed({"error": str(error) or type(error).__name__}, tagged, refused=False)
    if not isinstance(updated, dict):
        return updated
    result = _update_result(updated, body, edit)
    if tagged is not None:
        result["updated"] = sorted([*result["updated"], "release"])
        result["release"] = _release_receipt(tagged)
    if isinstance(updated.get("handoff"), dict):
        result["handoff"] = updated["handoff"]
    elif agent_bot_id and (warning := await busy_assignment_warning(_api_get, agent_bot_id, updated)):
        result["assignmentWarning"] = warning
    if associate_current_turn:
        result["currentTurnAssociation"] = await associate_task_to_current_turn(
            str(updated.get("shortId") or task_id))
    attached = [url for url in turn_urls if url in edit.fresh] if edit and edit.landed(updated) else []
    return _turn_images(result, attached, turn_error)


def _assignable(bot: str) -> bool:
    """Whether a card may go to a bot named by mistake: known and not private."""
    tags = BotTags().snapshot()
    return tags.available and bot in tags.known_bots and bot not in tags.private_bots


def _given(**fields: Any) -> dict[str, Any]:
    """The fields the caller set, under BawtHub's names."""
    return {key: value for key, value in fields.items() if value is not None}


async def _image_changes(
    task_id: str, add: list[str] | None, remove: list[str] | None, turn_urls: list[str],
    role: str | None, captions: dict[str, str] | None,
) -> tuple[dict[str, Any], ImageEdit | None]:
    """The PATCH fields for an update's images, and the edit to check its reply against."""
    reads: dict[str, Any] = {}

    async def read_once(ref: str) -> Any:
        if ref not in reads:
            reads[ref] = await _api_get(f"/tasks/{path_id(ref)}")
        return reads[ref]

    edit = await image_edit(read_once, task_id, add, remove, turn_urls) if add or remove or turn_urls else None
    # TASK-2494: roles and captions name the exact stored entries; BawtHub
    # applies them under the row lock, after this PATCH's adds and removes.
    dropped = set(stored_urls(remove or []))
    role_urls = [url for url in stored_urls(add or []) if url not in dropped]
    current = current_image_urls(await read_once(task_id)) if captions else []
    labels = image_label_set(role_urls, role, captions, current)
    return {**(edit.body() if edit else {}), **({"imageLabelsSet": labels} if labels else {})}, edit


def _update_result(updated: dict, body: dict[str, Any], edit: ImageEdit | None) -> dict:
    """The update's receipt, read from BawtHub's reply.

    An older BawtHub ignores a field it doesn't know but applies the rest of
    the PATCH. Say exactly that instead of reporting OK.
    """
    unconfirmed: list[str] = []
    skipped: set[str] = set()
    for state in (_FOCUS, _ARCHIVE):
        if state.patch_key in body and state.row_key not in updated:
            unconfirmed.append(f"{state.unsupported}; {state.name} was not changed")
            skipped.add(state.patch_key)
    if edit is not None and not edit.landed(updated):
        unconfirmed.append(IMAGE_EDIT_UNSUPPORTED)
        skipped |= {"imageUrlsAdd", "imageUrlsRemove"}
    if ("imageLabelsSet" in body or "replaceResults" in body) and "imageLabels" not in updated:
        unconfirmed.append(IMAGE_LABELS_UNSUPPORTED)
        skipped |= {"imageLabelsSet", "replaceResults"}
    if ("labelsAdd" in body or "labelsRemove" in body) and "labels" not in updated:
        unconfirmed.append(f"{LABELS_UNSUPPORTED}; labels were not changed")
        skipped |= {"labelsAdd", "labelsRemove"}
    applied = sorted(key for key in body if key not in skipped)
    if unconfirmed:
        return {
            "error": "; ".join(unconfirmed) + (", the other fields were applied." if applied else "."),
            "updated": applied,
            "task": _compact_task(updated),
        }
    return {
        "ok": True,
        "updated": applied,
        "task": _compact_task(updated),
        "detail": "Use tasks_get for a compact briefing; path=/task opens complete paginated detail.",
    }


def _release_receipt(tagged: dict) -> dict:
    return {"name": tagged["release"], "components": tagged["components"]} | {
        key: tagged[key] for key in ("movedFrom", "removedFrom") if key in tagged
    }


def _update_failed(failure: dict, tagged: dict | None, *, refused: bool) -> dict:
    """``failure`` as the update's error; the release tag lands first, so say it was saved.

    Only a refusal proves the other fields were not saved too.
    """
    if tagged is None:
        return failure
    others = "; the other fields were not" if refused else ""
    return {**failure, "error": f"{failure['error']} (the release change was saved{others})",
            "release": _release_receipt(tagged)}


async def _planned_tags(short: str) -> list[dict]:
    """The planned (not yet shipped) releases a card is tagged with."""
    page = await _api_get(f"/tasks/{path_id(short)}/releases")
    rows = page.get("releases", []) if isinstance(page, dict) else []
    return [row for row in rows if row.get("status") == "PLANNED"]


async def _untag(short: str, names: list[str]) -> None:
    for name in names:
        await _api_delete(f"/releases/{path_id(name)}/tasks/{path_id(short)}")


async def _tag_release(task_id: str, release: str | None, components: list[str]) -> dict:
    """TASK-2717: tag a card to a release on BawtHub's Releases page.

    TASK-3860: a card sits on one planned release, so tagging another moves it
    and "none" takes it off. Shipped releases are history and never untagged.
    """
    ref = (release or "next").strip()
    removing = ref.lower() == "none"
    if removing and components:
        return {"error": 'release="none" removes the tag; leave out release_components'}
    saved = False
    try:
        short = task_id.upper()
        if not short.startswith("TASK-"):
            row = await _api_get(f"/tasks/{path_id(task_id)}")
            short = str((row or {}).get("shortId") or "")
        if removing:
            names = [str(row["name"]) for row in await _planned_tags(short)]
            await _untag(short, names)
            return {"ok": True, "release": None, "task": short, "components": [], "removedFrom": names}
        if ref.lower() == "next":
            # TASK-4253: "next" is the first release whose code isn't picked yet. Picking
            # sorted the cards by commit, so one it left on the picked release stays there.
            nxt = next((row for row in await _planned_tags(short) if row.get("pickedAt")), None)
            if nxt is None:
                page = await _api_get("/releases")
                page = page if isinstance(page, dict) else {}
                planned = [page.get("next"), *(page.get("planned") or [])]
                nxt = next((row for row in planned if isinstance(row, dict) and row.get("name")
                            and not row.get("pickedAt")), None)
            if nxt is None:
                return {"error": "no planned release is open; a coordinator creates the next one"}
            ref = str(nxt["name"])
        view = await _api_post(
            f"/releases/{path_id(ref)}/tasks",
            json={"tasks": [{"task": short, "components": components}]},
        )
        saved = True
        view = view if isinstance(view, dict) else {}
        moved: list[str] = []
        if view.get("status") == "PLANNED":
            # The new tag is in place first, so a failure here never leaves the card on neither.
            name = str(view.get("name") or ref)
            old = [row for row in await _planned_tags(short) if row["name"] != name]
            carried = sorted({c for row in old for c in row.get("components") or []} - set(components))
            if carried:
                view = await _api_post(
                    f"/releases/{path_id(ref)}/tasks",
                    json={"tasks": [{"task": short, "components": carried}]},
                )
            moved = [str(row["name"]) for row in old]
            await _untag(short, moved)
    except httpx.HTTPError as error:
        if not saved:
            if isinstance(error, httpx.HTTPStatusError):
                return _http_error(error)
            raise
        return {"error": f"Tagged {ref}, but its earlier planned release may still list the card: "
                         f"{str(error) or type(error).__name__}. Nothing else was changed.", "release": ref}
    mine = next((t for t in view.get("tasks", []) if str(t.get("shortId", "")).upper() == short), None)
    result = {"ok": True, "release": ref, "task": short,
              "components": (mine or {}).get("components", components)}
    if moved:
        result["movedFrom"] = moved
    return result


def _turn_images(result: Any, attached: list[str], error: str | None) -> Any:
    """Name the linked turn's images this call attached, so a bot can drop an irrelevant one."""
    if isinstance(result, dict):
        if attached:
            result["turnImagesAttached"] = attached
        if error:
            result["turnImagesError"] = error
    return result


@mcp.tool(
    name="tasks_delete",
    access=Access.NOT_HISTORY,
    description="Permanently delete task/steps; prefer tasks_update CANCELLED to retain history.",
)
async def delete_task(
    task_id: str,
    bot_id: str | None = None,
) -> dict:
    """Delete an agent task.

    WARNING: This permanently removes the task and all of its steps.
    Prefer marking tasks as CANCELLED via tasks_update unless you're
    cleaning up scratch / duplicate / clearly-bogus entries.

    Args:
        task_id: Task ID (cuid) or shortId (e.g. "TASK-42").
        bot_id: Your bot ID for activity attribution.

    Returns:
        Confirmation dict, or error dict.
    """
    logger.debug("MCP tool invoked: tools/delete_task id=%s", task_id)
    try:
        return await _api_delete(
            f"/tasks/{path_id(task_id)}",
            headers=_headers(bot_id),
        )
    except httpx.HTTPStatusError as e:
        return _http_error(e)


async def _dependency_task_id(task_ref: str) -> str:
    """Resolve only short refs; the dependency API requires an actual task ID."""
    if not task_ref.startswith("TASK-"):
        return task_ref
    task = await _api_get(f"/tasks/{path_id(task_ref)}")
    task_id = task.get("id") if isinstance(task, dict) else None
    if not isinstance(task_id, str) or not task_id:
        raise ValueError(f"Task lookup for {task_ref} returned no task ID")
    return task_id


def _dependency_ref(dep: Any) -> Any:
    """One edge as id/shortId/title/status; BawtHub may nest the task."""
    if not isinstance(dep, dict):
        return dep
    task = dep.get("dependsOn") or dep.get("task") or dep
    if not isinstance(task, dict):
        task = dep
    return {key: task.get(key) for key in ("id", "shortId", "title", "status")}


def _dependency_receipt(payload: Any) -> Any:
    """Compact receipt for a dependency change instead of the full task."""
    if not isinstance(payload, dict) or "error" in payload:
        return payload
    receipt = _compact_task(payload)
    deps = payload.get("dependsOn")
    if not isinstance(deps, list):
        deps = payload.get("dependencies")
    if isinstance(deps, list):
        receipt["dependsOn"] = [_dependency_ref(dep) for dep in deps]
    return receipt


@mcp.tool(
    name="tasks_add_dependency",
    access=Access.NOT_HISTORY,
    description="Add task_id prerequisite depends_on_id; cuid/TASK-N. Rejects self/cycles.",
)
async def add_task_dependency(
    task_id: str,
    depends_on_id: str,
    bot_id: str | None = None,
) -> dict:
    """Add a dependency: declare that ``task_id`` must wait for ``depends_on_id``.

    Cycles are rejected by the server. A task cannot depend on itself.

    Args:
        task_id: The dependent task (cuid or TASK-N). This is the task
                 that should NOT start until the dependency is done.
        depends_on_id: The prerequisite task (cuid or TASK-N).
        bot_id: Your bot ID for activity attribution.

    Returns:
        Compact receipt for the dependent task (compact task fields plus
        ``dependsOn`` as id/shortId/title/status), or error dict on
        cycle/missing-target.
    """
    logger.debug(
        "MCP tool invoked: tools/add_task_dependency task=%s deps_on=%s",
        task_id,
        depends_on_id,
    )
    try:
        resolved_task_id = await _dependency_task_id(task_id)
        resolved_dep_id = await _dependency_task_id(depends_on_id)
        return _dependency_receipt(await _api_post(
            f"/tasks/{path_id(resolved_task_id)}/dependencies",
            json={"depId": resolved_dep_id},
            headers=_headers(bot_id),
        ))
    except httpx.HTTPStatusError as e:
        return _http_error(e)
    except ValueError as e:
        return {"error": str(e)}


@mcp.tool(
    name="tasks_remove_dependency",
    access=Access.NOT_HISTORY,
    description="Remove prerequisite depends_on_id from task_id; cuid/TASK-N.",
)
async def remove_task_dependency(
    task_id: str,
    depends_on_id: str,
    bot_id: str | None = None,
) -> dict:
    """Remove a dependency from a task.

    Args:
        task_id: The dependent task (cuid or TASK-N).
        depends_on_id: The prerequisite task to disconnect (cuid or TASK-N).
        bot_id: Your bot ID for activity attribution.

    Returns:
        Compact receipt for the dependent task (compact task fields plus
        ``dependsOn`` as id/shortId/title/status), or error dict.
    """
    logger.debug(
        "MCP tool invoked: tools/remove_task_dependency task=%s deps_on=%s",
        task_id,
        depends_on_id,
    )
    try:
        resolved_task_id = await _dependency_task_id(task_id)
        resolved_dep_id = await _dependency_task_id(depends_on_id)
        client = _get_client()
        url = f"{_API_PREFIX}/tasks/{path_id(resolved_task_id)}/dependencies"
        # Some httpx versions disallow DELETE bodies via the helper, so build
        # the request explicitly and pass depId as both body and query string.
        resp = await client.request(
            "DELETE",
            url,
            params={"depId": resolved_dep_id},
            json={"depId": resolved_dep_id},
            headers=_headers(bot_id),
        )
        return _dependency_receipt(_json_body(resp))
    except httpx.HTTPStatusError as e:
        return _http_error(e)
    except ValueError as e:
        return {"error": str(e)}


@mcp.tool(
    name="tasks_create",
    access=Access.NOT_HISTORY,
    description=(
        "Create task/steps. Own bot_id; associate_current_turn links new work. "
        "Attach every relevant chat image so bots needn't re-capture; linked turns attach theirs unless attach_turn_images=false. "
        f"{BLOCKED_GUIDE}"
    ),
    published_fields=(
        "title", "description", "priority", "status", "bot_id", "agent_bot_id", "coordinator_bot_id",
        "associate_current_turn", "image_urls", "image_role", "image_captions", "outcome",
        "steps", "project_id", "blocked_reason", "waiting_on", "waiting_reason",
        "spec_artifacts", "labels",
    ),
)
@_task_status_docs
async def create_task(
    title: str,
    description: str | None = None,
    outcome: OutcomeText = None,
    project_id: str | None = None,
    priority: str = "MEDIUM",
    status: str = "QUEUED",
    steps: list[TaskStepInput] | None = None,
    bot_id: str | None = None,
    agent_bot_id: str | None = None,
    coordinator_bot_id: str | None = None,
    associate_current_turn: bool = False,
    blocked_reason: str | None = None,
    waiting_on: WaitingOn | None = None,
    waiting_reason: str | None = None,
    image_urls: list[str] | None = None,
    attach_turn_images: bool = True,
    image_role: ImageRole = "requirement",
    image_captions: dict[str, str] | None = None,
    check_links: list[CheckLinkInput] | None = None,
    spec_artifacts: list[SpecArtifactInput] | None = None,
    hold: bool = False,
    labels: list[str] | None = None,
) -> dict:
    """Create a new agent task.

    Use this to break work into sub-tasks or queue follow-up work.

    Images: attach every relevant image from the conversation (screenshots,
    mockups, error captures). Images reach every bot that works the task;
    don't make them re-capture with Playwright. Linking the current turn
    attaches that message's own images automatically.

    {blocked_definition}

    {waiting_definition}

    Args:
        title: Task title (required).
        description: Detailed description or spec.
        outcome: Intended plain-language behavior change for a non-engineer
                 (1-3 sentences). Optional; can be filled in later.
        project_id: Assign to a project (cuid). Omit for unassigned.
        priority: URGENT, HIGH, MEDIUM, LOW, or NONE (default MEDIUM).
        status: Initial status (default QUEUED): {task_statuses}.
        steps: Optional initial steps. Each dict needs "title" (str)
               and optional "type": PLAN, READ_FILE, EDIT_FILE, CREATE_FILE,
               DELETE_FILE, RUN_COMMAND, SEARCH, ASK_USER, or REVIEW.
        bot_id: Your bot ID for activity attribution. Another bot's id here,
                without agent_bot_id, assigns the card to that bot.
        agent_bot_id: Assign the new task to this bot. Omitted, a task
                      created PLANNING, IN_PROGRESS, WAITING, REVIEW or
                      NEEDS_USER is yours; any other is left unassigned.
                      Assigning hands the card to that bot (see handoff in
                      the result); don't also message it.
        coordinator_bot_id: Who checks it at REVIEW, as in tasks_update.
        associate_current_turn: Link the newly created task to this trusted
                current chat session and exact turn immediately after creation.
                The server supplies all correlation IDs.
        blocked_reason: What the user must do or decide; required when
                        status="BLOCKED" and rejected otherwise.
        waiting_on: RESTART, RELEASE, DECISION or EXTERNAL; required when
                    status="WAITING" and rejected otherwise.
        waiting_reason: The event that releases it; required when
                        status="WAITING" and rejected otherwise.
        image_urls: Images to attach: chat upload ids (ma_...) or upload URLs.
                    Unknown ids are refused.
        attach_turn_images: With associate_current_turn, also attach the
                    images on the message that started this turn (default
                    True; listed in turnImagesAttached). False opts out.
        image_role: Role of the attached images (default "requirement");
                    as in tasks_update.
        image_captions: Caption per image ref, as in tasks_update.
        check_links: As in tasks_update; required for a NEEDS_USER create.
        spec_artifacts: {spec_artifacts_doc}
        hold: With agent_bot_id, assign without handing the card over
              (deliberately parked; it is not delivered later either).
        labels: Free-form labels, any words; case and extra spaces don't matter.

    Returns:
        Created task with generated shortId and, when requested, an association result.
        handoff, when agent_bot_id is set: delivered, queued_behind, already_on_it, held or failed.
    """
    if error := _outcome_error(outcome):
        return error
    logger.debug("MCP tool invoked: tools/create_task title=%s", title)
    bot_id, other = settle_bot_id(bot_id)
    assigned = bool(other and not agent_bot_id and await asyncio.to_thread(_assignable, other))
    if assigned:
        agent_bot_id = other
    body = _given(
        title=title, priority=priority, status=status, description=description, outcome=outcome,
        projectId=project_id, blockedReason=blocked_reason, waitingOn=waiting_on, waitingReason=waiting_reason,
        agentBotId=agent_bot_id or None, coordinatorBotId=coordinator_bot_id or None,
        hold=True if hold and agent_bot_id else None,
        # A bot-created NEEDS_USER task requires them; the backend validates.
        checkLinks=check_links, specArtifacts=spec_artifacts or None,
        labels=labels or None,
    )
    if steps is not None:
        validation_error = validate_step_inputs(steps)
        if validation_error:
            return {"error": validation_error}
        body["steps"] = normalize_step_inputs(steps)
    try:
        explicit = await resolve_image_refs(image_urls or [])
    except ImageRefError as error:
        return {"error": str(error)}
    turn_urls, turn_error = await linked_turn_images(associate_current_turn, attach_turn_images)
    turn_attached = newly_added(turn_urls, explicit)
    if explicit or turn_attached:
        body["imageUrls"] = [*explicit, *turn_attached]
        try:
            labels = image_label_set(body["imageUrls"], image_role, image_captions)
        except ImageRefError as error:
            return {"error": str(error)}
        # BawtHub refuses a label for an image the task doesn't get.
        unknown = [url for url in labels if url not in body["imageUrls"]]
        if unknown:
            return {"error": f"image_captions name images not attached: {unknown}"}
        body["imageLabelsSet"] = labels
    elif image_captions:
        return {"error": "image_captions name images; attach them with image_urls"}

    try:
        created = await _api_post("/tasks", json=body, headers=await credit_human_request(_headers(bot_id)))
        if assigned:
            set_identity_note(f"bot_id is you ({bot_id}); assigned to {other} instead. "
                              "Use agent_bot_id for the assignee.")
        elif other and not agent_bot_id:
            set_identity_note(f"bot_id is you ({bot_id}); {other} can't be assigned from it, so the card "
                              "is unassigned. Use agent_bot_id for the assignee.")
        handed = isinstance(created, dict) and isinstance(created.get("handoff"), dict)
        warning = (await busy_assignment_warning(_api_get, agent_bot_id, created)
                   if agent_bot_id and isinstance(created, dict) and not handed else None)
        if not associate_current_turn or not isinstance(created, dict):
            return {**created, "assignmentWarning": warning} if warning else created
        task_ref = str(created.get("shortId") or created.get("id") or "").strip()
        if not task_ref:
            return {
                "task": created,
                "currentTurnAssociation": {
                    "error": "Task was created but its response had no task identifier",
                },
                **({"assignmentWarning": warning} if warning else {}),
            }
        # The task is created: a failed link must still return it, or a retry would create a duplicate.
        result = {"task": created, "currentTurnAssociation": await associate_task_to_current_turn(task_ref)}
        if handed:
            result["handoff"] = created["handoff"]
        if warning:
            result["assignmentWarning"] = warning
        return _turn_images(result, turn_attached, turn_error)
    except httpx.HTTPStatusError as e:
        return _http_error(e)
