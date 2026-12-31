"""Shared BawtHub task API client and compact response helpers.

Kept separate from MCP registration modules so task/step/project tool groups stay
small and reuse one HTTP/error contract.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import quote

import httpx
from agent_bridge.shared_tls import shared_tls

from llm_bawt.bawthub_auth import service_auth
from llm_bawt.bawthub_auth.task_api import API_PREFIX
from llm_bawt.bot_access import BotAccessError
from llm_bawt.service_urls import web_url

from .inter_bot_sender import signed_actor

logger = logging.getLogger(__name__)

BASE_URL = web_url()
TIMEOUT = 30.0

_client: httpx.AsyncClient | None = None


def count_by_status(items: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        status = str(item.get("status") or "UNKNOWN")
        counts[status] = counts.get(status, 0) + 1
    return counts


def compact_project(project: dict | None) -> dict | None:
    if not isinstance(project, dict):
        return None
    count = project.get("_count")
    task_count = count.get("tasks") if isinstance(count, dict) else None
    return {
        "id": project.get("id"),
        "name": project.get("name"),
        "agentBotId": project.get("agentBotId"),
        "taskCount": task_count,
    }


def _state_fields(task: dict) -> dict:
    """The fields a row carries only in the state that makes them the point."""
    fields: dict[str, Any] = {}
    # TASK-1368: a BLOCKED row is the user's action item; its reason is the point.
    if task.get("status") == "BLOCKED":
        fields["blockedReason"] = task.get("blockedReason")
    # TASK-4685: the bot that checks the card when it reaches REVIEW.
    if task.get("coordinatorBotId"):
        fields["coordinatorBotId"] = task.get("coordinatorBotId")
    # TASK-2115: a WAITING row's point is the event it waits on and since when.
    if task.get("status") == "WAITING":
        fields["waitingOn"] = task.get("waitingOn")
        fields["waitingReason"] = task.get("waitingReason")
        fields["waitingSince"] = task.get("waitingSince")
    # TASK-1422: a NEEDS_USER row's "Where to look" pages are what the user opens.
    if task.get("status") == "NEEDS_USER" and task.get("checkLinks"):
        fields["checkLinks"] = task.get("checkLinks")
    # TASK-1380: a focused task carries its place in the user's ordered focus list.
    if task.get("focusRank") is not None:
        fields["focusRank"] = task.get("focusRank")
        fields["focusedAt"] = task.get("focusedAt")
    # TASK-1380: an archived task is finished and off the board.
    if task.get("archivedAt") is not None:
        fields["archivedAt"] = task.get("archivedAt")
    # TASK-4931: free-form labels, on a card that has any.
    if task.get("labels"):
        fields["labels"] = task.get("labels")
    return fields


def lean_task(task: dict) -> dict:
    """TASK-1555: the default list row: what a bot needs to pick the one task to open.

    compact_task is the opt-in detail row (ids, counts, timestamps, url).
    """
    lean = {
        "shortId": task.get("shortId"),
        "title": task.get("title"),
        "status": task.get("status"),
        "priority": task.get("priority"),
        "agentBotId": task.get("agentBotId"),
        "updatedAt": task.get("updatedAt"),
    }
    project = task.get("project")
    if isinstance(project, dict) and project.get("name"):
        lean["project"] = project.get("name")
    lean.update(_state_fields(task))
    return lean


def _first_list(task: dict, *keys: str) -> list:
    for key in keys:
        value = task.get(key)
        if isinstance(value, list):
            return value
    return []


def compact_task(task: dict) -> dict:
    steps = task.get("steps") if isinstance(task.get("steps"), list) else []
    # BawtHub's task payload names these dependsOn / dependedOnBy.
    dependencies = _first_list(task, "dependsOn", "dependencies")
    dependents = _first_list(task, "dependedOnBy", "dependents")
    description = task.get("description") or ""
    response = task.get("response") or ""
    compact = {
        "id": task.get("id"),
        "shortId": task.get("shortId"),
        "title": task.get("title"),
        "status": task.get("status"),
        "priority": task.get("priority"),
        "planned": task.get("planned"),
        "project": compact_project(task.get("project")),
        "agentBotId": task.get("agentBotId"),
        "createdAt": task.get("createdAt"),
        "updatedAt": task.get("updatedAt"),
        "url": task.get("url"),
        "descriptionChars": len(str(description)),
        "responseChars": len(str(response)),
        "stepCount": len(steps),
        "stepStatusCounts": count_by_status(steps),
        "dependencyCount": len(dependencies),
        "dependentCount": len(dependents),
    }
    # TASK-3558: the design-spec artifacts' ids, so an update shows what it now lists.
    specs = [s.get("id") for s in task.get("specArtifacts") or [] if isinstance(s, dict)]
    if specs:
        compact["specArtifacts"] = specs
    compact.update(_state_fields(task))
    return compact


def compact_task_list_payload(payload: Any, *, detail: bool = True) -> Any:
    """The task list with each row compacted: detail rows, or lean_task rows."""
    if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), list):
        return payload
    row = compact_task if detail else lean_task
    compact = dict(payload)
    compact["tasks"] = [
        row(task) if isinstance(task, dict) else task
        for task in payload["tasks"]
    ]
    return compact


def compact_project_list_payload(payload: Any) -> Any:
    if not isinstance(payload, list):
        return payload
    compact_projects = []
    for project in payload:
        if not isinstance(project, dict):
            compact_projects.append(project)
            continue
        count = project.get("_count")
        task_count = count.get("tasks") if isinstance(count, dict) else None
        compact_projects.append({
            "id": project.get("id"),
            "name": project.get("name"),
            "descriptionChars": len(str(project.get("description") or "")),
            "color": project.get("color"),
            "icon": project.get("icon"),
            "agentBotId": project.get("agentBotId"),
            "taskCount": task_count,
            "createdAt": project.get("createdAt"),
            "updatedAt": project.get("updatedAt"),
        })
    return compact_projects


def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            verify=shared_tls(),
            base_url=web_url(),
            timeout=TIMEOUT,
            headers={"Content-Type": "application/json"},
            auth=service_auth(),  # TASK-1472: BawtHub service bearer
        )
    return _client


def path_id(value: Any) -> str:
    """A caller-supplied id as exactly one URL path segment.

    Requests here carry the service credential, and the HTTP client collapses
    ``..``, so a raw id could reach a route the tool never meant to call.
    """
    text = str(value if value is not None else "").strip()
    if text in ("", ".", ".."):
        raise ValueError(f"{text!r} is not a valid id")
    return quote(text, safe="")


def headers(bot_id: str | None = None) -> dict[str, str]:
    # TASK-3170: a bot that omits bot_id is still the actor. Without this its
    # writes were attributed to an anonymous user, so the board treated a bot
    # moving its own card back to IN_PROGRESS as a handoff and re-sent it the
    # "assigned to you" notice. A signed caller naming
    # another bot is still recorded as itself (TASK-4114).
    from .bot_access_identity import trusted_caller  # it imports this module, through task_association

    actor = signed_actor(bot_id)
    if not actor:
        return {}
    # TASK-4689: a card handed over in this turn runs, and is answered, in the
    # chat of the person whose turn it is. Only the signed user counts.
    try:
        caller = trusted_caller()
    except BotAccessError:
        caller = None
    if caller is None or caller.bot_id != actor or not caller.user_id:
        return {"X-Agent-Bot-Id": actor}
    return {"X-Agent-Bot-Id": actor, "X-Agent-For-User": caller.user_id}


class NotJsonResponse(ValueError):
    """BawtHub answered 2xx with a body that is not JSON."""


def json_body(resp: httpx.Response) -> Any:
    """The JSON reply of a task API call; HTTP errors raise HTTPStatusError.

    A BawtHub build without the route answers 200 with its web app page, so a
    raw decode error would hide that the endpoint is missing (TASK-1460).
    """
    resp.raise_for_status()
    try:
        return resp.json()
    except ValueError:
        kind = resp.headers.get("content-type", "").split(";")[0].strip() or "an untyped body"
        raise NotJsonResponse(
            f"BawtHub answered {resp.request.method} {resp.request.url.path} with {kind}, "
            "not JSON; this BawtHub build may predate the endpoint."
        ) from None


async def api_get(path: str, params: dict | None = None) -> Any:
    url = f"{API_PREFIX}{path}"
    logger.debug("Task API GET %s params=%s", url, params)
    return json_body(await get_client().get(url, params=params))


class WriteUnconfirmed(httpx.TransportError):
    """A write whose reply never came; the message says whether to retry."""


#: Transport errors raised before BawtHub could receive the request.
_NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.UnsupportedProtocol)


@contextmanager
def _write_outcome(method: str, url: str) -> Iterator[None]:
    """Give a write's transport failure a reason a bot can act on.

    A timed-out create may already have made its card, and the call has no
    retry key, so a blind retry makes a second one.
    """
    try:
        yield
    except _NOT_SENT as error:
        raise WriteUnconfirmed(
            f"BawtHub could not be reached ({type(error).__name__}); {method} {url} changed nothing. "
            "Try again shortly."
        ) from error
    except httpx.TransportError as error:
        raise WriteUnconfirmed(
            f"BawtHub did not answer {method} {url} ({type(error).__name__}). It may still have been "
            "applied: read the current state (tasks_board or tasks_get) before you try again."
        ) from error


async def api_post(path: str, json: dict | list, headers: dict | None = None) -> Any:
    url = f"{API_PREFIX}{path}"
    logger.debug("Task API POST %s", url)
    with _write_outcome("POST", url):
        return json_body(await get_client().post(url, json=json, headers=headers or {}))


async def api_patch(path: str, json: dict, headers: dict | None = None) -> Any:
    url = f"{API_PREFIX}{path}"
    logger.debug("Task API PATCH %s", url)
    with _write_outcome("PATCH", url):
        return json_body(await get_client().patch(url, json=json, headers=headers or {}))


async def api_put(path: str, json: dict | list, headers: dict | None = None) -> Any:
    url = f"{API_PREFIX}{path}"
    logger.debug("Task API PUT %s", url)
    with _write_outcome("PUT", url):
        return json_body(await get_client().put(url, json=json, headers=headers or {}))


async def api_delete(
    path: str,
    headers: dict | None = None,
    json: dict | list | None = None,
) -> Any:
    url = f"{API_PREFIX}{path}"
    logger.debug("Task API DELETE %s", url)
    client = get_client()
    with _write_outcome("DELETE", url):
        if json is None:
            resp = await client.delete(url, headers=headers or {})
        else:
            resp = await client.request("DELETE", url, json=json, headers=headers or {})
        return json_body(resp)


def http_error(error: httpx.HTTPStatusError) -> dict:
    message = str(error)
    try:
        body = error.response.json()
    except Exception:
        body = None
    if isinstance(body, dict):
        server_message = body.get("error") or body.get("detail")
        if server_message:
            message = server_message if isinstance(server_message, str) else str(server_message)
    return {"error": message, "status": error.response.status_code}
