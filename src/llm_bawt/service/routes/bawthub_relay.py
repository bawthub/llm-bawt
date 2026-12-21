"""BawtHub API relay for bots (TASK-3418): ``/v1/bawthub/api/{path}``.

Bots have a signed turn capability but not BawtHub's service token, so they
could reach BawtHub's ``/api/*`` only through curated MCP tools. This relay
forwards one request to BawtHub ``/api/{path}`` exactly the way those tools
call it: the service bearer plus ``X-Agent-Bot-Id`` naming the bot proven by
the turn capability. It adds no authority beyond the MCP tools' own: it is
read-only (GET) and confined to the task/project reads those tools already
make (``RELAY_SCOPE``), because some BawtHub routes treat any verified service
caller as privileged and some task writes (reorder) are UI-only. Writes go
through the MCP task tools. The one write is PATCH ``/api/feedback/<id>``
(TASK-3646): a bot marks a feedback item fixed with a note of what changed.

* Only a valid ``X-LLM-Bawt-Task-Turn-Context`` is accepted; an API key alone
  names no bot and is refused (403).
* Nothing from the caller's headers is forwarded except Content-Type and
  Accept: no cookies, Authorization, identity or forwarding headers.
* Paths are confined to ``/api/``; ``.``/``..`` segments and encoded slashes
  are refused.
"""
from __future__ import annotations

import os

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from ...bawthub_auth.service_token import service_auth
from ...task_turn_context import (
    TASK_TURN_CONTEXT_HEADER,
    TaskTurnContextError,
    open_task_turn_context,
)
from ...utils.config import DEFAULT_TASK_API_URL
from .service_auth import NO_STORE

router = APIRouter(tags=["BawtHub relay"])

MAX_BODY = 8 * 1024 * 1024
TIMEOUT = 60.0
PASS_REQUEST = ("content-type", "accept")
PASS_RESPONSE = ("content-type", "cache-control", "content-disposition")


def bawthub_base_url() -> str:
    return os.getenv("LLM_BAWT_TASK_API_URL", DEFAULT_TASK_API_URL).rstrip("/")


def relay_bot(capability: str | None) -> str:
    if not capability:
        raise HTTPException(403, "the BawtHub relay needs a bot turn (X-LLM-Bawt-Task-Turn-Context)",
                            headers=NO_STORE)
    try:
        bot_id = open_task_turn_context(capability).bot_id
    except TaskTurnContextError as exc:
        raise HTTPException(403, str(exc), headers=NO_STORE) from exc
    if not bot_id:
        raise HTTPException(403, "turn capability names no bot", headers=NO_STORE)
    return bot_id


def relay_path(path: str) -> str:
    lowered = path.lower()
    if "%2f" in lowered or "%5c" in lowered or "\\" in path:
        raise HTTPException(400, "encoded slashes are not allowed", headers=NO_STORE)
    segments = path.split("/")
    if any(seg in (".", "..", "%2e", "%2e%2e", ".%2e", "%2e.") for seg in (s.lower() for s in segments)):
        raise HTTPException(400, "dot segments are not allowed", headers=NO_STORE)
    target = "/api/" + path.lstrip("/")
    if not relay_allowed(target):
        raise HTTPException(403, f"the BawtHub relay serves only {', '.join(RELAY_SCOPE)}; "
                            "use the MCP tool or an llm-bawt endpoint", headers=NO_STORE)
    return target


#: The BawtHub routes the MCP task/project tools already reach as a verified
#: bot (task_api.API_PREFIX), plus the route list. Never widen to all of /api:
#: some routes trust any verified service caller as an admin or system job
#: (voice proxy, deleted-bot callback), which a bot must not become.
#: ``/api/feedback`` (TASK-3657) lets a bot read feedback items and fetch an
#: avatar motion recording by id; those routes trust only the bound user.
RELAY_SCOPE = ("/api/tasks", "/api/openapi.json", "/api/feedback")


def relay_allowed(target: str) -> bool:
    return any(target == scope or target.startswith(scope + "/") for scope in RELAY_SCOPE)


_client: httpx.AsyncClient | None = None


def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=TIMEOUT, auth=service_auth(), follow_redirects=False)
    return _client


async def relay(path: str, request: Request) -> Response:
    """Forward to BawtHub ``/api/{path}`` as the calling bot (see module doc)."""
    bot_id = relay_bot(request.headers.get(TASK_TURN_CONTEXT_HEADER))
    target = relay_path(path)
    body = await request.body()
    if len(body) > MAX_BODY:
        raise HTTPException(413, "body too large", headers=NO_STORE)
    headers = {k: v for k, v in request.headers.items() if k.lower() in PASS_REQUEST}
    headers["X-Agent-Bot-Id"] = bot_id
    url = httpx.URL(bawthub_base_url() + target, params=list(request.query_params.multi_items()))
    try:
        upstream = await get_client().request(request.method, url, headers=headers,
                                              content=body or None)
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"BawtHub unreachable: {type(exc).__name__}", headers=NO_STORE) from exc
    out = {k: v for k, v in upstream.headers.items() if k.lower() in PASS_RESPONSE}
    out.setdefault("cache-control", "no-store")
    return Response(content=upstream.content, status_code=upstream.status_code, headers=out)


router.add_api_route("/v1/bawthub/api/{path:path}", relay, methods=["GET"],
                     summary="Relay a bot's read of BawtHub /api (GET only)",
                     operation_id="bawthub_relay_get")


async def relay_feedback_patch(item_id: str, request: Request) -> Response:
    """TASK-3646: PATCH one feedback item (a bot marks it fixed). The only relayed write."""
    return await relay(f"feedback/{item_id}", request)


router.add_api_route("/v1/bawthub/api/feedback/{item_id}", relay_feedback_patch, methods=["PATCH"],
                     summary="Relay a bot's update of one BawtHub feedback item",
                     operation_id="bawthub_relay_feedback_patch")
