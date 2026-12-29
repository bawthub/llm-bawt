"""BawtHub API relay for bots (TASK-3418): ``/v1/bawthub/api/{path}``.

Bots have a signed turn capability but not BawtHub's service token, so they
could reach BawtHub's ``/api/*`` only through curated MCP tools. This relay
forwards one request to BawtHub ``/api/{path}`` exactly the way those tools
call it: the service bearer plus ``X-Agent-Bot-Id`` naming the bot proven by
the turn capability. ``RELAY_SCOPE``, the task/project reads those tools make,
is always open, and only for reading: some BawtHub routes treat any verified
service caller as privileged and some task writes (reorder) are UI-only, so
task writes go through the MCP tools. Two writes are open too: PATCH
``/api/feedback/<id>`` (TASK-3646), where a bot marks a feedback item fixed, and
POST ``/api/tasks/releases/<name>/pick`` (TASK-4253), sent by ``release-pick``.

Any other route must be listed in ``service/bot_admin_access.py``, and only
while that setting is on (TASK-3840). For those the relay also sends the turn's
user (``X-Agent-Turn-User``), whom BawtHub then acts for as an admin.

``POST /v1/bawthub/task-associations/resolve`` is the one lookup relayed to
BawtHub's internal port instead of ``/api``.

* Only a valid ``X-LLM-Bawt-Task-Turn-Context`` is accepted; an API key alone
  names no bot and is refused (403).
* Nothing from the caller's headers is forwarded except Content-Type and
  Accept: no cookies, Authorization, identity or forwarding headers.
* Paths are confined to ``/api/``; ``.``/``..`` segments and encoded slashes
  are refused.
"""
from __future__ import annotations

import re

import httpx
from agent_bridge.shared_tls import shared_tls
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from ...bawthub_auth.service_token import service_auth
from ...task_turn_context import (
    TASK_TURN_CONTEXT_HEADER,
    TaskTurnContext,
    TaskTurnContextError,
    open_task_turn_context,
)
from ...service_urls import internal_url, web_url
from .. import bot_admin_access
from ..request_body import capped_route
from .service_auth import NO_STORE


router = APIRouter(tags=["BawtHub relay"],
                   route_class=capped_route(8 * 1024 * 1024, "body too large", NO_STORE))
TIMEOUT = 60.0
PASS_REQUEST = ("content-type", "accept")
PASS_RESPONSE = ("content-type", "cache-control", "content-disposition")


def relay_turn(capability: str | None) -> TaskTurnContext:
    if not capability:
        raise HTTPException(403, "the BawtHub relay needs a bot turn (X-LLM-Bawt-Task-Turn-Context)",
                            headers=NO_STORE)
    try:
        turn = open_task_turn_context(capability)
    except TaskTurnContextError as exc:
        raise HTTPException(403, str(exc), headers=NO_STORE) from exc
    if not turn.bot_id:
        raise HTTPException(403, "turn capability names no bot", headers=NO_STORE)
    return turn


def relay_path(path: str) -> str:
    lowered = path.lower()
    if "%2f" in lowered or "%5c" in lowered or "\\" in path:
        raise HTTPException(400, "encoded slashes are not allowed", headers=NO_STORE)
    segments = path.split("/")
    if any(seg in (".", "..", "%2e", "%2e%2e", ".%2e", "%2e.") for seg in (s.lower() for s in segments)):
        raise HTTPException(400, "dot segments are not allowed", headers=NO_STORE)
    return "/api/" + path.lstrip("/")


#: The BawtHub routes the MCP task/project tools already reach as a verified
#: bot (task_api.API_PREFIX), plus the route list. Never widen to all of /api:
#: some routes trust any verified service caller as an admin or system job
#: (voice proxy, deleted-bot callback). An admin route a bot may use belongs
#: in bot_admin_access.RULES, which has a switch and a record.
#: ``/api/feedback`` (TASK-3657) lets a bot read feedback items and fetch an
#: avatar motion recording by id; those routes trust only the bound user.
RELAY_SCOPE = ("/api/tasks", "/api/openapi.json", "/api/feedback")


def relay_allowed(target: str) -> bool:
    return any(target == scope or target.startswith(scope + "/") for scope in RELAY_SCOPE)


_client: httpx.AsyncClient | None = None


def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(verify=shared_tls(), timeout=TIMEOUT, auth=service_auth(), follow_redirects=False)
    return _client


async def _admit(turn: TaskTurnContext, target: str, request: Request, body: bytes) -> None:
    """Allow a route outside ``RELAY_SCOPE``, or refuse it."""
    # With the setting off, ``relay`` has already refused every write.
    if request.method == "GET" and not await run_in_threadpool(bot_admin_access.is_enabled):
        raise bot_admin_access.ask_first("GET", target) or HTTPException(403, f"the BawtHub relay serves only {', '.join(RELAY_SCOPE)}; "
                            "use the MCP tool or an llm-bawt endpoint", headers=NO_STORE)
    await run_in_threadpool(bot_admin_access.authorize, turn, request.method, target,
                            request.query_params.multi_items(), body)


async def relay(path: str, request: Request) -> Response:
    """Forward to BawtHub ``/api/{path}`` as the calling bot (see module doc)."""
    raw = "/api/" + path.lstrip("/")
    if request.method != "GET" and not _is_open_write(raw, request.method) and (
            relay_allowed(raw) or not await run_in_threadpool(bot_admin_access.is_enabled)):
        raise bot_admin_access.ask_first(request.method, raw) or HTTPException(405, "this relay path is read-only; task and feedback writes go "
                            "through the MCP tools", headers={**NO_STORE, "Allow": "GET"})
    turn = relay_turn(request.headers.get(TASK_TURN_CONTEXT_HEADER))
    target = relay_path(path)
    body = await request.body()
    headers = {k: v for k, v in request.headers.items() if k.lower() in PASS_REQUEST}
    headers["X-Agent-Bot-Id"] = turn.bot_id
    if not relay_allowed(target):
        await _admit(turn, target, request, body)
        headers["X-Agent-Turn-User"] = turn.user_id
    url = httpx.URL(web_url() + target, params=list(request.query_params.multi_items()))
    return await _forward(request.method, url, headers, body)


async def _forward(method: str, url: httpx.URL | str, headers: dict[str, str], body: bytes) -> Response:
    try:
        upstream = await get_client().request(method, url, headers=headers, content=body or None)
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"BawtHub unreachable: {type(exc).__name__}", headers=NO_STORE) from exc
    if upstream.is_redirect:
        # A client following it would carry the signed turn header to another site.
        return JSONResponse({"location": upstream.headers["location"]}, headers=NO_STORE)
    out = {k: v for k, v in upstream.headers.items() if k.lower() in PASS_RESPONSE}
    out.setdefault("cache-control", "no-store")
    return Response(content=upstream.content, status_code=upstream.status_code, headers=out)


@router.post("/v1/bawthub/task-associations/resolve",
             summary="Look up which tasks chat turns belong to")
async def resolve_task_associations(request: Request) -> Response:
    """The one internal-port call bots get (TASK-4059), for ``commit-recon``.

    Read-only: BawtHub's resolve route takes ``triggerMessageIds`` and
    ``turnIds`` in a POST body because a batch is too long for a URL.
    """
    turn = relay_turn(request.headers.get(TASK_TURN_CONTEXT_HEADER))
    return await _forward("POST", f"{internal_url()}/internal/tasks/associations/resolve",
                          {"Content-Type": "application/json", "X-Agent-Bot-Id": turn.bot_id},
                          await request.body())


_OPEN_WRITES = (("PATCH", re.compile(r"/api/feedback/[^/]+")),
                ("POST", re.compile(r"/api/tasks/releases/[^/]+/pick")))


def _is_open_write(target: str, method: str) -> bool:
    return any(method == verb and path.fullmatch(target) for verb, path in _OPEN_WRITES)


for _method in ("GET", "POST", "PUT", "PATCH", "DELETE"):
    router.add_api_route("/v1/bawthub/api/{path:path}", relay, methods=[_method],
                         summary="Relay a bot's call to BawtHub /api",
                         operation_id=f"bawthub_relay_{_method.lower()}")
