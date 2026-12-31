"""Turn bots' use of the computer on or off (TASK-4073).

``GET /v1/admin/computer-access`` answers ``{allowed, changed_at,
changed_by, decided, requests, host}``, with ``host`` the login bots get
(:mod:`..user_requests.computer_host`); ``PUT`` sets ``{allowed, actor}``; ``POST /dismiss``
turns down one request and adds ``dismissed``, whether there was one. Every open
window gets the new state as ``computer_access_changed``.

``POST /v1/computer-access/requests`` is the bots' side: a signed turn asks
(TASK-4520). It never changes the switch.

Only BawtHub's service bearer opens the admin routes, and BawtHub sends it only
for a signed-in person. They are checked against the bearer directly, never through
``require_service_token``, so no bot turn is admitted whatever
``bot_admin_access`` says.
"""
from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, StringConstraints
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from ...task_turn_context import TASK_TURN_CONTEXT_HEADER, TaskTurnContextError, open_task_turn_context
from ..user_requests import computer_host
from ..user_requests import computer_access as changes
from .service_auth import NO_STORE, check_service_bearer, read_body


async def require_person(authorization: str | None = Header(default=None)) -> None:
    """BawtHub's service bearer, with no way in for a bot's signed turn."""
    await run_in_threadpool(check_service_bearer, authorization)


router = APIRouter(prefix="/v1/admin/computer-access", tags=["Admin"],
                   dependencies=[Depends(require_person)])
bot_router = APIRouter(tags=["Admin"])


class AccessWrite(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    allowed: bool
    actor: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class RequestDismissal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    turn_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
    actor: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


@router.get("")
async def get_computer_access() -> JSONResponse:
    state, host = await asyncio.gather(run_in_threadpool(changes.read_state), computer_host.read())
    return JSONResponse({**state, "host": host}, headers=NO_STORE)


@router.put("")
async def put_computer_access(request: Request) -> JSONResponse:
    body = await read_body(request, AccessWrite)
    return JSONResponse(await changes.set_allowed(body.allowed, actor=body.actor), headers=NO_STORE)


@router.post("/dismiss")
async def dismiss_computer_access_request(request: Request) -> JSONResponse:
    """"Not now": ``actor`` turns down what the turn ``turn_id`` asked them for."""
    body = await read_body(request, RequestDismissal)
    return JSONResponse(await changes.dismiss(turn_id=body.turn_id, user_id=body.actor), headers=NO_STORE)


@bot_router.post("/v1/computer-access/requests")
async def ask_for_computer_access(request: Request) -> JSONResponse:
    """A bot's signed turn asks; it can change nothing else here."""
    try:
        caller = open_task_turn_context(request.headers.get(TASK_TURN_CONTEXT_HEADER))
    except TaskTurnContextError as exc:
        raise HTTPException(403, {"code": "turn_capability_required", "message": str(exc)}, headers=NO_STORE) from exc
    return JSONResponse(await changes.ask(
        bot_id=caller.bot_id, user_id=caller.user_id, turn_id=caller.turn_id), headers=NO_STORE)
