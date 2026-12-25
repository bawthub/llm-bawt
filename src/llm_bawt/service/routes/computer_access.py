"""Turn bots' use of the computer on or off (TASK-4073).

``GET /v1/admin/computer-access`` answers ``{allowed, changed_at,
changed_by}``; ``PUT`` sets ``{allowed, actor}`` and sends every open window
the new state as ``computer_access_changed``.

Only BawtHub's service bearer opens these, and BawtHub sends it only for a
signed-in person. They are checked against the bearer directly, never through
``require_service_token``, so no bot turn is admitted whatever
``bot_admin_access`` says.
"""
from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Request
from pydantic import BaseModel, ConfigDict, StringConstraints
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from ... import computer_access
from ...utils.config import Config
from ...utils.db import get_shared_engine
from ..dependencies import get_service
from .service_auth import NO_STORE, check_service_bearer, read_body

log = logging.getLogger(__name__)


async def require_person(authorization: str | None = Header(default=None)) -> None:
    """BawtHub's service bearer, with no way in for a bot's signed turn."""
    await run_in_threadpool(check_service_bearer, authorization)


router = APIRouter(prefix="/v1/admin/computer-access", tags=["Admin"],
                   dependencies=[Depends(require_person)])


class AccessWrite(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    allowed: bool
    actor: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


def _read() -> dict:
    with get_shared_engine(Config()).connect() as conn:
        return computer_access.read(conn)


def _write(body: AccessWrite) -> dict:
    with get_shared_engine(Config()).begin() as conn:
        return computer_access.set_allowed(conn, body.allowed, actor=body.actor)


async def _publish(state: dict) -> None:
    subscriber = getattr(get_service(), "_redis_subscriber", None)
    if subscriber is None:
        return
    try:
        await subscriber.publish_global_config_event({"_type": "computer_access_changed", "access": state})
    except Exception:  # noqa: BLE001 - the choice is saved; windows read it again on reconnect
        log.warning("computer_access_changed publish failed", exc_info=True)


@router.get("")
async def get_computer_access() -> JSONResponse:
    return JSONResponse(await run_in_threadpool(_read), headers=NO_STORE)


@router.put("")
async def put_computer_access(request: Request) -> JSONResponse:
    body = await read_body(request, AccessWrite)
    state = await run_in_threadpool(_write, body)
    await _publish(state)
    return JSONResponse(state, headers=NO_STORE)
