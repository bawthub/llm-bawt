"""The switch and record for bots' use of admin routes (TASK-3840).

``GET /v1/admin/bot-admin-access`` answers ``{enabled, recent}``, the newest
writes first; ``PUT`` sets ``{enabled}``. Both take BawtHub's service bearer
and are not in ``bot_admin_access.RULES``, so a bot can never turn it on.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from ... import bot_admin_access as access
from .service_auth import NO_STORE, read_body, require_service_token

router = APIRouter(prefix="/v1/admin/bot-admin-access", tags=["Admin"],
                   dependencies=[Depends(require_service_token)])


class AccessWrite(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool


def _view() -> dict:
    return {"enabled": access.is_enabled(), "recent": access.recent_calls()}


@router.get("")
async def get_bot_admin_access() -> JSONResponse:
    return JSONResponse(await run_in_threadpool(_view), headers=NO_STORE)


@router.put("")
async def put_bot_admin_access(request: Request) -> JSONResponse:
    body = await read_body(request, AccessWrite)
    await run_in_threadpool(access.set_enabled, body.enabled)
    return JSONResponse(await run_in_threadpool(_view), headers=NO_STORE)
