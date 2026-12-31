"""The recovery file for encrypted backups (TASK-5096): ``/v1/internal/backup-key``.

* ``GET`` answers ``{available, confirmed_at, required}``. ``required`` is true
  while the install has no bot and the owner hasn't confirmed saving the file.
* ``POST /file`` ``{installation}`` answers ``{file, digest}``, creating the
  backup key when there is none.
* ``POST /confirm`` ``{digest}`` answers ``{confirmed_at}``, or 409
  ``backup_key_changed`` when either key isn't the one in that file.

BawtHub's server is the only caller, and it asks only for an admin signed in with
their own password or passkey. The bearer is checked directly, never through
``require_service_token``, so ``bot_admin_access`` can't open these to a bot. A
request that names a bot's turn, or comes with anyone else's API key, is refused
even with the bearer. BawtHub's proxy forwards none of these paths.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, StringConstraints
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from llm_bawt.api_auth.middleware import WEB_SERVER
from llm_bawt.providers import backup_key
from llm_bawt.task_turn_context import TASK_TURN_CONTEXT_HEADER

from ..dependencies import get_bot_profile_store, get_service
from .service_auth import NO_STORE, check_service_bearer, read_body


async def require_web_server(request: Request, authorization: str | None = Header(default=None)) -> None:
    principal = getattr(request.state, "api_principal", None)
    # None while API auth is off. With it on, the bearer without the web server's own key is refused.
    if TASK_TURN_CONTEXT_HEADER in request.headers or principal not in (None, WEB_SERVER):
        raise HTTPException(403, "web_server_only", headers=NO_STORE)
    await run_in_threadpool(check_service_bearer, authorization)


router = APIRouter(prefix="/v1/internal/backup-key", tags=["Admin"],
                   dependencies=[Depends(require_web_server)])


class FileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    #: One line of the file, so printable ASCII only.
    installation: Annotated[str, StringConstraints(pattern=r"^[!-~](?:[ -~]{0,98}[!-~])?$")]


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    digest: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def has_bots() -> bool:
    return bool(get_bot_profile_store(get_service().config).list_all())


async def _run(work: Callable[[], Any]) -> Any:
    try:
        return await run_in_threadpool(work)
    except backup_key.BackupKeyChanged:
        raise HTTPException(409, "backup_key_changed", headers=NO_STORE) from None
    except backup_key.BackupKeyUnavailable:
        raise HTTPException(503, "backup_key_unavailable", headers=NO_STORE) from None


def _status() -> dict[str, Any]:
    try:
        saved, available = backup_key.confirmed_at(), True
    except backup_key.BackupKeyUnavailable:
        saved, available = None, False
    return {"available": available, "confirmed_at": saved.isoformat() if saved else None,
            "required": saved is None and not has_bots()}


@router.get("")
async def get_status() -> JSONResponse:
    return JSONResponse(await run_in_threadpool(_status), headers=NO_STORE)


@router.post("/file")
async def make_file(request: Request) -> JSONResponse:
    body = await read_body(request, FileRequest)
    made = await _run(lambda: backup_key.recovery_file(body.installation))
    return JSONResponse({"file": made.text, "digest": made.digest}, headers=NO_STORE)


@router.post("/confirm")
async def confirm_saved(request: Request) -> JSONResponse:
    body = await read_body(request, Confirmation)
    saved = await _run(lambda: backup_key.confirm(body.digest))
    return JSONResponse({"confirmed_at": saved.isoformat()}, headers=NO_STORE)
