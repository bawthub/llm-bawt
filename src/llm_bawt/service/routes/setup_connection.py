"""Setup's connection check (TASK-4077).

- ``GET  /v1/setup/connection``: the model setup already chose, or null.
- ``POST /v1/setup/connection``: pick a model on a saved connection, get a real
  reply from it and keep it as the new bots' model. A connection that doesn't
  work is an answer (``status``), not an HTTP error.
- ``DELETE /v1/setup/connection/check?check_id=``: give up that check, so it can't
  change the choice, even if it arrives later. Returns the choice that holds.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field

from .. import setup_connection
from ..dependencies import get_service
from .setup import _http_error

router = APIRouter()


class ConnectionCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    #: Chosen by the page, so it can give up this check and no other.
    check_id: str = Field(min_length=1, max_length=64)
    provider_id: str = Field(max_length=64)
    #: One of the offered models; omitted for the recommended one.
    model_id: str | None = Field(default=None, max_length=300)
    #: A model added from the full list.
    endpoint_id: int | None = None
    #: Use it although setup warned that it is slow here, very small or both.
    accept_slow: bool = False


@router.get("/v1/setup/connection", tags=["Setup"])
async def get_connection():
    try:
        return {"chosen": await run_in_threadpool(setup_connection.saved, get_service().config)}
    except Exception as exc:  # noqa: BLE001
        raise _http_error(exc, what="Setup connection") from exc


@router.delete("/v1/setup/connection/check", tags=["Setup"])
async def drop_check(check_id: str = Query(min_length=1, max_length=64)):
    try:
        return {"chosen": await run_in_threadpool(setup_connection.give_up, get_service().config, check_id)}
    except Exception as exc:  # noqa: BLE001
        raise _http_error(exc, what="Setup connection") from exc


@router.post("/v1/setup/connection", tags=["Setup"])
async def check_connection(body: ConnectionCheck):
    try:
        return await run_in_threadpool(
            setup_connection.check, get_service().config, body.provider_id,
            check_id=body.check_id, model_id=body.model_id, endpoint_id=body.endpoint_id,
            accept_slow=body.accept_slow)
    except setup_connection.UnknownChoice as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise _http_error(exc, what="Setup connection") from exc
