"""Remote access as it really is, for Settings › Phone app (TASK-4777).

``GET /v1/admin/away-network`` answers :func:`llm_bawt.ops.away_network.read`,
through the ops service: the app reads no Docker. 503 when nothing can say, as
on an install without the ops service. The answer can carry a sign-in link, so
no bot turn is admitted, as for computer access.

``POST /changed {view}`` sends every open window what BawtHub shows, as
``away_network_changed``. BawtHub keeps the link out of it.
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from ...ops.executor_types import OpsDispatchError
from ..dependencies import get_ops_service, get_service
from .computer_access import require_person
from .service_auth import NO_STORE, read_body

router = APIRouter(prefix="/v1/admin/away-network", tags=["Admin"], dependencies=[Depends(require_person)])
MAX_VIEW_BYTES = 8 * 1024


class ChangedView(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    view: dict

    @field_validator("view")
    @classmethod
    def _bounded(cls, value: dict) -> dict:
        if len(json.dumps(value)) > MAX_VIEW_BYTES:
            raise ValueError("view is too large")
        return value


@router.get("")
async def get_away_network() -> JSONResponse:
    def read():
        return get_ops_service(get_service().config).away_network()

    try:
        return JSONResponse(await run_in_threadpool(read), headers=NO_STORE)
    except OpsDispatchError as exc:
        raise HTTPException(503, {"code": "away_network_unavailable", "message": str(exc)}, headers=NO_STORE) from exc


@router.post("/changed", status_code=202)
async def publish_away_network(request: Request) -> JSONResponse:
    body = await read_body(request, ChangedView)
    subscriber = getattr(get_service(), "_redis_subscriber", None)
    event = {"_type": "away_network_changed", "view": body.view}
    if subscriber is None or await subscriber.publish_global_config_event(event) is None:
        raise HTTPException(503, "event stream unavailable", headers=NO_STORE)
    return JSONResponse({"published": True}, 202, headers=NO_STORE)
