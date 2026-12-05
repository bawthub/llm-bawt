"""Companion Memories panel routes (TASK-2725 step 7).

List, edit, mute ("don't bring this up again") and forget one bot's companion
moments. Paths sit under ``/v1/memory`` so BawtHub's voice proxy admits them
for operators only; mutations take the same service-token switch as other
memory writes.
"""
from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field, field_validator, model_validator

from ...memory import companion_moments as moments
from ..dependencies import get_service
from .service_auth import read_body, require_mutation_service_token

router = APIRouter()
_MUTATION = [Depends(require_mutation_service_token)]
_BOT = Query(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
_ID = r"^[A-Za-z0-9-]{1,36}$"
BASE = "/v1/memory/companion/moments"


class MomentPatch(BaseModel):
    what: str | None = Field(default=None, max_length=500)
    status: Literal["active", "muted", "resolved"] | None = None

    @field_validator("what")
    @classmethod
    def _tidy(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = " ".join(value.split())
        if not value:
            raise ValueError("what must not be blank")
        return value

    @model_validator(mode="after")
    def _something(self) -> MomentPatch:
        if self.what is None and self.status is None:
            raise ValueError("nothing to change")
        return self


def _engine():
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(get_service().config)
    if engine is None:
        raise HTTPException(status_code=503, detail="Memory store unavailable")
    return engine


def _json(row: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in row.items()}


def _moment_id(moment_id: str) -> str:
    import re

    if not re.fullmatch(_ID, moment_id):
        raise HTTPException(status_code=404, detail="Moment not found")
    return moment_id


@router.get(BASE, tags=["Memory"])
def list_moments(bot_id: str = _BOT) -> dict[str, Any]:
    with _engine().connect() as conn:
        rows = moments.list_for_panel(conn, bot_id)
    return {"bot_id": bot_id, "moments": [_json(r) for r in rows]}


@router.patch(BASE + "/{moment_id}", tags=["Memory"], dependencies=_MUTATION)
async def patch_moment(moment_id: str, request: Request, bot_id: str = _BOT) -> dict[str, Any]:
    moment_id = _moment_id(moment_id)
    body = await read_body(request, MomentPatch)
    def _update():
        with _engine().begin() as conn:
            return moments.update(conn, bot_id, moment_id, what=body.what, status=body.status)

    row = await asyncio.to_thread(_update)
    if row is None:
        raise HTTPException(status_code=404, detail="Moment not found")
    return _json(row)


@router.delete(BASE + "/{moment_id}", tags=["Memory"], dependencies=_MUTATION)
def forget_moment(moment_id: str, bot_id: str = _BOT) -> dict[str, Any]:
    moment_id = _moment_id(moment_id)
    with _engine().begin() as conn:
        if not moments.forget(conn, bot_id, moment_id):
            raise HTTPException(status_code=404, detail="Moment not found")
    return {"success": True, "id": moment_id}
