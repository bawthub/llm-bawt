"""The companion app answers a ``computer_use`` request (TASK-3790)."""
from __future__ import annotations

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ... import computer_control as control
from ..dependencies import get_service, get_turn_log_store
from .sessions import _resolve_user
from ...redis_clients import connect_async

log = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/ui/computer", tags=["UI"])


class ComputerReply(BaseModel):
    bot_id: str = Field(max_length=64)
    #: This companion window; the one that claimed is the one that may answer.
    claim: str = Field(min_length=16, max_length=64)
    status: Literal["claimed", "off", "done", "refused"]
    computer: str | None = Field(None, max_length=control.MAX_COMPUTER)
    message: str | None = Field(None, max_length=control.MAX_MESSAGE)
    changed: bool | None = None
    #: Whether bot control is still on after a refusal; False once stopped.
    on: bool | None = None
    width: int | None = Field(None, ge=1, le=20000)
    height: int | None = Field(None, ge=1, le=20000)
    image: str | None = Field(None, max_length=control.MAX_IMAGE_BYTES * 4 // 3 + 4)


async def _turn_ended(turn_id: str) -> bool:
    row = await asyncio.to_thread(get_turn_log_store().get_turn, turn_id)
    return row is not None and row.ended_at is not None


@router.post("/{request_id}/reply")
async def reply_computer(request_id: str, body: ComputerReply, user: str | None = Query(None)):
    """Accept one companion's reply. Unknown, closed, taken or another user's request: 404."""

    user_id = await asyncio.to_thread(_resolve_user, user)
    if not control.valid_request_id(request_id):
        raise HTTPException(status_code=404, detail="request not found")
    try:
        control.decode_image(body.image)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    url = get_service().config.REDIS_URL
    if not url:
        raise HTTPException(status_code=503, detail="live events unavailable")
    client = connect_async(url, read_timeout=5.0)
    try:
        accepted = await control.record_reply(
            client, request_id=request_id, bot_id=body.bot_id.strip().lower(), user_id=user_id,
            claim=body.claim, reply=body.model_dump(exclude={"bot_id", "claim"}, exclude_none=True),
            turn_ended=_turn_ended)
    except Exception:
        log.warning("computer_use reply: redis unavailable", exc_info=True)
        raise HTTPException(status_code=503, detail="live events unavailable") from None
    finally:
        await client.aclose()
    if not accepted:
        raise HTTPException(status_code=404, detail="request not found")
    return {"ok": True}
