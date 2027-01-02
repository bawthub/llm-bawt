"""A tab reports what it did with a bot's ``ui_navigate`` (TASK-2626) or ``call_settings`` request."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Literal

from fastapi import APIRouter, Body, HTTPException, Query

from ... import ui_navigation as nav
from ...calls.settings import MAX_ANSWER_CHARS, MAX_PICTURE_CHARS
from ..dependencies import get_service
from .sessions import _resolve_user
from ...redis_clients import connect_async

log = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/ui", tags=["UI"])


@router.post("/navigate/{request_id}/ack")
async def ack_navigation(
    request_id: str,
    user: str | None = Query(None),
    bot_id: str = Body(..., embed=True, max_length=64),
    outcome: Literal["claimed", "navigated", "released", "offered", "no_page"] = Body(..., embed=True),
    path: str | None = Body(None, embed=True, max_length=4096),
):
    """Accept one tab's outcome and the page it ended on. Unknown, expired or another user's request: 404."""
    return await _record(request_id, user, bot_id, nav.ack_text(outcome, path))


@router.post("/call-setting/{request_id}/answer")
async def answer_call_setting(
    request_id: str,
    user: str | None = Query(None),
    bot_id: str = Body(..., embed=True, max_length=64),
    claimed: bool = Body(False, embed=True),
    answer: dict | None = Body(None, embed=True),
):
    """The window running a call claims a ``call_settings`` request, then answers it (TASK-4515).

    A window showing a bot's avatar answers ``avatar_animation`` here too, without a claim (TASK-4985), and the
    window on a call in VRChat answers ``vrchat`` with a picture (TASK-5194).
    """
    if claimed == (answer is not None):
        raise HTTPException(status_code=422, detail="send either claimed or answer")
    text = nav.CLAIMED if claimed else json.dumps(answer, ensure_ascii=False)
    picture = len(str((answer or {}).get("picture") or ""))
    if picture > MAX_PICTURE_CHARS or len(text) - picture > MAX_ANSWER_CHARS:
        raise HTTPException(status_code=413, detail="answer too long")
    return await _record(request_id, user, bot_id, text)


async def _record(request_id: str, user: str | None, bot_id: str, outcome: str) -> dict:
    user_id = await asyncio.to_thread(_resolve_user, user)
    if not nav.valid_request_id(request_id):
        raise HTTPException(status_code=404, detail="request not found")
    url = get_service().config.REDIS_URL
    if not url:
        raise HTTPException(status_code=503, detail="live events unavailable")
    client = connect_async(url)
    try:
        accepted = await nav.record_ack(client, request_id=request_id,
                                        bot_id=bot_id.strip().lower(), user_id=user_id,
                                        outcome=outcome)
    except Exception:
        log.warning("app window answer: redis unavailable", exc_info=True)
        raise HTTPException(status_code=503, detail="live events unavailable") from None
    finally:
        await client.aclose()
    if not accepted:
        raise HTTPException(status_code=404, detail="request not found")
    return {"ok": True}
