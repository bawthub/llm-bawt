"""A page tells the app it is in, or has left, a private conversation (TASK-5072)."""

import asyncio

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ...sessions.persistence import is_private_session
from ...sessions.private_presence import PRIVATE_PRESENCE, PageState
from ..dependencies import get_effective_bot_id
from .sessions import _owned_session_or_404, _resolve_user, end_session

router = APIRouter()


class PresenceRequest(BaseModel):
    page: str = Field(min_length=1, max_length=64, description="Random id of one page load")
    state: PageState


@router.post("/v1/sessions/{session_id}/presence", tags=["Sessions"])
async def note_presence(
    session_id: str, body: PresenceRequest, bot_id: str = Query(...), user: str | None = Query(None),
):
    """``ended`` is true when the last page left, which deletes the conversation.
    Refused for a saved conversation: leaving one never deletes it."""
    bot, owner = get_effective_bot_id(bot_id), await asyncio.to_thread(_resolve_user, user)
    row = await _owned_session_or_404(session_id, bot, owner)
    if not await asyncio.to_thread(is_private_session, session_id):
        raise HTTPException(status_code=409, detail="Not a private conversation")
    ended = await PRIVATE_PRESENCE.note(
        session_id, body.page, body.state, lambda: end_session(row, bot, owner))
    return {"session_id": session_id, "ended": ended}
