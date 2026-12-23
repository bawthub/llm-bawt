"""The side chat API (TASK-3887): read, open and end a bot's one side chat."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Query

from ...bot_types import durable_agent_backend
from ...bots import BotManager
from ..dependencies import get_service
from ..side_chat import SideChatRefused, end_side, get_side, open_side, publish_side, recent_sides
from .sessions import _resolve_user

router = APIRouter()


def _target(bot_id: str, user: str | None):
    service = get_service()
    engine = service._turn_log_store.engine
    if engine is None:
        raise HTTPException(status_code=503, detail="Side chat unavailable")
    slug = bot_id.strip().lower()
    bot = BotManager(service.config).get_bot(slug)
    if bot is None:
        raise HTTPException(status_code=404, detail="Unknown bot")
    return service, engine, slug, _resolve_user(user), durable_agent_backend(bot) is not None


@router.get("/v1/bots/{bot_id}/side", tags=["Sessions"])
async def read_side_chat(bot_id: str, user: str | None = Query(None)):
    """The open side chat (null when none), the newest ended ones, and whether
    this bot has side chats at all."""
    _, engine, slug, user_id, supported = await asyncio.to_thread(_target, bot_id, user)
    side = await asyncio.to_thread(get_side, engine, slug, user_id) if supported else None
    recent = await asyncio.to_thread(recent_sides, engine, slug, user_id)
    return {"side": side, "recent": recent, "supported": supported}


@router.post("/v1/bots/{bot_id}/side", tags=["Sessions"])
async def open_side_chat(bot_id: str, user: str | None = Query(None)):
    """Open the side chat, or return the one already open. Runs no model."""
    service, engine, slug, user_id, supported = await asyncio.to_thread(_target, bot_id, user)
    if not supported:
        raise HTTPException(status_code=409, detail="side_unsupported")
    side, created = await asyncio.to_thread(open_side, engine, slug, user_id)
    if created:
        await publish_side(service, slug, user_id, side)
    return side


@router.post("/v1/bots/{bot_id}/side/end", tags=["Sessions"])
async def end_side_chat(bot_id: str, user: str | None = Query(None)):
    """End the open side chat; its messages stay in history. 409 while it runs."""
    service, engine, slug, user_id, _ = await asyncio.to_thread(_target, bot_id, user)
    try:
        side = await asyncio.to_thread(end_side, engine, slug, user_id)
    except SideChatRefused as refused:
        raise HTTPException(status_code=409, detail=str(refused)) from refused
    if side is None:
        raise HTTPException(status_code=404, detail="No open side chat")
    await publish_side(service, slug, user_id, side)
    return side
