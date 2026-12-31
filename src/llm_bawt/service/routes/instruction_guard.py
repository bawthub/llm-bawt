"""The outside-content check for a bot that edits bots' instructions over HTTP (TASK-5100).

The MCP tools refuse such an edit once the turn has read outside content, unless
the user's own words in it ask for one (TASK-5093). A bot with a shell reaches
the same routes with its signed turn (``bh api``), so they apply the same rule.
Only a signed turn is checked: the app, and any caller without one, is unaffected.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable
from hashlib import sha256

from fastapi import Depends, HTTPException, Request

from agent_bridge.content_provenance import INSTRUCTION_FIELDS

from ...content_provenance import ContentTurn
from ...mcp_server.content_provenance import HELD_SAVES
from ...mcp_server.own_words import user_asked_to_change_a_bot
from ...task_turn_context import TASK_TURN_CONTEXT_HEADER, TaskTurnContextError, open_task_turn_context
from ..dependencies import get_content_provenance_store, get_service

logger = logging.getLogger(__name__)


def content_store():
    return get_content_provenance_store(get_service().config)


def _held(turn: ContentTurn, route: str, body: bytes) -> bool:
    store = content_store()
    asked = store.seen(turn) and user_asked_to_change_a_bot(store.engine, turn)
    return store.admit(
        turn, tool_name=route[:128], write_kind="instructions", invocation_hash=sha256(body).hexdigest(),
        action="http", user_asked=asked,
    ).held


async def refuse_after_outside_content(request: Request) -> None:
    """403 for a bot whose turn read outside content, unless the user asked for a change to a bot."""
    capability = request.headers.get(TASK_TURN_CONTEXT_HEADER)
    if not capability:
        return
    try:
        context = open_task_turn_context(capability)
    except TaskTurnContextError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    turn = ContentTurn(context.bot_id, context.user_id, context.turn_id, context.trigger_message_id)
    try:
        held = await asyncio.to_thread(_held, turn, f"{request.method} {request.url.path}", await request.body())
    except Exception as exc:
        logger.warning("instruction guard: provenance unavailable for %s", request.url.path, exc_info=True)
        raise HTTPException(status_code=503, detail={
            "code": "content_provenance_unavailable",
            "message": "Couldn't check what this turn has read, so nothing was changed. Try again."}) from exc
    if held:
        raise HTTPException(status_code=403, detail={
            "code": "held_after_outside_content",
            "message": f"Nothing was changed. {HELD_SAVES['instructions']}"})


async def refuse_profile_edit_after_outside_content(request: Request, fields: Iterable[str]) -> None:
    """The same for a profile write, when it sends a field that ends up in a prompt."""
    if not INSTRUCTION_FIELDS.isdisjoint(fields):
        await refuse_after_outside_content(request)


#: As a route's ``dependencies=``: every write it takes changes what bots are told.
WRITES_INSTRUCTIONS = [Depends(refuse_after_outside_content)]
