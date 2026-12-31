"""The outside-content check for a bot that writes over HTTP what bots are told or know.

The MCP tools refuse a change to a bot's instructions, or a saved fact, once the
turn has read outside content, unless the user's own words in it ask for the
change or state the fact (TASK-5093, TASK-5061). A bot with a shell reaches the
same routes with its signed turn (``bh api``), so they apply the same rules
(TASK-5100, TASK-5103). Only a signed turn is checked: the app, and any caller
without one, is unaffected.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Iterable
from hashlib import sha256
from typing import Any

from fastapi import Depends, HTTPException, Request

from agent_bridge.content_provenance import INSTRUCTION_FIELDS

from ...content_provenance import ContentTurn
from ...profiles import ALL_ROWS
from ...task_turn_context import TASK_TURN_CONTEXT_HEADER, TaskTurnContextError, open_task_turn_context
from ...tools.own_words import HELD_SAVES, is_users_own_fact, user_asked_to_change_a_bot
from ..dependencies import get_content_provenance_store, get_profile_manager, get_service

logger = logging.getLogger(__name__)

#: Whether the user's own words in the turn cover this write: ``(engine, turn) -> bool``.
OwnWords = Callable[[Any, ContentTurn], bool]


def content_store():
    return get_content_provenance_store(get_service().config)


def _held(turn: ContentTurn, route: str, body: bytes, kind: str, own_words: OwnWords) -> bool:
    store = content_store()
    asked = store.seen(turn) and own_words(store.engine, turn)
    return store.admit(
        turn, tool_name=route[:128], write_kind=kind, invocation_hash=sha256(body).hexdigest(),
        action="http", user_asked=asked,
    ).held


async def _refuse_after_outside_content(request: Request, kind: str, own_words: OwnWords) -> None:
    capability = request.headers.get(TASK_TURN_CONTEXT_HEADER)
    if not capability:
        return
    try:
        context = open_task_turn_context(capability)
    except TaskTurnContextError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    turn = ContentTurn(context.bot_id, context.user_id, context.turn_id, context.trigger_message_id)
    route = f"{request.method} {request.url.path}"
    try:
        held = await asyncio.to_thread(_held, turn, route, await request.body(), kind, own_words)
    except Exception as exc:
        logger.warning("outside-content check: provenance unavailable for %s", request.url.path, exc_info=True)
        raise HTTPException(status_code=503, detail={
            "code": "content_provenance_unavailable",
            "message": "Couldn't check what this turn has read, so nothing was changed. Try again."}) from exc
    if held:
        raise HTTPException(status_code=403, detail={
            "code": "held_after_outside_content",
            "message": f"Nothing was changed. {HELD_SAVES[kind]}"})


async def refuse_after_outside_content(request: Request) -> None:
    """403 for a bot whose turn read outside content, unless the user asked for a change to a bot."""
    await _refuse_after_outside_content(request, "instructions", user_asked_to_change_a_bot)


async def refuse_profile_edit_after_outside_content(request: Request, fields: Iterable[str]) -> None:
    """The same for a profile write, when it sends a field that ends up in a prompt."""
    if not INSTRUCTION_FIELDS.isdisjoint(fields):
        await refuse_after_outside_content(request)


async def _sent(request: Request) -> dict[str, Any]:
    try:
        body = json.loads(await request.body() or b"{}")
    except ValueError:
        return {}  # the route itself refuses it
    return body if isinstance(body, dict) else {}


async def _refuse_fact(request: Request) -> None:
    """403 for a saved fact, unless it copies what the user typed in this turn, as the ``profile`` tool does."""
    sent = await _sent(request)
    attribute_id = request.path_params.get("attribute_id")

    def users_own(engine: Any, turn: ContentTurn) -> bool:
        if request.method == "DELETE":
            return False
        fact = sent
        if attribute_id is not None:  # the row says whose fact it is, and which
            row = get_profile_manager(get_service().config).get_attribute_by_id(int(attribute_id), ALL_ROWS)
            if row is None:
                return False
            fact = {"entity_type": str(getattr(row.entity_type, "value", row.entity_type)),
                    "entity_id": row.entity_id, "category": row.category, "key": row.key,
                    "value": sent.get("value")}
        return is_users_own_fact(engine, turn, {**fact, "action": "set"})

    await _refuse_after_outside_content(request, "trait", users_own)


#: What a user's or bot's profile says about them in words. The rest is looks and account settings.
_PROFILE_TEXT = frozenset({"display_name", "description", "summary"})


async def _refuse_profile_text(request: Request) -> None:
    """The same for a profile's own text. A bot's goes into its instructions, so it follows their rule."""
    if _PROFILE_TEXT.isdisjoint(await _sent(request)):
        return
    if str(request.path_params.get("entity_type", "")).lower() == "bot":
        await refuse_after_outside_content(request)
    else:
        await _refuse_after_outside_content(request, "trait", lambda _engine, _turn: False)


#: As a route's ``dependencies=``: every write it takes changes what bots are told, or a fact they know.
WRITES_INSTRUCTIONS = [Depends(refuse_after_outside_content)]
WRITES_A_FACT = [Depends(_refuse_fact)]
WRITES_PROFILE_TEXT = [Depends(_refuse_profile_text)]
