"""``home_look_at``: the user's homepage "Look at" list (TASK-3335).

Up to 4 short lines a coordinator picks for the user to look at, each with an
optional app link. BawtHub stores the list and enforces the cap; this checks
the signed caller holds the ``coordinate`` capability and writes for the
caller's own user.
"""
from __future__ import annotations

import asyncio
from typing import Annotated

from pydantic import BaseModel, Field

from llm_bawt.bot_access import BotAccessError
from llm_bawt.bot_tags.capabilities import COORDINATE
from llm_bawt.integrations import notify_bell
from .registry import mcp

Identifier = Annotated[str, Field(min_length=1, max_length=64)]
LOOK_AT_PATH = "/internal/look-at"


class LookAtItemInput(BaseModel):
    text: Annotated[str, Field(min_length=1, max_length=160)]
    link: Annotated[str | None, Field(max_length=2000)] = None


def _http():
    return notify_bell.bell_http()


def _holds_coordinate(bot_id: str) -> bool:
    from llm_bawt.bot_tags import grants
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine
    with get_shared_engine(Config()).connect() as conn:
        return grants.holds_capability(conn, bot_id, COORDINATE)


def _caller(bot_id: str, arguments: dict) -> tuple[str | None, str | None]:
    """``(user_id, refusal)`` for a signed coordinator acting as ``bot_id``."""
    from . import bot_access_identity
    try:
        caller = bot_access_identity.trusted_caller("home_look_at", arguments)
    except BotAccessError:
        return None, "refused:caller_unverified"
    if caller is None or not getattr(caller, "user_id", None):
        return None, "refused:caller_unverified"
    if caller.bot_id != bot_id:
        return None, "refused:caller_mismatch"
    if not _holds_coordinate(bot_id):
        return None, "refused:not_coordinator"
    return caller.user_id, None


def _error(response) -> dict:
    try:
        detail = response.json().get("error")
    except ValueError:
        detail = None
    return {"error": detail or f"HTTP {response.status_code}"}


@mcp.tool()
async def home_look_at(
    bot_id: Identifier,
    items: Annotated[list[LookAtItemInput] | None, Field(max_length=4)] = None,
) -> dict:
    """User's homepage Look at list (coordinators). Omit items to read it; items replaces it (max 4, [] clears). link: app path. REVIEW cards with a Playground check_link show automatically (read returns them as review); don't add those."""
    bot_id = bot_id.strip().lower()
    payload = None if items is None else [item.model_dump() for item in items]
    arguments = {"bot_id": bot_id, "items": payload}
    user_id, refusal = await asyncio.to_thread(_caller, bot_id, arguments)
    if refusal:
        return {"error": refusal}
    async with _http() as http:
        if payload is None:
            response = await http.get(LOOK_AT_PATH, params={"user": user_id})
        else:
            response = await http.put(LOOK_AT_PATH, params={"user": user_id},
                                      json={"items": payload, "by": bot_id})
    return response.json() if response.is_success else _error(response)
