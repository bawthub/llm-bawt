"""``avatar_preset``: a bot lists or applies saved presets (outfits) for its avatar (TASK-3460).

BawtHub owns avatar models, presets and the user's chosen model; this checks
the signed caller and asks BawtHub for the caller's own user. BawtHub picks the
avatar (the model linked to the bot, else the one the user shows), applies the
preset like the Presets panel does and tells open viewers.
"""
from __future__ import annotations

import asyncio
from typing import Annotated

from pydantic import Field

from llm_bawt.bot_access import BotAccessError
from llm_bawt.integrations import notify_bell
from .registry import mcp

Identifier = Annotated[str, Field(min_length=1, max_length=64)]
AVATAR_PRESET_PATH = "/internal/avatar-preset"


def _http():
    return notify_bell.bell_http()


def _caller(bot_id: str, arguments: dict) -> tuple[str | None, str | None]:
    """``(user_id, refusal)`` for a signed caller acting as ``bot_id``."""
    from . import bot_access_identity
    try:
        caller = bot_access_identity.trusted_caller("avatar_preset", arguments)
    except BotAccessError:
        return None, "refused:caller_unverified"
    if caller is None or not getattr(caller, "user_id", None):
        return None, "refused:caller_unverified"
    if caller.bot_id != bot_id:
        return None, "refused:caller_mismatch"
    return caller.user_id, None


def _error(response) -> dict:
    try:
        detail = response.json().get("error")
    except ValueError:
        detail = None
    return {"error": detail or f"HTTP {response.status_code}"}


@mcp.tool()
async def avatar_preset(
    bot_id: Identifier,
    preset: Annotated[str | None, Field(min_length=1, max_length=120)] = None,
) -> dict:
    """Your avatar's saved presets (outfits). Omit preset to list them and see the active one; preset=<name> puts it on, live."""
    bot_id = bot_id.strip().lower()
    name = preset.strip() if preset else None
    arguments = {"bot_id": bot_id, "preset": name}
    user_id, refusal = await asyncio.to_thread(_caller, bot_id, arguments)
    if refusal:
        return {"error": refusal}
    params = {"user": user_id, "bot": bot_id}
    async with _http() as http:
        if name is None:
            response = await http.get(AVATAR_PRESET_PATH, params=params)
        else:
            response = await http.post(AVATAR_PRESET_PATH, params=params, json={"preset": name})
    return response.json() if response.is_success else _error(response)
