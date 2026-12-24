"""``avatar_preset``: a bot lists or applies saved presets (outfits) for its avatar (TASK-3460).

BawtHub owns avatar models, presets and the user's chosen model; this checks
the signed caller and asks BawtHub for the caller's own user. BawtHub picks the
avatar (the model linked to the bot, else the one the user shows), applies the
preset like the Presets panel does and tells open viewers.
"""
from __future__ import annotations

from typing import Annotated

from pydantic import Field

from llm_bawt.bot_access import BotAccessError
from llm_bawt.integrations import notify_bell
from .bot_access_identity import signed_caller
from .registry import mcp
from .tool_access import Access

Identifier = Annotated[str, Field(min_length=1, max_length=64)]
AVATAR_PRESET_PATH = "/internal/avatar-preset"


def _http():
    return notify_bell.bell_http()


def _error(response) -> dict:
    try:
        detail = response.json().get("error")
    except ValueError:
        detail = None
    return {"error": detail or f"HTTP {response.status_code}"}


@mcp.tool(
    access=Access.NOT_HISTORY,  # TASK-3460: the caller's own user and avatar
    description=(
        "Your avatar's saved presets (outfits). Omit preset to list them and see the active "
        "one; preset=<name> puts it on, live."
    ),
)
async def avatar_preset(
    bot_id: Identifier,
    preset: Annotated[str | None, Field(min_length=1, max_length=120)] = None,
) -> dict:
    """Your avatar's saved presets (outfits). Omit preset to list them and see the active one; preset=<name> puts it on, live."""
    bot_id = bot_id.strip().lower()
    name = preset.strip() if preset else None
    try:
        user_id = signed_caller(bot_id).user_id
    except BotAccessError as error:
        return {"error": f"refused:{error.code}"}
    params = {"user": user_id, "bot": bot_id}
    async with _http() as http:
        if name is None:
            response = await http.get(AVATAR_PRESET_PATH, params=params)
        else:
            response = await http.post(AVATAR_PRESET_PATH, params=params, json={"preset": name})
    return response.json() if response.is_success else _error(response)
