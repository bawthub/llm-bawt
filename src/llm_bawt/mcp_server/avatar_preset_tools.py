"""``avatar_preset``: a bot changes the user's avatar or its saved preset (TASK-3460, TASK-4510).

BawtHub owns avatar models, presets and the user's chosen model; this checks
the signed caller and asks BawtHub for the caller's own user. BawtHub saves the
choice like the viewer's own avatar and Presets pickers do and tells open viewers.
"""
from __future__ import annotations

from llm_bawt.bot_access import BotAccessError
from llm_bawt.integrations import notify_bell
from .bot_access_identity import signed_caller
from .registry import mcp
from .tool_access import Access

AVATAR_PRESET_PATH = "/internal/avatar-preset"
_SAVED = ("Saved; an open avatar view changes to it. This does not say one is open: "
          "ui_navigate path=/avatar shows your avatar and reports whether it did.")

# TASK-4992: an avatar is only the default once the user asks for that.
_FOR_NOW = ("Worn just for now, not saved as your avatar: an avatar view already open on you wears it until it "
            "changes bots or closes, unless the user keeps it from the notice there. If none was open, use "
            "ui_navigate path=/avatar first, then change it again. To put a preset on it, pass avatar and preset "
            "together. Only if the user asked for it as the default, pass set_default=true.")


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
        "Your avatar and its presets (outfits). Omit both to list them and what's active; "
        "avatar=<name> (just for now) or preset=<name> changes it. set_default=true with avatar "
        "makes it the default for every unpinned bot: only when the user asks for that."
    ),
)
async def avatar_preset(
    bot_id: str,
    preset: str | None = None,
    avatar: str | None = None,
    set_default: bool = False,
) -> dict:
    """List or change the avatar shown for you and its saved presets (outfits)."""
    bot_id = bot_id.strip().lower()
    change: dict = {key: value.strip() for key, value in (("avatar", avatar), ("preset", preset)) if value}
    if set_default:
        change["setDefault"] = True
    try:
        user_id = signed_caller(bot_id).user_id
    except BotAccessError as error:
        return {"error": f"refused:{error.code}"}
    params = {"user": user_id, "bot": bot_id}
    async with _http() as http:
        if not change:
            response = await http.get(AVATAR_PRESET_PATH, params=params)
        else:
            response = await http.post(AVATAR_PRESET_PATH, params=params, json=change)
    if not response.is_success:
        return _error(response)
    body = response.json()
    if not change:
        return body
    message = _FOR_NOW if body.get("just_for_now") else _SAVED
    return {**body, "message": f"{message} A bot with an avatar pinned keeps its own." if set_default else message}
