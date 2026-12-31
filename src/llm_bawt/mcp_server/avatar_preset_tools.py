"""``avatar_preset``: a bot changes the user's avatar or its saved preset (TASK-3460, TASK-4510).

BawtHub owns avatar models, presets and the user's chosen model; this checks
the signed caller and asks BawtHub for the caller's own user. BawtHub saves the
choice like the viewer's own avatar and Presets pickers do and tells open viewers.
A VRM the user attached in this bot's chat can become an avatar too (TASK-5113):
this finds the upload, BawtHub checks the file and adds it.
"""
from __future__ import annotations

import asyncio
import re
from typing import Any

from llm_bawt.bot_access import BotAccessError
from llm_bawt.integrations import notify_bell
from .bot_access_identity import signed_caller
from .media_generation_tools import may_read_asset
from .registry import mcp
from .tool_access import Access

AVATAR_PRESET_PATH = "/internal/avatar-preset"
#: BawtHub fetches, checks and compares a file of up to 100 MB before it answers.
ADD_TIMEOUT_SECONDS = 150.0
_IS_IT_OPEN = ("This does not say one is open: ui_navigate path=/avatar shows your avatar and reports "
               "whether it did.")
_SAVED = f"Saved; an open avatar view changes to it. {_IS_IT_OPEN}"
_KEPT = ("Saved as your own avatar, on every device and after a reload; other bots keep theirs. "
         f"An open avatar view changes to it. {_IS_IT_OPEN}")

# TASK-4992: an avatar is only the default once the user asks for that.
_FOR_NOW = ("Worn just for now, not saved as your avatar: an avatar view already open on you wears it until it "
            "changes bots or closes, unless the user keeps it from the notice there. If none was open, use "
            "ui_navigate path=/avatar first, then change it again. To put a preset on it, pass avatar and preset "
            "together. If the user asked for it to be your avatar, pass avatar with keep=true. Only if they asked "
            "for it as the default, pass set_default=true.")


def _http():
    return notify_bell.bell_http()


def _error(response) -> dict:
    try:
        detail = response.json().get("error")
    except ValueError:
        detail = None
    return {"error": detail or f"HTTP {response.status_code}"}


def _plain(name: str) -> str:
    """A file name without what a harness may have changed in it: case, spaces and punctuation."""
    return re.sub(r"[\W_]+", "", name).casefold()


def _find_upload(bot_id: str, user_id: str, named: str) -> dict[str, Any]:
    """The newest file the user attached in this bot's chat under that name or upload ID, or ``{"error"}``."""
    from llm_bawt.media import get_media_store
    from llm_bawt.memory.storage import get_storage

    store = get_media_store()
    wanted = re.split(r"[/\\]", named)[-1]
    vrms: list[str] = []
    for asset_id in get_storage().get_backend(bot_id).attached_files(user_id=user_id):
        asset = store.stat(asset_id)
        if asset is None or not may_read_asset(store, asset_id):
            continue
        filename = asset.filename or ""
        if wanted == asset_id or (_plain(wanted) and _plain(filename) == _plain(wanted)):
            return {"asset": asset_id, "filename": filename}
        if filename.lower().endswith(".vrm") and filename not in vrms:
            vrms.append(filename)
    there = f"VRM files attached here: {', '.join(vrms[:5])}." if vrms else (
        "Ask the user to drop a .vrm file into this chat, like any other file; there is no upload page.")
    return {"error": f'No file named "{wanted[:120]}" is attached in this chat. {there}'}


@mcp.tool(
    access=Access.NOT_HISTORY,  # TASK-3460: the caller's own user and avatar
    description=(
        "Your avatar and its presets (outfits). No options lists them and what's active; "
        "avatar=<name> (just for now) or preset=<name> changes it. vrm_file=<file name> adds a VRM the user "
        "attached in this chat; there's no upload page. Only when the user asks: keep=true makes it your own "
        "avatar for good, set_default=true the default for every unpinned bot."
    ),
)
async def avatar_preset(
    bot_id: str,
    preset: str | None = None,
    avatar: str | None = None,
    vrm_file: str | None = None,
    keep: bool = False,
    set_default: bool = False,
) -> dict:
    """List, change, add or keep the avatar shown for you, and its saved presets (outfits)."""
    bot_id = bot_id.strip().lower()
    change: dict = {key: value.strip() for key, value in (("avatar", avatar), ("preset", preset)) if value}
    if set_default:
        change["setDefault"] = True
    if keep:
        change["keep"] = True
    try:
        user_id = signed_caller(bot_id).user_id
    except BotAccessError as error:
        return {"error": f"refused:{error.code}"}
    wait: dict[str, Any] = {}
    if vrm_file and vrm_file.strip():
        upload = await asyncio.to_thread(_find_upload, bot_id, user_id, vrm_file.strip())
        if "error" in upload:
            return upload
        change["upload"] = upload
        wait["timeout"] = ADD_TIMEOUT_SECONDS
    params = {"user": user_id, "bot": bot_id}
    async with _http() as http:
        if not change:
            response = await http.get(AVATAR_PRESET_PATH, params=params)
        else:
            response = await http.post(AVATAR_PRESET_PATH, params=params, json=change, **wait)
    if not response.is_success:
        return _error(response)
    body = response.json()
    if not change:
        return body
    message = _FOR_NOW if body.get("just_for_now") else _KEPT if body.get("kept") else _SAVED
    return {**body, "message": f"{message} A bot with an avatar pinned keeps its own." if set_default else message}
