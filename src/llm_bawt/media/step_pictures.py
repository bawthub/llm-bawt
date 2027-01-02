"""Pictures a tool puts in the user's chat without spending the model's tokens (TASK-4657).

The tool stores the picture and starts its answer with the id. The app reads the
id back from the saved result (:func:`shown_pictures`) and attaches the picture to
the tool's card, so this works the same for every kind of bot.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import re
from collections.abc import Callable

from llm_bawt.media import get_media_store
from llm_bawt.media.assets import MediaAsset, shown_to
from llm_bawt.media.store import MediaStore
from llm_bawt.sessions.private_attachments import bot_is_private

log = logging.getLogger(__name__)

#: The tools that start their answer with the picture's id.
TOOLS = frozenset({"web_browse", "computer_use", "vrchat"})
_ASSET_ID = re.compile(r"ma_[0-9A-Z]{26}")


def as_jpeg(raw: bytes) -> bytes:
    if raw[:2] == b"\xff\xd8":
        return raw
    from PIL import Image

    out = io.BytesIO()
    Image.open(io.BytesIO(raw)).convert("RGB").save(out, "JPEG", quality=75)
    return out.getvalue()


async def store_picture(store: MediaStore, raw: bytes, mime: str, *, source: str, owner: str, bot_id: str | None,
                        private_session: str | None) -> MediaAsset:
    """Store a picture for its owner. A private bot's stays that bot's."""
    private = bool(bot_id) and await asyncio.to_thread(bot_is_private, bot_id)
    return await asyncio.to_thread(
        store.upload, raw_bytes=raw, original_mime=mime, source=source, owner_user_id=owner,
        private_bot_id=bot_id if private else None, private_session=private_session, for_bot=bot_id)


async def keep_picture(jpeg: bytes, bot_id: str, user_id: str,
                       private_session: Callable[[], str | None]) -> dict[str, str]:
    """Store a step's picture; ``{"asset_id": ...}`` to start the tool's answer with.
    A failure costs the chat its picture, never the bot its step."""
    try:
        session = await asyncio.to_thread(private_session)
        store = await asyncio.to_thread(get_media_store)
        asset = await store_picture(store, jpeg, "image/jpeg", source="agent_attachment", owner=user_id,
                                    bot_id=bot_id, private_session=session)
        return {"asset_id": asset.id}
    except Exception:
        log.warning("a step's picture was not stored", exc_info=True)
        return {"picture": "not saved, so the user didn't see it"}


def _own_facts(value: object, depth: int = 0) -> dict | None:
    """The tool's own first block, whatever a harness wrapped it in. Only that block is
    read: the ones after it, and every string inside it, may hold words from a page."""
    if depth > 8:
        return None
    if isinstance(value, str):
        rest = value.lstrip()
        try:
            first, end = json.JSONDecoder().raw_decode(rest)
        except ValueError:
            return None
        if not isinstance(first, (dict, list)):
            return None
        return _own_facts(rest[end:] if _is_notice(first) else first, depth + 1)
    if isinstance(value, list):
        blocks = value[1:] if value and _is_notice(value[0]) else value
        return _own_facts(blocks[0], depth + 1) if blocks else None
    if isinstance(value, dict):
        if value.get("untrusted_content") is True:
            return _own_facts(value.get("data"), depth + 1)
        for wrapper in ("content", "result"):
            if isinstance(value.get(wrapper), (list, str)):
                return _own_facts(value[wrapper], depth + 1)
        return _own_facts(value.get("text"), depth + 1) if value.get("type") == "text" else value
    return None


def _is_notice(block: object) -> bool:
    """The label ``label_mcp_output`` puts before a list of blocks."""
    if isinstance(block, dict) and block.get("type") == "text":
        try:
            block = json.loads(block.get("text") or "")
        except ValueError:
            return False
    data = block.get("data") if isinstance(block, dict) and block.get("untrusted_content") is True else None
    return isinstance(data, dict) and set(data) == {"applies_to"}


def shown_pictures(tool_name: str, result: object) -> list[dict[str, str]]:
    """Attachment refs of the picture a finished call stored."""
    if (tool_name or "").split("__")[-1] not in TOOLS:
        return []
    found = (_own_facts(result) or {}).get("asset_id")
    return [{"asset_id": found, "kind": "image"}] if isinstance(found, str) and _ASSET_ID.fullmatch(found) else []


def may_show(asset: dict | None, bot_id: str, user_id: str) -> bool:
    """Whether a picture named in a result belongs in this bot's chat with this user."""
    return bool(asset) and shown_to(asset, user_id) and asset.get("private_bot_id") in (None, bot_id)
