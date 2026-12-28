"""Pictures a tool puts in the user's chat without spending the model's tokens (TASK-4657).

The tool stores the picture and starts its answer with the id. The app reads the
id back from the saved result (:func:`shown_pictures`) and attaches the picture to
the tool's card, so this works the same for every kind of bot.
"""
from __future__ import annotations

import asyncio
import io
import logging
import re

from llm_bawt.media import get_media_store
from llm_bawt.media.assets import MediaAsset
from llm_bawt.media.store import MediaStore
from llm_bawt.sessions.private_attachments import bot_is_private

from .turn_user import current_private_session

log = logging.getLogger(__name__)

#: The tools that start their answer with the picture's id.
TOOLS = frozenset({"web_browse", "computer_use"})
# Only as the very first field: later text comes from pages and can say anything.
# The backslashes are the layers of JSON a result passes through on its way here.
_FIRST_FIELD = re.compile(r'(?:^\s*\[?\s*|(?:data|text|result)\\*":\s*\\*"?)\{(?:\\*n|\s)*\\*"asset_id\\*":\s*\\*"(ma_[0-9A-Z]{26})\\*"')
_WRAPPER_CHARS = 250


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
        private_bot_id=bot_id if private else None, private_session=private_session)


async def keep_picture(jpeg: bytes, bot_id: str, user_id: str) -> dict[str, str]:
    """Store a step's picture; ``{"asset_id": ...}`` to start the tool's answer with.
    A failure costs the chat its picture, never the bot its step."""
    try:
        session = await asyncio.to_thread(current_private_session)
        store = await asyncio.to_thread(get_media_store)
        asset = await store_picture(store, jpeg, "image/jpeg", source="agent_attachment", owner=user_id,
                                    bot_id=bot_id, private_session=session)
        return {"asset_id": asset.id}
    except Exception:
        log.warning("a step's picture was not stored", exc_info=True)
        return {"picture": "not saved, so the user didn't see it"}


def shown_pictures(tool_name: str, result: object) -> list[dict[str, str]]:
    """Attachment refs of the picture a finished call stored."""
    if (tool_name or "").split("__")[-1] not in TOOLS or not isinstance(result, str):
        return []
    found = _FIRST_FIELD.search(result)
    return [{"asset_id": found.group(1), "kind": "image"}] if found and found.start() < _WRAPPER_CHARS else []
