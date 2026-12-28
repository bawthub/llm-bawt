"""``attachment_get``: load an upload into the turn (TASK-471, TASK-4511).

A bot is often handed an image only as a reference: a chat upload id
(``ma_…``), a chat upload URL, a task-UI serve path
(``/api/uploads/serve/originals/…``) or a task whose card carries images.
The public origin sits behind sign-in, so guessing a host to fetch the path
fails. This tool resolves the reference server-side and returns the image as
an MCP image block, which works in every harness and in headless runs.

- Chat uploads are read from llm-bawt's own media store (the preview variant,
  which is what vision inlining uses elsewhere).
- A long picture comes back in readable parts, as in chat (TASK-4662).
- Task-UI uploads are fetched from BawtHub's serve route on its internal
  address (``service_urls.web_url``), which needs no sign-in.
- A text, PDF, Word or Excel file attached to the message the calling turn answers comes back
  as text, a chunk at a time. No other stored file can be read this way.
- A task reference returns that card's images, up to ``max_images``.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from agent_bridge.shared_tls import shared_tls
from mcp.server.mcpserver import Image

from llm_bawt.bot_access import BotAccessError
from llm_bawt.media.asset_kinds import image_format, is_tall
from llm_bawt.media.file_text import NoText, file_text
from llm_bawt.media.tall_pictures import Parts, picture_parts
from llm_bawt.service_urls import web_url
from llm_bawt.task_refs import short_task_ref

from .bot_access_identity import current_turn_trigger_message_id, signed_caller
from .media_generation_tools import may_read_asset
from .registry import mcp
from .tool_access import Access
from .task_api import api_get, path_id
from .task_images import ImageRefError, parse_image_ref
from mcp.types import ToolAnnotations

#: Refuse anything larger: an image block this big is not useful in context.
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGES_CAP = 8
#: Characters of a file's text one call returns, and the largest file it reads.
TEXT_CHUNK_CHARS = 20_000
MAX_FILE_BYTES = 100 * 1024 * 1024


def _read_attached_text(ref: str, start: int) -> dict[str, Any] | None:
    """A chunk of an attached file's text, or None when ``ref`` is a picture or names no chat upload."""
    from llm_bawt.media import get_media_store
    from llm_bawt.media.object_store import BlobBackendUnavailable
    from llm_bawt.memory.storage import get_storage

    try:
        asset_id, _stored = parse_image_ref(ref)
    except ImageRefError:
        return None  # reported when it is loaded as a picture
    if not asset_id:
        return None
    store = get_media_store()
    asset = store.stat(asset_id)
    if asset is None or asset.kind == "image":
        return None
    try:
        caller = signed_caller()
    except BotAccessError as exc:
        raise ImageRefError("a file's text can only be read by a bot in its own turn") from exc
    message_id = current_turn_trigger_message_id(caller.bot_id, caller.user_id)
    if not message_id or not may_read_asset(store, asset_id) or not get_storage().get_backend(
            caller.bot_id).user_attached(asset_id, message_id=message_id, user_id=caller.user_id):
        raise ImageRefError(f"upload {asset_id} isn't a file on the message you are answering")
    if (asset.size_bytes or 0) > MAX_FILE_BYTES:
        raise ImageRefError(f"{asset_id} is larger than 100 MB")
    end = start + TEXT_CHUNK_CHARS
    try:
        raw, mime = store.read_variant(asset_id, "original")
        text, complete = file_text(raw, mime, asset.filename, enough=end)
    except NoText as exc:
        raise ImageRefError(f"can't read {asset.filename or asset_id}: {exc}") from exc
    except (LookupError, FileNotFoundError) as exc:
        raise ImageRefError(f"upload {asset_id} has no stored file") from exc
    except BlobBackendUnavailable as exc:
        raise ImageRefError(f"upload storage is unavailable for {asset_id}") from exc
    chunk = {"filename": asset.filename, "mime_type": mime, "text": text[start:end],
             "text_next": end if len(text) > end else None}
    if chunk["text_next"] is None and not complete:
        chunk["note"] = "the file goes on, but no more of it can be read"
    return chunk


def _read_chat_upload(asset_id: str) -> tuple[bytes, str | None]:
    """The picture to show and its MIME before it was stored: a long one whole, others as the preview."""
    from llm_bawt.media import MediaRegistryUnavailable, get_media_store
    from llm_bawt.media.asset_kinds import UnsupportedVariant
    from llm_bawt.media.object_store import BlobBackendUnavailable

    store = get_media_store()
    try:
        if not may_read_asset(store, asset_id):
            raise ImageRefError(f"upload {asset_id} belongs to a private bot")
        asset = store.stat(asset_id)
        mime = getattr(asset, "original_mime_type", None)
        tall = asset is not None and is_tall(asset.width, asset.height, mime)
        data, _mime = store.read_variant(asset_id, "original" if tall else "preview")
    except UnsupportedVariant as exc:
        raise ImageRefError(f"upload {asset_id} is not an image") from exc
    except LookupError as exc:
        raise ImageRefError(f"unknown upload id: {asset_id}") from exc
    except FileNotFoundError as exc:
        raise ImageRefError(f"upload {asset_id} has no stored image") from exc
    except MediaRegistryUnavailable:
        raise  # a tool error: no reference can load until the store is back
    except BlobBackendUnavailable as exc:
        raise ImageRefError(f"upload storage is unavailable for {asset_id}") from exc
    return data, mime


async def _fetch_task_upload(path: str) -> bytes:
    url = f"{web_url()}{path}"
    async with httpx.AsyncClient(verify=shared_tls(), timeout=20.0, follow_redirects=False) as client:
        resp = await client.get(url)
    if resp.status_code == 404:
        raise ImageRefError(f"no stored upload at {path}")
    if resp.status_code != 200:
        raise ImageRefError(f"BawtHub returned {resp.status_code} for {path}")
    if not resp.headers.get("content-type", "").startswith("image/"):
        raise ImageRefError(f"{path} is not an image")
    return resp.content


async def _load(ref: str, part: int, limit: int) -> bytes | Parts:
    """The picture, or up to ``limit`` parts of a long one from ``part`` on."""
    asset_id, stored = parse_image_ref(ref)
    if asset_id:
        data, mime = await asyncio.to_thread(_read_chat_upload, asset_id)
    else:
        data, mime = await _fetch_task_upload(stored), None
    parts = await asyncio.to_thread(
        picture_parts, data, first=part, limit=limit, mime=mime, more=f'attachment_get ref="{asset_id or stored}"')
    if parts is None and len(data) > MAX_IMAGE_BYTES:
        raise ImageRefError(f"{ref} is larger than {MAX_IMAGE_BYTES} bytes")
    return parts or data


async def _task_image_refs(task_ref: str) -> list[str]:
    task = await api_get(f"/tasks/{path_id(task_ref.upper())}")
    urls = task.get("imageUrls") if isinstance(task, dict) else None
    if not isinstance(urls, list):
        raise ImageRefError(f"{task_ref.upper()} returned no image list")
    return [url for url in urls if isinstance(url, str)]


@mcp.tool(
    name="attachment_get",
    access=Access.NOT_HISTORY,
    description="See an uploaded image (ma_ id, URL/path, TASK-N) or read this message's files as text.",
    # max_images and part are named when images or parts were left out
    published_fields=("ref", "text_from"),
    structured_output=False,
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def attachment_get(ref: str, max_images: int = 4, text_from: int = 0, part: int = 1) -> list[Any]:
    """Load an uploaded image, or an attached file's text, into this turn.

    ``ref``: a chat upload id (``ma_…``), an upload URL or path (chat upload
    or ``/api/uploads/serve/…``, with or without the BawtHub host), or a
    task (``TASK-N``) to load that card's images (in stored order, at most
    ``max_images``, capped at 8). No host or sign-in needed.
    A text, PDF, Word or Excel file on the message this turn answers returns
    ``text``, 20,000 characters from ``text_from``; pass ``text_next`` to read on.
    A long picture comes as labelled parts, top to bottom, at most 8 a call;
    ``part`` is the first one to show.
    Returns image blocks plus a short info entry; a reference that can't be
    loaded comes back as ``{"ref", "error"}`` without failing the others.
    """
    value = (ref or "").strip()
    limit = max(1, min(int(max_images or 1), MAX_IMAGES_CAP))
    try:
        if short_task_ref(value):
            refs = await _task_image_refs(value)
            if not refs:
                return [{"ref": value.upper(), "images": 0, "note": "this task has no images"}]
        else:
            refs = [value]
            chunk = await asyncio.to_thread(_read_attached_text, value, max(0, int(text_from or 0)))
            if chunk is not None:
                return [{"ref": value, **chunk}]
    except ImageRefError as exc:
        return [{"ref": value, "error": str(exc)}]
    except httpx.HTTPError as exc:
        return [{"ref": value, "error": f"task lookup failed: {exc}"}]

    blocks: list[Any] = []
    loaded: list[dict[str, Any]] = []
    shown = refs[:limit]
    for index, item in enumerate(shown):
        # Every other image still to come keeps its place.
        room = MAX_IMAGES_CAP - len(blocks) - (len(shown) - index - 1)
        try:
            data = await _load(item, max(1, int(part or 1)) if len(refs) == 1 else 1, room)
        except ImageRefError as exc:
            loaded.append({"ref": item, "error": str(exc)})
            continue
        except httpx.HTTPError as exc:
            loaded.append({"ref": item, "error": f"fetch failed: {exc}"})
            continue
        if isinstance(data, Parts):
            blocks += [Image(data=picture, format="webp") for picture in data.pictures]
            entry = {"ref": item, "parts": f"{data.first}-{data.last} of {data.total}"}
            if data.next:
                entry["note"] = f'ref="{item}", part={data.next} shows the next parts'
            loaded.append(entry)
            continue
        blocks.append(Image(data=data, format=image_format(data) or "png"))
        loaded.append({"ref": item, "bytes": len(data)})
    info: dict[str, Any] = {"ref": value, "images": len(blocks), "items": loaded}
    if len(refs) > limit:
        info["omitted"] = len(refs) - limit
        info["note"] = f"max_images, up to {MAX_IMAGES_CAP}, loads more"
    return [*blocks, info]
