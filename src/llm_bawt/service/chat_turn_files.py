"""What a chat bot is told about the files on its user's message (TASK-3837).

Agent bots get attachments as files on disk (:mod:`agent_turn_files`). A chat
bot has no filesystem, so its turn carries the note of
:mod:`llm_bawt.media.attached_files` instead, and how to read a PDF with the
converter, or wear a VRM, when this bot can. The note is outbound-only (``context_suffix``): it
reaches the model with this turn and is never stored or repeated on later turns.
"""

from __future__ import annotations

import logging
from typing import Any

from .agent_turn_files import MAX_FILE_BYTES, _unavailable
from ..media.attached_files import MAX_TEXT_CHARS, file_line, file_note, text_lines, text_room
from ..media.file_text import is_pdf
from ..media.tall_pictures import picture_count
from ..sessions.private_attachments import clean_mime

logger = logging.getLogger(__name__)

PDF_TOOL = "pdf_convert"
AVATAR_TOOL = "avatar_preset"
PRIVATE_REASON = "this private bot takes images only, so the file was not read"


def refused_private_files(message: Any, refs: list[dict] | None) -> list[dict]:
    """``unavailable`` entries for the files a private chat bot doesn't take.

    Reads names, types and sizes only, never content. Call it before
    ``drop_private_files`` removes the parts.
    """
    out: list[dict] = []
    content = getattr(message, "content", None)
    for part in content if isinstance(content, list) else []:
        if isinstance(part, dict) and part.get("type") == "file":
            info = part.get("file") or {}
            data = str(info.get("data") or "").rsplit(",", 1)[-1]
            out.append({
                **_unavailable(clean_mime(info.get("mime_type") or info.get("mimeType")),
                               info.get("filename") or None, PRIVATE_REASON),
                "size_bytes": len(data) * 3 // 4,
            })
    for ref in refs or []:
        if ref.get("asset_id") and ref.get("kind") != "image":
            out.append({**_unavailable("application/octet-stream", None, PRIVATE_REASON),
                        "asset_id": ref["asset_id"]})
    return out


def chat_file_note(llm_bawt: Any, *, refs: list[dict] | None, images: list | None,
                   unavailable: list[dict] | None, media_store: Any) -> str | None:
    """The note for a chat bot's turn, or None when only images (or nothing) came.

    Reads the media store and may ask the PDF converter whether it is up:
    call it off the event loop, after the bot's tool catalog is warm.
    """
    unavailable = list(unavailable or [])
    held = {entry.get("asset_id") for entry in unavailable}
    refs = [r for r in refs or [] if isinstance(r, dict)]
    files = [r["asset_id"] for r in refs
             if r.get("asset_id") and r.get("kind") != "image" and r["asset_id"] not in held]
    lines = [file_line(e.get("filename"), e.get("mimeType"), e.get("size_bytes"),
                   f"you can't read it: {e['unavailable']}") for e in unavailable]
    lost_images = sum(r.get("kind") == "image" for r in refs) - picture_count(images)
    if lost_images > 0:
        lines.append(f"- {lost_images} image(s): you can't see them, they could not be loaded")

    left = _text_budget(llm_bawt) if files else 0
    pdf_readable: bool | None = None
    for index, asset_id in enumerate(files):
        name = mime = size = None
        try:
            meta = media_store.stat(asset_id)
            name, mime, size = meta.filename, clean_mime(meta.mime_type), meta.size_bytes
            if (size or 0) > MAX_FILE_BYTES:
                lines.append(file_line(name, mime, size, "you can't read it: larger than 100 MB"))
                continue
            if str(name or "").lower().endswith(".vrm") and _has_tool(llm_bawt, AVATAR_TOOL):
                lines.append(file_line(name, mime, size, (
                    f"an avatar for you or another bot to wear. If the user wants it as yours, add it with the "
                    f"{AVATAR_TOOL} tool, vrm_file set to this file name and keep=true (load the tool with "
                    f'tool_search "select:{AVATAR_TOOL}")')))
                continue
            if pdf_readable is None and is_pdf(mime, name):
                pdf_readable = _can_convert_pdf(llm_bawt)
            if pdf_readable and is_pdf(mime, name):
                lines.append(file_line(name, mime, size, (
                    f'read it with the {PDF_TOOL} tool, ref "{asset_id}" and text_from 0, before '
                    f'answering about it (load the tool with tool_search "select:{PDF_TOOL}")')))
                continue
            raw, _mime = media_store.read_variant(asset_id, "original")
        except Exception as exc:  # noqa: BLE001 - the bot hears of the file either way
            logger.warning("TASK-3837: attachment %s not readable: %s", asset_id, type(exc).__name__)
            lines.append(file_line(name, mime, size, "you can't read it: it could not be read from storage"))
            continue
        shown, used = text_lines(raw, name, mime, left // (len(files) - index))
        lines += shown
        left -= used
    return file_note(lines)


def _text_budget(llm_bawt: Any) -> int:
    """Characters of file text this bot's model has room for."""
    try:
        _, _, tokens = llm_bawt.config.resolve_context_budget(
            getattr(llm_bawt.client, "model_alias", None))
        return text_room(tokens)
    except Exception:  # noqa: BLE001 - an unknown budget must not lose the file
        logger.debug("TASK-3837: context budget unavailable", exc_info=True)
        return MAX_TEXT_CHARS


def _has_tool(llm_bawt: Any, name: str) -> bool:
    """This turn's tools include the one called ``name``."""
    from ..core.base import uses_tool_loop

    mcp = getattr(llm_bawt, "bawthub_mcp", None)
    return mcp is not None and uses_tool_loop(llm_bawt, is_agent_backend=False) and name in mcp.cached_names()


def _can_convert_pdf(llm_bawt: Any) -> bool:
    """This turn's tools include the PDF converter and the converter is running."""
    if not _has_tool(llm_bawt, PDF_TOOL):
        return False
    from ..mcp_server.pdf_tools import converter_ready

    return converter_ready()
