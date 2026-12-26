"""What a bot without a filesystem is told about its message's files (TASK-3837).

Agent bots get attachments as files on disk (:mod:`agent_turn_files`). A chat
bot has no filesystem, and an agent has none while computer access is off
(TASK-4511), so the turn carries a note instead: every file's name, type and
size, and the text of text files and PDFs up to a cap. The note is
outbound-only: it reaches the model with this turn and is never stored or
repeated on later turns.
"""

from __future__ import annotations

import base64
import logging
import re
from typing import Any

from .agent_turn_files import MAX_FILE_BYTES, _unavailable
from ..media.file_text import NoText, file_text, is_pdf
from ..sessions.private_attachments import clean_mime
from ..prompts.text import prompt_text

logger = logging.getLogger(__name__)

#: Most file text one turn carries, shared by its files. A model with a small
#: context gets less: about a quarter of it.
MAX_TEXT_CHARS = 40_000
MIN_TEXT_CHARS = 2_000

PDF_TOOL = "pdf_convert"
TEXT_TOOL = "attachment_get"
PRIVATE_REASON = "this private bot takes images only, so the file was not read"

_CLOSE_TAG = re.compile(r"</(\s*attached_file)", re.IGNORECASE)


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
    lines = [_line(e.get("filename"), e.get("mimeType"), e.get("size_bytes"),
                   f"you can't read it: {e['unavailable']}") for e in unavailable]
    lost_images = sum(r.get("kind") == "image" for r in refs) - len(images or [])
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
                lines.append(_line(name, mime, size, "you can't read it: larger than 100 MB"))
                continue
            if pdf_readable is None and is_pdf(mime, name):
                pdf_readable = _can_convert_pdf(llm_bawt)
            if pdf_readable and is_pdf(mime, name):
                lines.append(_line(name, mime, size, (
                    f'read it with the {PDF_TOOL} tool, ref "{asset_id}" and text_from 0, before '
                    f'answering about it (load the tool with tool_search "select:{PDF_TOOL}")')))
                continue
            raw, _mime = media_store.read_variant(asset_id, "original")
        except Exception as exc:  # noqa: BLE001 - the bot hears of the file either way
            logger.warning("TASK-3837: attachment %s not readable: %s", asset_id, type(exc).__name__)
            lines.append(_line(name, mime, size, "you can't read it: it could not be read from storage"))
            continue
        shown, used = _text_lines(raw, name, mime, left // (len(files) - index))
        lines += shown
        left -= used
    return _file_note(lines)


def locked_turn_files(prompt: str, attachments: list | None, *, window: Any = None,
                      private_session: bool = False) -> tuple[str, list]:
    """An agent turn's prompt and attachments while computer access is off (TASK-4511).

    The bridge would save the files and name paths the bot has no tool to open.
    Their text goes into the prompt instead, and only the pictures the model
    sees directly stay attached. Holds no more than this turn's own files.
    """
    entries = [a for a in attachments or [] if isinstance(a, dict)]
    pictures = [{**a, "skip_save": True} for a in entries if not a.get("save_only")]
    files, lines, lost = [], [], 0
    for entry in entries:
        if not entry.get("save_only"):
            continue
        name, mime = entry.get("filename"), str(entry.get("mimeType") or "")
        if entry.get("unavailable"):
            lines.append(_line(name, mime, None, f"you can't read it: {entry['unavailable']}"))
        elif mime.startswith("image/") and mime != "image/svg+xml":
            lost += 1  # the original of a picture shown inline, unless it didn't load
        else:
            files.append(entry)
    lost -= len(pictures)
    if lost > 0:
        lines.append(f"- {lost} image(s): you can't see them, they could not be loaded")
    left = _room(window)
    for index, entry in enumerate(files):
        # Only a stored file can be read on in, and only during this turn.
        ref = None if private_session or entry.get("no_store") else entry.get("asset_id")
        shown, used = _text_lines(
            base64.b64decode(entry.get("content") or ""), entry.get("filename"), entry.get("mimeType"),
            left // (len(files) - index), ref=ref)
        lines += shown
        left -= used
    if any(entry.get("no_store") for entry in entries):
        # The file's text is in the prompt now, so the command must still be sealed.
        pictures.append({"no_store": True, "skip_save": True})
    note = _file_note(lines)
    return (f"{prompt}\n\n{note}" if note else prompt), pictures


def _file_note(lines: list[str]) -> str | None:
    return prompt_text("chat.attached_file_text", variables={"files": "\n".join(lines)}) if lines else None


def _text_lines(raw: bytes, name: Any, mime: str | None, room: int, *,
                ref: str | None = None) -> tuple[list[str], int]:
    """One file's lines in the note, and how many characters of its text they hold.

    ``ref`` is the upload a bot can read on in with :data:`TEXT_TOOL`.
    """
    try:
        text, complete = file_text(raw, mime, name, enough=room)
    except NoText as exc:
        return [_line(name, mime, len(raw), f"you can't read it: {exc}")], 0
    shown = text[:room]
    if complete and len(shown) == len(text):
        status = "its full text follows"
    else:
        rest = (f'read on with the {TEXT_TOOL} tool, ref "{ref}" and text_from {len(shown)}, if the answer '
                "may be further in; that works only while answering this message" if ref else "the rest was cut, so say so if it matters")
        status = (f"its first {len(shown)}{f' of {len(text)}' if complete else ''} characters follow; {rest}")
    body = _CLOSE_TAG.sub(r"<\\/\1", shown)
    return [_line(name, mime, len(raw), status),
            f'<attached_file name="{_clean_name(name)}">\n{body}\n</attached_file>'], len(shown)


def _line(name: Any, mime: str | None, size: int | None, status: str) -> str:
    from ..media.serializers import _fmt_size

    details = ", ".join(filter(None, [mime or "unknown type", _fmt_size(size)]))
    return f"- {_clean_name(name)} ({details}): {status}"


def _clean_name(name: Any) -> str:
    """A client-chosen name on one line, without markup."""
    return re.sub(r"[\x00-\x1f\x7f<>\"\u2028\u2029]+", "_", str(name or "")).strip()[:120] or "unnamed file"


def _text_budget(llm_bawt: Any) -> int:
    """Characters of file text this bot's model has room for."""
    try:
        _, _, tokens = llm_bawt.config.resolve_context_budget(
            getattr(llm_bawt.client, "model_alias", None))
        return _room(tokens)
    except Exception:  # noqa: BLE001 - an unknown budget must not lose the file
        logger.debug("TASK-3837: context budget unavailable", exc_info=True)
        return MAX_TEXT_CHARS


def _room(tokens: Any) -> int:
    """A quarter of a context of ``tokens``, at about four characters a token."""
    return min(MAX_TEXT_CHARS, max(MIN_TEXT_CHARS, int(tokens))) if tokens else MAX_TEXT_CHARS


def _can_convert_pdf(llm_bawt: Any) -> bool:
    """This turn's tools include the PDF converter and the converter is running."""
    from ..core.base import uses_tool_loop

    mcp = getattr(llm_bawt, "bawthub_mcp", None)
    if mcp is None or not uses_tool_loop(llm_bawt, is_agent_backend=False):
        return False
    if PDF_TOOL not in mcp.cached_names():
        return False
    from ..mcp_server.pdf_tools import converter_ready

    return converter_ready()
