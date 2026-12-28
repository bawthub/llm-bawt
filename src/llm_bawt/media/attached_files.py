"""The note that carries a message's files to a bot that can't open files.

That is every chat bot, and an agent while computer access is off (TASK-4511):
each file's name, type and size, and the text of text, PDF, Word and Excel files up to a cap.
"""

from __future__ import annotations

import base64
import re
from typing import Any

from ..prompts.text import prompt_text
from .file_text import NoText, file_text
from .tall_pictures import picture_count

#: Most file text one turn carries, shared by its files. A model with a small
#: context gets less: about a quarter of it.
MAX_TEXT_CHARS = 40_000
MIN_TEXT_CHARS = 2_000

#: Reads on in a stored file that was cut.
TEXT_TOOL = "attachment_get"

_CLOSE_TAG = re.compile(r"</(\s*attached_file)", re.IGNORECASE)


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
            lines.append(file_line(name, mime, None, f"you can't read it: {entry['unavailable']}"))
        elif mime.startswith("image/") and mime != "image/svg+xml":
            lost += 1  # the original of a picture shown inline, unless it didn't load
        else:
            files.append(entry)
    lost -= picture_count(pictures)
    if lost > 0:
        lines.append(f"- {lost} image(s): you can't see them, they could not be loaded")
    left = text_room(window)
    for index, entry in enumerate(files):
        # Only a stored file can be read on in, and only during this turn.
        ref = None if private_session or entry.get("no_store") else entry.get("asset_id")
        shown, used = text_lines(
            base64.b64decode(entry.get("content") or ""), entry.get("filename"), entry.get("mimeType"),
            left // (len(files) - index), ref=ref)
        lines += shown
        left -= used
    if any(entry.get("no_store") for entry in entries):
        # The file's text is in the prompt now, so the command must still be sealed.
        pictures.append({"no_store": True, "skip_save": True})
    note = file_note(lines)
    return (f"{prompt}\n\n{note}" if note else prompt), pictures


def file_note(lines: list[str]) -> str | None:
    return prompt_text("chat.attached_file_text", variables={"files": "\n".join(lines)}) if lines else None


def text_lines(raw: bytes, name: Any, mime: str | None, room: int, *,
                ref: str | None = None) -> tuple[list[str], int]:
    """One file's lines in the note, and how many characters of its text they hold.

    ``ref`` is the upload a bot can read on in with :data:`TEXT_TOOL`.
    """
    try:
        text, complete = file_text(raw, mime, name, enough=room)
    except NoText as exc:
        return [file_line(name, mime, len(raw), f"you can't read it: {exc}")], 0
    shown = text[:room]
    if complete and len(shown) == len(text):
        status = "its full text follows"
    else:
        rest = (f'read on with the {TEXT_TOOL} tool, ref "{ref}" and text_from {len(shown)}, if the answer '
                "may be further in; that works only while answering this message" if ref else "the rest was cut, so say so if it matters")
        status = (f"its first {len(shown)}{f' of {len(text)}' if complete else ''} characters follow; {rest}")
    body = _CLOSE_TAG.sub(r"<\\/\1", shown)
    return [file_line(name, mime, len(raw), status),
            f'<attached_file name="{_clean_name(name)}">\n{body}\n</attached_file>'], len(shown)


def file_line(name: Any, mime: str | None, size: int | None, status: str) -> str:
    from .serializers import _fmt_size

    details = ", ".join(filter(None, [mime or "unknown type", _fmt_size(size)]))
    return f"- {_clean_name(name)} ({details}): {status}"


def _clean_name(name: Any) -> str:
    """A client-chosen name on one line, without markup."""
    return re.sub(r"[\x00-\x1f\x7f<>\"\u2028\u2029]+", "_", str(name or "")).strip()[:120] or "unnamed file"


def text_room(tokens: Any) -> int:
    """A quarter of a context of ``tokens``, at about four characters a token."""
    return min(MAX_TEXT_CHARS, max(MIN_TEXT_CHARS, int(tokens))) if tokens else MAX_TEXT_CHARS
