"""Attachments for private bots go into the turn's context, never storage.

TASK-3360. A bot tagged ``private`` gets its user's attachments inline on the
request (``image_url`` data parts and ``file`` parts). Nothing is uploaded to
the media store: images ride the turn as model input, text-like files and
PDFs become model-only text for that turn, and the history row keeps only a
placeholder (name, type, size). Opaque binaries can't be represented in
context; the composer refuses them before sending and the server drops any
that arrive anyway.
"""

from __future__ import annotations

import base64
import re
from typing import Any

from ..bot_tags import BehaviorTag, BotTags

#: Text decoded from one file beyond this many characters is cut off.
MAX_INLINE_TEXT_CHARS = 200_000
#: Pages a PDF is converted to text for, in memory.
PDF_MAX_PAGES = 100

_TEXT_MIME_PREFIXES = ("text/",)
_TEXT_MIMES = frozenset({
    "application/json", "application/xml", "application/x-yaml", "application/yaml",
    "application/javascript", "application/x-sh", "application/sql", "application/toml",
    "application/x-ndjson", "application/csv",
})


def bot_is_private(bot_id: str, engine: Any = None) -> bool:
    """Tag check; an unreadable tag snapshot treats every bot as private."""
    return bool(bot_id) and BotTags(engine).has(bot_id, BehaviorTag.PRIVATE)


def is_text_like(mime: str) -> bool:
    mime = (mime or "").split(";")[0].strip().lower()
    return mime.startswith(_TEXT_MIME_PREFIXES) or mime in _TEXT_MIMES or mime.endswith(("+json", "+xml"))


def placeholder(kind: str, filename: str | None, mime: str, size: int) -> dict[str, Any]:
    """The history record of an attachment that was never stored."""
    return {"kind": kind, "inline": True, "filename": filename or None,
            "mime_type": mime, "size_bytes": size}


def _decode(data: str) -> bytes | None:
    try:
        return base64.b64decode(data, validate=False)
    except Exception:
        return None


async def _pdf_text(raw: bytes) -> str:
    from ..mcp_server.pdf_tools import _convert

    result = await _convert(raw, PDF_MAX_PAGES)
    return str(result.get("markdown") or result.get("text") or "")


async def inline_private_files(message: Any, *, log: Any) -> tuple[str, list[dict[str, Any]]]:
    """Model-only text and history placeholders for a message's ``file`` parts.

    Each part is ``{"type": "file", "file": {"filename", "mime_type", "data"}}``
    with base64 ``data``. Nothing here touches the media store.
    """
    content = getattr(message, "content", None)
    if not isinstance(content, list):
        return "", []
    sections: list[str] = []
    placeholders: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "file":
            continue
        spec = part.get("file") or {}
        name = str(spec.get("filename") or "attachment")
        mime = str(spec.get("mime_type") or "application/octet-stream")
        raw = _decode(str(spec.get("data") or ""))
        if not raw:
            log.warning("TASK-3360: undecodable inline file %s dropped", name)
            continue
        text: str | None = None
        if is_text_like(mime):
            text = raw.decode("utf-8", errors="replace")
        elif mime == "application/pdf":
            try:
                text = await _pdf_text(raw)
            except Exception as exc:
                text = f"(This PDF could not be converted to text: {exc})"
        if text is None:
            log.warning("TASK-3360: opaque inline file %s (%s) dropped", name, mime)
            continue
        if len(text) > MAX_INLINE_TEXT_CHARS:
            text = text[:MAX_INLINE_TEXT_CHARS] + "\n…(truncated)"
        sections.append(f'<attached_file name="{name}" type="{mime}">\n{text}\n</attached_file>')
        placeholders.append(placeholder("file", name, mime, len(raw)))
    if not sections:
        return "", placeholders
    return "\n\n".join([INLINE_BEGIN, *sections, INLINE_END]), placeholders


INLINE_BEGIN = "<private_attachments note=\"Files the user attached to this message; not stored, available this turn only.\">"
INLINE_END = "</private_attachments>"
_INLINE_BLOCK = re.compile(re.escape(INLINE_BEGIN) + r".*?" + re.escape(INLINE_END), re.DOTALL)


def redact_inline_files(text: Any) -> Any:
    """Turn logs keep the outbound message; drop the file bodies from it."""
    if not isinstance(text, str) or INLINE_BEGIN not in text:
        return text
    return _INLINE_BLOCK.sub("[private attachments: not stored]", text)


def strip_inline_data(payload: Any) -> tuple[Any, bool]:
    """A copy of a request payload with inline attachment bytes removed."""
    if not isinstance(payload, dict):
        return payload, False
    changed = False
    messages = []
    for message in payload.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            messages.append(message)
            continue
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url" \
                    and str((part.get("image_url") or {}).get("url", "")).startswith("data:"):
                part = {**part, "image_url": {"url": NOT_STORED}}
                changed = True
            elif isinstance(part, dict) and part.get("type") == "file" and (part.get("file") or {}).get("data"):
                part = {**part, "file": {**part["file"], "data": ""}}
                changed = True
            parts.append(part)
        messages.append({**message, "content": parts})
    return ({**payload, "messages": messages} if changed else payload), changed


NOT_STORED = "not-stored:private-attachment"


def scrub_queued_request(turn_id: str, engine: Any = None) -> bool:
    """Drop inline bytes from the durable queue row that carried this turn.

    Agent turns are admitted through ``inter_bot_deliveries``, whose
    ``payload_json`` keeps the whole request. Once the turn has the bytes in
    memory, the row keeps only the text and placeholders.
    """
    import json

    from sqlalchemy import text as sql

    if engine is None:
        from ..utils.config import Config
        from ..utils.db import get_shared_engine
        engine = get_shared_engine(Config())
    with engine.begin() as conn:
        row = conn.execute(sql("SELECT id, payload_json FROM inter_bot_deliveries "
                               "WHERE turn_id=:turn FOR UPDATE"), {"turn": turn_id}).mappings().first()
        if row is None:
            return False
        payload, changed = strip_inline_data(row["payload_json"])
        if changed:
            conn.execute(sql("UPDATE inter_bot_deliveries SET payload_json=CAST(:payload AS jsonb) "
                             "WHERE id=:id"), {"payload": json.dumps(payload), "id": row["id"]})
        return changed
