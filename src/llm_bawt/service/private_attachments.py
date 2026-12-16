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


def requests_no_store(request: Any) -> bool:
    """The client marked the trailing user message's attachments not to be stored."""
    for message in reversed(getattr(request, "messages", None) or []):
        if getattr(message, "role", None) != "user":
            continue
        content = getattr(message, "content", None)
        return isinstance(content, list) and any(
            isinstance(p, dict) and p.get("no_store") is True for p in content)
    return False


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
        # The block's own markers can't appear inside it, so redaction can't end early.
        text = _MARKER_NAME.sub("private-attachments", text)
        name = _MARKER_NAME.sub("private-attachments", name.replace('"', "'"))
        sections.append(f'<attached_file name="{name}" type="{mime}">\n{text}\n</attached_file>')
        placeholders.append(placeholder("file", name, mime, len(raw)))
    if not sections:
        return "", placeholders
    return "\n\n".join([INLINE_BEGIN, *sections, INLINE_END]), placeholders


INLINE_BEGIN = "<private_attachments note=\"Files the user attached to this message; not stored, available this turn only.\">"
INLINE_END = "</private_attachments>"
_MARKER_NAME = re.compile("private_attachments", re.IGNORECASE)
_INLINE_BLOCK = re.compile(re.escape(INLINE_BEGIN) + r".*?" + re.escape(INLINE_END), re.DOTALL)


def redact_inline_files(text: Any) -> Any:
    """Turn logs keep the outbound message; drop the file bodies from it."""
    if not isinstance(text, str) or INLINE_BEGIN not in text:
        return text
    return _INLINE_BLOCK.sub("[private attachments: not stored]", text)


def redacted_messages(messages: list) -> list:
    """Copies safe for logs: inline file bodies replaced."""
    import copy

    out = []
    for msg in messages:
        content = getattr(msg, "content", None)
        redacted = redact_inline_files(content)
        if redacted is not content:
            msg = copy.copy(msg)
            msg.content = redacted
        out.append(msg)
    return out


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

#: Inline attachment bytes held in this process between durable admission and
#: execution, so the queue row never stores them. Keyed by a random id the row
#: carries instead. A restart in between loses them (the turn runs without).
VAULT_FIELD = "inline_attachment_key"
VAULT_TTL_SECONDS = 3600
_VAULT_MAX = 64
_vault: dict[str, tuple[float, list]] = {}
_vault_lock = __import__("threading").Lock()


def vault_inline_data(payload: dict) -> dict:
    """Payload for the durable queue row: inline bytes moved into the vault."""
    import time
    import uuid

    stripped, changed = strip_inline_data(payload)
    if not changed:
        return payload
    key = uuid.uuid4().hex
    now = time.monotonic()
    with _vault_lock:
        for k in [k for k, (t, _) in _vault.items() if now - t > VAULT_TTL_SECONDS]:
            _vault.pop(k, None)
        while len(_vault) >= _VAULT_MAX:
            _vault.pop(next(iter(_vault)))
        _vault[key] = (now, payload.get("messages") or [])
    return {**stripped, VAULT_FIELD: key}


def restore_inline_data(payload: dict) -> dict:
    """The executing request's payload, with vaulted bytes put back."""
    import time

    key = payload.get(VAULT_FIELD)
    if key is None:
        return payload
    payload = {k: v for k, v in payload.items() if k != VAULT_FIELD}
    with _vault_lock:
        entry = _vault.get(key)
    if entry is None or time.monotonic() - entry[0] > VAULT_TTL_SECONDS:
        return payload
    messages = list(payload.get("messages") or [])
    original = entry[1]
    if messages and original:
        messages[-1] = {**messages[-1], "content": (original[-1] or {}).get("content")}
    return {**payload, "messages": messages}
