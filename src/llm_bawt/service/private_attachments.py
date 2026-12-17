"""Attachments for private bots go into the turn's context, never storage.

TASK-3360. A bot tagged ``private`` gets its user's attachments inline on the
request as ``image_url`` data parts. Nothing is uploaded to the media store:
images ride the turn as model input and the history row keeps only a
placeholder (name, type, size). Other files are not put into context: the
composer refuses them before sending and the server drops any that arrive.
"""

from __future__ import annotations

import re
from typing import Any

from ..bot_tags import BehaviorTag, BotTags

def bot_is_private(bot_id: str, engine: Any = None) -> bool:
    """Tag check; an unreadable tag snapshot treats every bot as private."""
    return bool(bot_id) and BotTags(engine).has(bot_id, BehaviorTag.PRIVATE)


def has_attachments(request: Any) -> bool:
    """The trailing user message carries attachments (non-text parts or ids).

    Text-only turns skip the per-request tag read: privacy only changes how
    attachments are handled, so the chat hot path stays tag-free.
    """
    for message in reversed(getattr(request, "messages", None) or []):
        if getattr(message, "role", None) != "user":
            continue
        if getattr(message, "attachment_ids", None):
            return True
        content = getattr(message, "content", None)
        return isinstance(content, list) and any(
            isinstance(p, dict) and p.get("type") not in (None, "text") for p in content)
    return False


def requests_no_store(request: Any) -> bool:
    """The client marked the trailing user message's attachments not to be stored."""
    for message in reversed(getattr(request, "messages", None) or []):
        if getattr(message, "role", None) != "user":
            continue
        content = getattr(message, "content", None)
        return isinstance(content, list) and any(
            isinstance(p, dict) and p.get("no_store") is True for p in content)
    return False


def clean_mime(value: Any) -> str:
    """Bare ``type/subtype`` only: parameters and odd characters dropped, so a
    client-chosen type can't carry markup into the model text or the logs."""
    base = str(value or "").split(";")[0].strip().lower()
    base = re.sub(r"[^a-z0-9.+/-]", "", base)
    return base if re.fullmatch(r"[a-z0-9.+-]+/[a-z0-9.+-]+", base) else "application/octet-stream"


def placeholder(kind: str, filename: str | None, mime: str, size: int) -> dict[str, Any]:
    """The history record of an attachment that was never stored."""
    return {"kind": kind, "inline": True, "filename": filename or None,
            "mime_type": mime, "size_bytes": size}


def drop_private_files(message: Any, *, log: Any) -> int:
    """Private bots take images only; ``file`` parts are never read or stored.

    The composer refuses them before sending. Any that arrive anyway are
    dropped here, unread, and the count is returned for the log.
    """
    content = getattr(message, "content", None)
    if not isinstance(content, list):
        return 0
    kept = [p for p in content if not (isinstance(p, dict) and p.get("type") == "file")]
    dropped = len(content) - len(kept)
    if dropped:
        message.content = kept
        log.warning("TASK-3360: %d file attachment(s) to a private bot dropped unread", dropped)
    return dropped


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
#: execution, so the queue row never stores them. Keyed by a keyed hash of the
#: bytes (salt lives only in this process): an identical retry gets the same
#: key, different bytes a different one, and the row reveals nothing about the
#: content. A restart, TTL or eviction loses them; the turn then fails visibly.
VAULT_FIELD = "inline_attachment_key"
VAULT_TTL_SECONDS = 3600
_VAULT_MAX = 64
_vault: dict[str, tuple[float, list]] = {}
_vault_lock = __import__("threading").Lock()
_VAULT_SALT = __import__("secrets").token_bytes(32)

#: Shown to the user when a turn's attachment is gone before it ran.
VAULT_MISS_MESSAGE = (
    "The file attached to this message was held in memory only (this bot is private) "
    "and was lost before the reply started, after a restart or a long wait. "
    "Attach it again and resend."
)


class InlineAttachmentLost(RuntimeError):
    """The vaulted bytes of a private attachment are gone."""


def _vault_key(messages: list) -> str:
    import hashlib
    import hmac
    import json

    body = json.dumps(messages, sort_keys=True, default=str).encode()
    return hmac.new(_VAULT_SALT, body, hashlib.sha256).hexdigest()


def vault_inline_data(payload: dict) -> dict:
    """Payload for the durable queue row: inline bytes moved into the vault."""
    import time

    stripped, changed = strip_inline_data(payload)
    if not changed:
        return payload
    key = _vault_key(payload.get("messages") or [])
    now = time.monotonic()
    with _vault_lock:
        for k in [k for k, (t, _) in _vault.items() if now - t > VAULT_TTL_SECONDS]:
            _vault.pop(k, None)
        _vault.pop(key, None)  # a retry refreshes its entry
        while len(_vault) >= _VAULT_MAX:
            _vault.pop(next(iter(_vault)))
        _vault[key] = (now, payload.get("messages") or [])
    return {**stripped, VAULT_FIELD: key}


def restore_inline_data(payload: dict) -> dict:
    """The executing request's payload, with vaulted bytes put back.

    Raises :class:`InlineAttachmentLost` when they are gone, so the turn fails
    with :data:`VAULT_MISS_MESSAGE` instead of running without the file.
    """
    import time

    key = payload.get(VAULT_FIELD)
    if key is None:
        return payload
    payload = {k: v for k, v in payload.items() if k != VAULT_FIELD}
    with _vault_lock:
        entry = _vault.get(key)
    if entry is None or time.monotonic() - entry[0] > VAULT_TTL_SECONDS:
        raise InlineAttachmentLost(VAULT_MISS_MESSAGE)
    messages = list(payload.get("messages") or [])
    original = entry[1]
    if messages and original:
        messages[-1] = {**messages[-1], "content": (original[-1] or {}).get("content")}
    return {**payload, "messages": messages}
