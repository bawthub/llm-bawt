"""Attachments an agent turn gets as files on its own filesystem (TASK-3368).

Every attachment of an agent turn rides the bridge command's ``attachments``
list. Images stay as they are (shown to the model and saved); other files are
``save_only`` entries ``{"mimeType", "content", "filename", "save_only": True}``
that the bridge writes to disk and lists by path, never into context (see
:mod:`agent_bridge.turn_files`).

Stored attachments come from the media store; a private bot's come from the
request only (held in memory by the vault) and are never stored.
"""

from __future__ import annotations

import base64
import binascii
from typing import Any

from .private_attachments import clean_mime, placeholder

#: Largest single file copied to an agent's filesystem.
MAX_FILE_BYTES = 50 * 1024 * 1024


def _file_entry(raw: bytes, mime: str, filename: str | None) -> dict[str, Any]:
    entry: dict[str, Any] = {"mimeType": mime, "content": base64.b64encode(raw).decode("ascii"),
                             "save_only": True}
    if filename:
        entry["filename"] = filename
    return entry


def take_private_files(message: Any, *, log: Any) -> tuple[list[dict], list[dict]]:
    """Move a private agent turn's ``file`` parts out of the message.

    Returns ``(files, placeholders)``: ``save_only`` entries for the bridge and
    the history placeholders (name, type, size). The bytes reach no store and
    no prompt text.
    """
    content = getattr(message, "content", None)
    if not isinstance(content, list):
        return [], []
    files: list[dict] = []
    held: list[dict] = []
    kept: list = []
    for part in content:
        if not (isinstance(part, dict) and part.get("type") == "file"):
            kept.append(part)
            continue
        info = part.get("file") or {}
        data = str(info.get("data") or "")
        mime = clean_mime(info.get("mime_type") or info.get("mimeType"))
        if data.startswith("data:") and "," in data:
            header, data = data.split(",", 1)
            mime = clean_mime(info.get("mime_type") or header[5:].split(";")[0])
        filename = info.get("filename") or None
        try:
            raw = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError):
            log.warning("TASK-3368: private file attachment with invalid data dropped")
            continue
        if len(raw) > MAX_FILE_BYTES:
            log.warning("TASK-3368: private file attachment over %d bytes dropped", MAX_FILE_BYTES)
            continue
        files.append(_file_entry(raw, mime, filename))
        held.append(placeholder("file", filename, mime, len(raw)))
    message.content = kept
    return files, held


def stored_files(refs: list[dict] | None, media_store: Any, *, log: Any) -> list[dict]:
    """``save_only`` entries for the stored non-image attachments of a turn."""
    out: list[dict] = []
    if media_store is None:
        return out
    for ref in refs or []:
        if not isinstance(ref, dict) or not ref.get("asset_id") or ref.get("kind") == "image":
            continue
        asset_id = ref["asset_id"]
        try:
            meta = media_store.stat(asset_id)
            if meta is not None and (meta.size_bytes or 0) > MAX_FILE_BYTES:
                log.warning("TASK-3368: attachment %s over %d bytes not copied", asset_id, MAX_FILE_BYTES)
                continue
            raw, mime = media_store.read_variant(asset_id, "original")
        except Exception as exc:
            log.warning("TASK-3368: attachment %s not readable: %s", asset_id, type(exc).__name__)
            continue
        out.append(_file_entry(raw, clean_mime(mime), getattr(meta, "filename", None)))
    return out
