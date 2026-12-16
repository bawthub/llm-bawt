"""Attachments an agent turn gets as files on its own filesystem (TASK-3368).

Every attachment of an agent turn rides the bridge command's ``attachments``
list. Images shown inline stay as they are; ``save_only`` entries
``{"mimeType", "content", "filename", "save_only": True}`` are written to disk
by the bridge and listed by path, never put into context (see
:mod:`agent_bridge.turn_files`). An entry with ``unavailable`` instead of
``content`` is listed as a file the agent could not get, so nothing vanishes
silently.

Stored attachments come from the media store (originals, images included); a
private bot's come from the request only (held in memory by the vault), are
marked ``no_store`` so the command is sealed in transit, and are never stored.
"""

from __future__ import annotations

import base64
import binascii
from typing import Any

from .private_attachments import clean_mime, placeholder

#: Largest single file copied to an agent's filesystem: the upload limit.
MAX_FILE_BYTES = 100 * 1024 * 1024


def _file_entry(raw: bytes, mime: str, filename: str | None, *, no_store: bool = False) -> dict[str, Any]:
    entry: dict[str, Any] = {"mimeType": mime, "content": base64.b64encode(raw).decode("ascii"),
                             "save_only": True}
    if filename:
        entry["filename"] = filename
    if no_store:
        entry["no_store"] = True
    return entry


def _unavailable(mime: str, filename: str | None, reason: str, *, no_store: bool = False) -> dict[str, Any]:
    entry: dict[str, Any] = {"mimeType": mime, "save_only": True, "unavailable": reason}
    if filename:
        entry["filename"] = filename
    if no_store:
        entry["no_store"] = True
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
            log.warning("TASK-3368: private file attachment with invalid data")
            files.append(_unavailable(mime, filename, "its data was unreadable", no_store=True))
            held.append(placeholder("file", filename, mime, 0))
            continue
        if len(raw) > MAX_FILE_BYTES:
            files.append(_unavailable(mime, filename, "larger than 100 MB", no_store=True))
        else:
            files.append(_file_entry(raw, mime, filename, no_store=True))
        held.append(placeholder("file", filename, mime, len(raw)))
    message.content = kept
    return files, held


def stored_files(refs: list[dict] | None, media_store: Any, *, log: Any) -> list[dict]:
    """``save_only`` entries (originals) for the stored attachments of a turn."""
    out: list[dict] = []
    for ref in refs or []:
        if not isinstance(ref, dict) or not ref.get("asset_id"):
            continue
        asset_id = ref["asset_id"]
        meta = None
        try:
            if media_store is None:
                raise RuntimeError("media store unavailable")
            meta = media_store.stat(asset_id)
            name = getattr(meta, "filename", None)
            if meta is not None and (meta.size_bytes or 0) > MAX_FILE_BYTES:
                out.append(_unavailable(meta.mime_type or "application/octet-stream", name,
                                        "larger than 100 MB"))
                continue
            raw, mime = media_store.read_variant(asset_id, "original")
        except Exception as exc:
            log.warning("TASK-3368: attachment %s not readable: %s", asset_id, type(exc).__name__)
            out.append(_unavailable(getattr(meta, "mime_type", None) or "application/octet-stream",
                                    getattr(meta, "filename", None), "it could not be read from storage"))
            continue
        out.append(_file_entry(raw, clean_mime(mime), name))
    return out
