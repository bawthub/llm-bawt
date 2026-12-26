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

from ..sessions.private_attachments import clean_mime, placeholder

#: Largest single file copied to an agent's filesystem: the upload limit.
MAX_FILE_BYTES = 100 * 1024 * 1024
#: Most file bytes one turn carries through Redis; later files are listed as
#: unavailable rather than pushing the command stream toward Redis's memory cap.
MAX_TURN_BYTES = 150 * 1024 * 1024
#: Agent backends whose bridges save files (agent_bridge.turn_files).
FILE_BACKENDS = frozenset({"claude-code", "codex"})


def takes_files(client: Any) -> bool:
    """This turn's client runs on a bridge that saves attachments as files."""
    return getattr(client, "_backend_name", None) in FILE_BACKENDS


def bound_turn_bytes(entries: list[dict]) -> list[dict]:
    """Entries past :data:`MAX_TURN_BYTES` (base64 counted) become unavailable."""
    total = 0
    out: list[dict] = []
    for entry in entries:
        size = len(entry.get("content") or "")
        if entry.get("save_only") and entry.get("content") and total + size > MAX_TURN_BYTES:
            entry = {k: v for k, v in entry.items() if k != "content"}
            entry["unavailable"] = "this message's attachments are too large in total"
            size = 0
        total += size
        out.append(entry)
    return out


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


def missing_attachments(message: Any, refs: list[dict] | None) -> list[dict]:
    """``unavailable`` entries for requested media assets that resolved to no
    ref (the row is gone), so the agent hears of them; nothing is persisted."""
    resolved = {r.get("asset_id") for r in refs or [] if isinstance(r, dict)}
    out: list[dict] = []
    for asset_id in getattr(message, "attachment_ids", None) or []:
        if isinstance(asset_id, str) and asset_id.strip() and asset_id.strip() not in resolved:
            out.append(_unavailable("application/octet-stream", None, "it no longer exists in storage"))
    return out


def take_private_files(message: Any, *, log: Any, images: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    """Read a private agent turn's ``file`` parts.

    The message is left as it is: durable admission vaults and restores the
    whole request, so a later execution pass reads the same parts again (and
    only text parts ever become prompt text). Returns ``(files, placeholders)``: ``save_only`` entries for the bridge and
    the history placeholders (name, type, size). The bytes reach no store and
    no prompt text. The turn's inline ``images`` are marked ``no_store`` too,
    so the command carrying them is sealed and forgotten once read.
    """
    for image in images or []:
        if isinstance(image, dict):
            image["no_store"] = True
    content = getattr(message, "content", None)
    if not isinstance(content, list):
        return [], []
    files: list[dict] = []
    held: list[dict] = []
    for part in content:
        if not (isinstance(part, dict) and part.get("type") == "file"):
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
        out.append({**_file_entry(raw, clean_mime(mime), name), "asset_id": asset_id})
    return out
