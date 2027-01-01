"""A turn's attachments saved as files on the agent's own filesystem.

TASK-3368. The app sends every attachment of an agent turn on the command's
``attachments`` list as ``{"mimeType", "content" (base64), "filename"}``.
Images (no ``save_only``) are also shown to the model directly; ``save_only``
entries (PDF, text, anything else) are never put into context. The bridge
writes all of them under ``ROOT/<turn>/`` before the turn starts and tells the
agent each file's local path, type and size, so it reads what it chooses with
its own file reader.

Cleanup: a turn directory is removed once it is a day old, longer than any turn reads it, by the bridge's own
sweep or the next turn to start (every save sweeps the root). A private turn's files are saved
in its private home instead (``private_home.files_root``) and go with it.
"""

from __future__ import annotations

import base64
import binascii
import logging
import os
import re
import secrets
import shutil
import time
from pathlib import Path

from .bridge_prompts import bridge_prompt
from .private_home import SENT, sent_root

logger = logging.getLogger(__name__)

ROOT = Path(os.environ.get("BAWTHUB_ATTACHMENTS_DIR", "/tmp/bawthub-attachments"))
MAX_AGE_SECONDS = 24 * 3600

_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp",
        "application/pdf": ".pdf", "text/plain": ".txt"}


def _safe_name(name: str | None, mime: str, index: int, taken: set[str]) -> str:
    base = os.path.basename(str(name or "").replace("\\", "/")).strip()
    base = re.sub(r"[^\w.\- ()+]", "_", base).strip(". ")[:120]
    if not base:
        base = f"attachment-{index + 1}{_EXT.get(mime, '')}"
    stem, ext = os.path.splitext(base)
    candidate, n = base, 2
    while candidate.lower() in taken:
        candidate, n = f"{stem}-{n}{ext}", n + 1
    taken.add(candidate.lower())
    return candidate


def _size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.1f} MB"


def sweep(root: Path = ROOT, *, now: float | None = None) -> None:
    """Remove turn directories older than :data:`MAX_AGE_SECONDS`."""
    now = time.time() if now is None else now
    try:
        entries = list(root.iterdir())
    except FileNotFoundError:
        return
    for entry in entries:
        try:
            if entry.is_dir() and now - entry.stat().st_mtime > MAX_AGE_SECONDS:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            continue


def sweep_all() -> None:
    """The same wherever turns' files are saved."""
    sweep(ROOT)
    sweep(SENT)


def turn_dir(turn: str, root: Path | None = None) -> Path:
    """Where one turn's files go, under ``root`` or the shared one."""
    return (root or ROOT) / (re.sub(r"[^\w.-]", "_", str(turn or "turn"))[:80] or "turn")


def save_turn_files(attachments: list[dict] | None, turn: str, root: Path = ROOT) -> tuple[list[dict], str]:
    """Write a turn's attachments to disk.

    Returns ``(images, note)``: the ``{mimeType, content}`` entries to show
    the model inline (those without ``save_only``; ``skip_save`` ones are
    shown but not written, their original arrives as a ``save_only`` entry) and the text that tells the agent where the files
    are ("" when nothing was attached). A file that can't be written is named
    in the note as unavailable rather than silently dropped.
    """
    sweep(root)  # every turn start, so old files go even when nothing new arrives
    attachments = [a for a in attachments or [] if isinstance(a, dict)]
    images = [{k: v for k, v in a.items() if k in ("mimeType", "content")}
              for a in attachments if not a.get("save_only") and a.get("content")]
    attachments = [a for a in attachments if not a.get("skip_save")]
    if not attachments:
        return images, ""
    directory = turn_dir(turn, root)
    lines: list[str] = []
    taken: set[str] = set()
    for index, att in enumerate(attachments):
        mime = str(att.get("mimeType") or "application/octet-stream")
        name = _safe_name(att.get("filename"), mime, index, taken)
        if att.get("unavailable"):
            lines.append(f"- {name} ({mime}): not available, {str(att['unavailable'])[:80]}")
            continue
        try:
            raw = base64.b64decode(att.get("content") or "", validate=True)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / name
            path.write_bytes(raw)
        except (binascii.Error, ValueError, OSError) as exc:
            logger.warning("TASK-3368: attachment %d not saved: %s", index + 1, type(exc).__name__)
            lines.append(f"- {name} ({mime}): could not be saved")
            continue
        shown = "" if att.get("save_only") else ", also shown to you inline"
        # TASK-5113: without this a bot goes looking for an upload page that doesn't exist.
        avatar = ("; an avatar: if the user wants it as yours, use avatar_preset with vrm_file set to this file "
                  "name and keep=true") if name.lower().endswith(".vrm") and not att.get("no_store") else ""
        lines.append(f"- {path} ({mime}, {_size(len(raw))}{shown}{avatar})")
    note = bridge_prompt("bridge.attached_files", files="\n".join(lines))
    return images, note


async def prepare_turn_files(attachments: list[dict] | None, turn: str,
                             root: Path | None = None) -> tuple[list[dict], str]:
    """:func:`save_turn_files` for a bridge turn: writes go to a worker thread;
    a turn without attachments only sweeps, inline (no thread for a
    virtual-clock test loop to wait on)."""
    if not attachments:
        return save_turn_files(attachments, turn, root or ROOT)
    import asyncio

    return await asyncio.to_thread(save_turn_files, attachments, turn, root or ROOT)


def workspace_turn_files(kind: str, bot: str, private_session: str | None) -> tuple[str, Path]:
    """``turn`` and ``root`` for a turn in the bots' workspace, which can't read this
    container's own files. The name keeps other bots there from finding the folder."""
    return secrets.token_hex(16), sent_root(kind, bot, private_session)


def with_note(message: str, note: str) -> str:
    return f"{message}\n\n{note}" if note else message
