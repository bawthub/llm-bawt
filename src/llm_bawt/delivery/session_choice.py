"""Which session a send asked for: its ``session`` field, read one way everywhere."""
from __future__ import annotations

from typing import Any, Mapping

MODES = ("auto", "task", "current", "fresh")


def requested_mode(metadata: Mapping[str, Any] | None) -> str:
    value = str((metadata or {}).get("session") or "auto").strip().lower()
    return value if value in MODES else "auto"


def routes_to_card(task_ref: str | None, message_kind: str | None,
                   metadata: Mapping[str, Any] | None) -> bool:
    """Whether a delivery with these fields asks for a session of its own.

    Such a delivery never takes the main session's automatic health reset and
    never shares a batched turn: its session is chosen at claim. An ``auto``
    delivery batches and steers as an ordinary one; its warm resume applies
    only when it runs on its own.
    """
    if not (task_ref or "").strip():
        return False
    meta = metadata or {}
    if meta.get("ordinary_chat") is not None:
        return False
    return requested_mode(meta) in ("task", "fresh")
