"""TASK-2992: keep only the part of a spoken reply the user actually heard.

The client reports a character offset into the stored reply text (where
playback had reached when the user interrupted). The reply is cut there,
snapped back to the previous word boundary so no half word survives, and
marked "— (interrupted by user)" so the bot knows the user cut it off.
"""
from __future__ import annotations

import threading
import time

INTERRUPTION_MARK = "— (interrupted by user)"


def heard_text(text: str, char_offset: int) -> str | None:
    """The reply cut at ``char_offset``, or None when nothing would change.

    The offset counts characters from the start of the stored reply. A cut
    inside a word backs up to that word's start; trailing whitespace goes.
    A reply already cut keeps one mark: a later cut inside or past the mark
    changes nothing, and an earlier one replaces it.
    """
    text = text.rstrip()
    if text.endswith(INTERRUPTION_MARK):
        text = text[: -len(INTERRUPTION_MARK)]
    if char_offset < 0 or char_offset >= len(text.rstrip()):
        return None
    cut = char_offset
    if cut > 0 and not text[cut - 1].isspace() and not text[cut].isspace():
        while cut > 0 and not text[cut - 1].isspace():
            cut -= 1
    kept = text[:cut].rstrip()
    return f"{kept}{INTERRUPTION_MARK}" if kept else INTERRUPTION_MARK


class PendingCuts:
    """Cuts that arrive while their reply is still being generated.

    The turn's final write would otherwise store the full text over the cut,
    so the finalizer applies a pending cut before it writes.
    """

    TTL_S = 600.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cuts: dict[str, tuple[int, float]] = {}

    def put(self, message_id: str, char_offset: int) -> None:
        now = time.monotonic()
        with self._lock:
            self._cuts = {k: v for k, v in self._cuts.items() if now - v[1] < self.TTL_S}
            self._cuts[message_id] = (char_offset, now)

    def take(self, message_id: str | None) -> int | None:
        if not message_id:
            return None
        with self._lock:
            hit = self._cuts.pop(message_id, None)
        return hit[0] if hit else None


PENDING_CUTS = PendingCuts()


def apply_pending_cut(message_id: str | None, text: str) -> str:
    """The text to store for ``message_id``: cut if a heard offset is waiting."""
    offset = PENDING_CUTS.take(message_id)
    if offset is None:
        return text
    return heard_text(text, offset) or text
