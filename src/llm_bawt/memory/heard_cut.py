"""TASK-2992: keep only the part of a spoken reply the user actually heard.

The client reports a character offset into the stored reply text (where
playback had reached when the user interrupted). The reply is cut there,
snapped back to the previous word boundary so no half word survives, and
marked "— (interrupted by user)" so the bot knows the user cut it off.
"""
from __future__ import annotations

import threading
import time
from typing import TypedDict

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


class HeardSegment(TypedDict):
    heard: bool
    text: str


def heard_segments(stored: str, full: str | None) -> list[HeardSegment] | None:
    """Split the full reply into what was heard and what the cut removed.

    ``stored`` is the cut row: heard pieces with a mark where text is missing.
    The texts join back into exactly ``full``. None when ``stored`` isn't a cut
    of ``full``, so a reply that merely quotes the mark is left alone.
    """
    if not full or stored == full or INTERRUPTION_MARK not in stored:
        return None
    pieces = [piece.strip() for piece in stored.split(INTERRUPTION_MARK)]
    out: list[HeardSegment] = []
    pos = 0
    for i, piece in enumerate(pieces):
        if not piece:
            continue
        if i == 0:
            at = len(full) - len(full.lstrip())
            at = at if full.startswith(piece, at) else -1
        elif i == len(pieces) - 1:
            at = len(full.rstrip()) - len(piece)
            at = at if at >= pos and full.startswith(piece, at) else -1
        else:
            at = full.find(piece, pos)
        if at < 0:
            return None
        if i > 0 and at > pos:
            out.append({"heard": False, "text": full[pos:at]})
            pos = at
        end = at + len(piece)
        out.append({"heard": True, "text": full[pos:end]})
        pos = end
    if pos < len(full):
        out.append({"heard": not full[pos:].strip(), "text": full[pos:]})
    return out if any(not s["heard"] for s in out) else None


class PendingCuts:
    """Cuts that arrive while their reply is still being generated.

    The turn's final write would otherwise store the full text over the cut,
    so the finalizer applies a pending cut before it writes. ``bound`` limits a
    cut to the text written before the user's next message joined the turn
    (UTF-16 units, like every stream offset).
    """

    TTL_S = 600.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cuts: dict[str, tuple[int, float, int | None]] = {}

    def put(self, message_id: str, char_offset: int) -> None:
        now = time.monotonic()
        with self._lock:
            self._cuts = {k: v for k, v in self._cuts.items() if now - v[1] < self.TTL_S}
            self._cuts[message_id] = (char_offset, now, None)

    def bound(self, message_id: str | None, end_units: int) -> None:
        with self._lock:
            hit = self._cuts.get(message_id) if message_id else None
            if message_id and hit and hit[2] is None:
                self._cuts[message_id] = (hit[0], hit[1], end_units)

    def take(self, message_id: str | None) -> tuple[int, int | None] | None:
        """``(char_offset, end_units)`` of the waiting cut, once."""
        if not message_id:
            return None
        with self._lock:
            hit = self._cuts.pop(message_id, None)
        return (hit[0], hit[2]) if hit else None


PENDING_CUTS = PendingCuts()


def apply_pending_cut(message_id: str | None, text: str) -> str:
    """The text to store for ``message_id``: cut if a heard offset is waiting."""
    hit = PENDING_CUTS.take(message_id)
    if hit is None:
        return text
    offset, end_units = hit
    if end_units is None:
        return heard_text(text, offset) or text
    raw = text.encode("utf-16-le", errors="surrogatepass")
    before, after = (part.decode("utf-16-le", errors="surrogatepass")
                     for part in (raw[: end_units * 2], raw[end_units * 2:]))
    if not before.strip():
        return text  # Nothing had been said yet, so nothing was cut.
    kept = heard_text(before, offset)
    return text if kept is None else f"{kept}\n\n{after.lstrip()}".rstrip()
