"""The note under a cut-off reply, and the reply without it (TASK-4339).

The person reads the note as part of the saved message. A model reading its own
past replies must not: it would take the note for its own words and copy it.
Nothing stores why a reply ended, and older rows only have the wording, so the
note is known by being the exact end of a bot's message.
"""
from __future__ import annotations

from .heard_cut import INTERRUPTION_MARK

CUT_OFF_NOTE = (
    "_This reply was cut off because the model ran out of room. "
    'Say "continue" for the rest._'
)
_START = "\n\n_This reply was cut off"


def without_cut_off_note(role: str | None, content: str) -> str:
    """``content`` as the model should read it; only a bot's own message changes.

    A code block closed so the note could follow it stays closed. The note may
    itself be cut short, when the user spoke over it (``heard_cut``).
    """
    if role != "assistant" or _START not in content:
        return content
    text, _, _ = content.rpartition(_START)
    note = content[len(text):].strip()
    heard = note.removesuffix(INTERRUPTION_MARK).rstrip()
    if note == CUT_OFF_NOTE or (heard != note and CUT_OFF_NOTE.startswith(heard)):
        return text.rstrip()
    return content
