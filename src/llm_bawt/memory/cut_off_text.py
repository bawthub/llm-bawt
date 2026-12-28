"""The notes under a cut-off or failed reply, and the reply without them (TASK-4339, TASK-4347).

The person reads the note as part of the saved message. A model reading its own
past replies must not: it would take the note for its own words and copy it.
Nothing stores why a reply ended, and older rows only have the wording, so the
note is known by being the exact end of a bot's message.
"""
from __future__ import annotations

import re

from .heard_cut import INTERRUPTION_MARK

CUT_OFF_NOTE = (
    "_This reply was cut off because the model ran out of room. "
    'Say "continue" for the rest._'
)
#: Under a reply whose run ended partway while no app was following it (TASK-4646).
#: The chat's own words for that failure, ``failedTurnNote`` in BawtHub.
STOPPED_NOTE = (
    "⚠️ This reply was cut off before it finished. "
    'If the bot doesn\'t start again by itself, say "continue".'
)
DONE_STAYS_DONE = "_Anything already done stays done."
FAILED_TITLE = "Turn failed"
#: The model itself is the cause: its server is off, slow, its provider is down, or it can't read that much.
MODEL_FAILURE_TITLES = ("Model not answering", "Model too slow", "Model temporarily unavailable",
                        "Model out of room")


def failure_note(title: str, message: str) -> str:
    return f"⚠️ **{title}** — {message}"


FAILED_TAIL = f"{DONE_STAYS_DONE} It may still be working, so check before you try again._"
#: The same place when the reply limit ended the turn: nothing is still running.
OUT_OF_ROOM_TAIL = "_Lower its Effort under Settings in the chat menu, then try again._"
#: The same for a model with no lighter Effort to pick (TASK-4459).
OUT_OF_ROOM_NO_EFFORT_TAIL = "_Ask for less at once, or pick another model in the chat menu, then try again._"
#: How replies saved before TASK-4450 end.
OLD_OUT_OF_ROOM_TAIL = "_Lower its Effort in the chat menu, then try again._"
#: How a model failure's message ends: what the user can do.
PICK_ANOTHER_MODEL = "or pick another model"
RESEND = "then send your message again."
NEW_CHAT_MAY_HELP = "If this is a long chat, starting a new one may also help."


def _any(texts) -> str:
    return "|".join(map(re.escape, texts))


_MODEL_NOTE = rf"⚠️ \*\*(?:{_any(MODEL_FAILURE_TITLES)})\*\* — "
_MARK = re.escape(INTERRUPTION_MARK)
# The last failure note, up to the end of the message: whole, or spoken over and
# stopped at the interruption mark. A bot's own warning may open the same way, so
# a model failure must also read like one ("… 's model … isn't answering …"), and
# one stopped before it can be told apart stays: a scrap of a note does no harm,
# a lost reply does.
_FAILURE_NOTE = re.compile(
    rf"(?:\A|\n\n)(?:"
    rf"⚠️ \*\*{FAILED_TITLE}\*\*(?: —)?{_MARK}"
    rf"|⚠️ \*\*{FAILED_TITLE}\*\* — (?:(?!\n\n⚠️ \*\*).)*?(?:{_any((FAILED_TAIL, OUT_OF_ROOM_TAIL, OUT_OF_ROOM_NO_EFFORT_TAIL, OLD_OUT_OF_ROOM_TAIL))}|{_MARK})"
    rf"|{_MODEL_NOTE}[^\n]+'s model [^\n]*(?:didn't answer|isn't answering)[^\n]*"
    rf"(?:{re.escape(PICK_ANOTHER_MODEL)}\.|{re.escape(RESEND)}|{re.escape(NEW_CHAT_MAY_HELP)})(?:\n\n{re.escape(DONE_STAYS_DONE)}_)?"
    rf"|{_MODEL_NOTE}[^\n]+'s(?: model\b[^\n]*(?:\n\n_Anything[^\n]*)?)?{_MARK}"
    rf")\s*\Z", re.DOTALL)


def without_cut_off_note(role: str | None, content: str) -> str:
    """``content`` as the model should read it; only a bot's own message changes.

    A code block closed so the note could follow it stays closed. The note may
    itself be cut short, when the user spoke over it (``heard_cut``).
    """
    if role != "assistant":
        return content
    if content.strip() == STOPPED_NOTE:
        return ""  # cut off before it said anything
    # Any other note follows a reply, so without the gap there is no note.
    text, gap, note = content.rstrip().rpartition("\n\n")
    heard = note.removesuffix(INTERRUPTION_MARK)
    ours = (CUT_OFF_NOTE, STOPPED_NOTE)
    if gap and (note in ours or (heard and heard != note and any(own.startswith(heard) for own in ours))):
        return text.rstrip()
    return content


def as_model_reads(role: str | None, content: str) -> str:
    """A saved message without the note this app put under it, if it has one.

    Empty when a failed turn left nothing but the note: the bot said nothing.
    """
    if role != "assistant":
        return content
    shown = without_cut_off_note(role, content)
    return shown if shown != content else _FAILURE_NOTE.sub("", content)
