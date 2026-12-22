"""Blank model replies in the tool loops.

A model turn can come back with nothing the user would see: no content, or
text that is only ReAct scaffolding (a lone ``Thought:``, a malformed
``Action``) which sanitizing strips to nothing. Returned as-is, the user gets
silence. Both tool loops retry such a reply once with a short nudge, and
turn a second blank into a visible notice; the service records that turn as
failed instead (TASK-3763), so the notice is what the CLI shows.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models.message import Message

logger = logging.getLogger(__name__)

BLANK_REPLY_NUDGE = (
    "Your last reply had no visible answer and no valid tool call. "
    "Answer the user now, or call a tool in the required format."
)
BLANK_REPLY_NOTICE = "[No reply: the model returned an empty answer twice. Please ask again.]"


def is_blank(reply: str | None) -> bool:
    """True when a finished reply carries no answer (nothing, or the notice)."""
    return (reply or "").strip() in ("", BLANK_REPLY_NOTICE)


def retry_messages(messages: list["Message"], raw: str, *, iteration: int) -> list["Message"]:
    """Return ``messages`` extended for one retry after a blank reply."""
    from ..models.message import Message

    logger.warning(
        "Blank model reply on tool-loop iteration %d (%d raw chars: %r); retrying once",
        iteration, len(raw or ""), (raw or "")[:500],
    )
    retry = list(messages)
    if raw and raw.strip():
        retry.append(Message(role="assistant", content=raw))
    retry.append(Message(role="user", content=BLANK_REPLY_NUDGE))
    return retry


def give_up(raw: str, *, iteration: int) -> str:
    """Log the second blank reply and return the visible notice."""
    logger.warning(
        "Model reply blank again after retry on iteration %d (%d raw chars: %r)",
        iteration, len(raw or ""), (raw or "")[:500],
    )
    return BLANK_REPLY_NOTICE
