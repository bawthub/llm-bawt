"""Time-gap helpers for the companion fresh-conversation note (TASK-2722)."""

from __future__ import annotations

import time
from typing import Iterable

_CONVERSATION_ROLES = ("user", "assistant")


def previous_message_gap(messages: Iterable, now: float | None = None) -> float | None:
    """Seconds since the last user/assistant message before the current turn.

    The current user message is already stored when context is built, so a
    trailing user message is the turn itself and is skipped. Returns None when
    there is no earlier conversation.
    """
    convo = [m for m in messages if getattr(m, "role", None) in _CONVERSATION_ROLES]
    if convo and convo[-1].role == "user":
        convo = convo[:-1]
    if not convo:
        return None
    timestamp = getattr(convo[-1], "timestamp", None)
    if not timestamp:
        return None
    return max(0.0, (time.time() if now is None else now) - float(timestamp))


def humanize_gap(seconds: float) -> str:
    """Plain duration such as '45 minutes', '7 hours', '6 days', '3 weeks' or '2 months'."""
    hours = seconds / 3600
    if seconds < 3570:  # under an hour once rounded (TASK-2987: 30-minute gap)
        value, unit = max(1, round(seconds / 60)), "minute"
    elif hours < 48:
        value, unit = max(1, round(hours)), "hour"
    elif hours < 24 * 14:
        value, unit = round(hours / 24), "day"
    elif hours < 24 * 60:
        value, unit = round(hours / (24 * 7)), "week"
    else:
        value, unit = round(hours / (24 * 30)), "month"
    return f"{value} {unit}{'' if value == 1 else 's'}"
