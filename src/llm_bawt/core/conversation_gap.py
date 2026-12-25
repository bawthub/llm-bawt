"""Time-gap helpers for the companion fresh-conversation note (TASK-2722)."""

from __future__ import annotations

import time
from typing import Iterable
from ..prompts.text import prompt_text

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


def history_gaps(messages: list, threshold_seconds: float) -> list[tuple[int, float]]:
    """``(index, seconds)`` for each earlier conversation message that follows
    a quiet stretch of at least ``threshold_seconds`` (TASK-3609).

    ``index`` is the message the gap ends at. Only user/assistant messages
    with timestamps count; anything else between them is skipped over, and so
    is a dream (TASK-4061): it happens inside the quiet stretch.
    """
    if threshold_seconds <= 0:
        return []
    gaps: list[tuple[int, float]] = []
    previous: float | None = None
    for i, message in enumerate(messages):
        if getattr(message, "role", None) not in _CONVERSATION_ROLES or getattr(message, "dream", False):
            continue
        stamp = getattr(message, "timestamp", None)
        if not stamp:
            continue
        if previous is not None and float(stamp) - previous >= threshold_seconds:
            gaps.append((i, float(stamp) - previous))
        previous = float(stamp)
    return gaps


def gap_marker(seconds: float) -> str:
    """The note placed where an earlier quiet stretch sits in the history."""
    return prompt_text("chat.conversation_gap_marker", variables={"gap": humanize_gap(seconds)})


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
