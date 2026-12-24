"""The kinds of evidence recorded about a delivery attempt (TASK-1306, C1 = TASK-2480).

Only positive evidence counts. Missing evidence is never proof that an
attempt did not run: a run end, a teardown or an empty retry list leaves an
attempt with no STARTED and no REJECTED UNCERTAIN, not NOT_RUN.
"""
from __future__ import annotations

from enum import Enum


class EventKind(str, Enum):
    CLAIMED = "CLAIMED"
    ACCEPTED = "ACCEPTED"
    STARTED = "STARTED"
    REJECTED = "REJECTED"
    INTERRUPTED = "INTERRUPTED"
    # Exactly one terminal per attempt.
    DONE = "DONE"
    NOT_RUN = "NOT_RUN"
    UNCERTAIN = "UNCERTAIN"


def unknown_error(reason: str) -> str:
    """The ``last_error`` of a delivery that may or may not have run."""
    return f"outcome_unknown: {reason}"


__all__ = ["EventKind", "unknown_error"]
