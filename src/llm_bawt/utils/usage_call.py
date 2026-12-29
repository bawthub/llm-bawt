"""The open background model call: who it is for, and the usage reported while it runs.

Whoever starts a call opens it; the recorders in ``service.usage`` fill it in.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

CALL: ContextVar[dict | None] = ContextVar("utility_usage_call", default=None)
#: The rows of the calls made for one piece of work, for a caller that says what it cost.
ROWS: ContextVar[list[dict[str, Any]] | None] = ContextVar("utility_usage_rows", default=None)


@contextmanager
def collected() -> Iterator[list[dict[str, Any]]]:
    """The usage rows recorded in here, also by threads started with this context."""
    rows: list[dict[str, Any]] = []
    token = ROWS.set(rows)
    try:
        yield rows
    finally:
        ROWS.reset(token)


@contextmanager
def capture(bot_id: str | None = None, job: str | None = None) -> Iterator[dict]:
    """Collect provider usage reported during one utility call: ``job``'s, made for ``bot_id`` if any."""
    box: dict = {"bot_id": bot_id, "job": job}
    token = CALL.set(box)
    try:
        yield box
    finally:
        CALL.reset(token)
