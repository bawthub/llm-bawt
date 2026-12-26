"""Per-call usage reporting for app-owned clients (TASK-1733).

The background client factory sets ``client.usage_observer`` so every billed
maintenance call reaches the spend ledger; chat turns are ledgered from their
turn logs instead, so their clients carry no observer. A plain function, not a
base-class method: client modules load lazily into a running app, and a call
site must not depend on a base class imported before it changed (TASK-1281).
"""

from __future__ import annotations

import logging
from contextvars import ContextVar
from typing import Any

logger = logging.getLogger(__name__)

# Why the last reply in this context stopped, whichever client or backup served it.
last_finish_reason: ContextVar[str | None] = ContextVar("last_finish_reason", default=None)


def finish_reason(response: Any) -> str | None:
    """Why a reply stopped, in the provider's own word (chat completions, Messages or Responses)."""
    choices = getattr(response, "choices", None)
    reason = (getattr(choices[0], "finish_reason", None) if choices else None) \
        or getattr(response, "stop_reason", None) \
        or getattr(getattr(response, "incomplete_details", None), "reason", None) \
        or getattr(response, "status", None)
    return str(reason) if reason else None


#: Every provider's word for "stopped at the reply or context limit".
_LENGTH_STOPS = frozenset({
    "length", "max_tokens", "max_output_tokens", "model_context_window_exceeded",
})


def is_length_stop(reason: str | None) -> bool:
    """True when ``reason`` is a provider's word for a token limit."""
    return reason in _LENGTH_STOPS


def ran_out_of_room() -> bool:
    """True when the last reply in this context was cut off at a token limit."""
    return is_length_stop(last_finish_reason.get())


def report_usage(client: Any, response: Any, *, stopped: str | None = None) -> None:
    """Hand a completed non-streaming response to ``client.usage_observer``.

    ``stopped`` is why it ended, for a stream whose usage chunk doesn't say.
    Never raises: a spend-recording failure must not fail the call that paid.
    """
    if response is None:
        return
    try:
        last_finish_reason.set(stopped or finish_reason(response))
    except Exception:  # noqa: BLE001
        logger.warning("finish reason capture failed", exc_info=True)
    try:
        from .direct_usage import current_direct_turn_usage

        turn_usage = current_direct_turn_usage(client)
        if turn_usage is not None:
            turn_usage.record(response)
    except Exception:  # noqa: BLE001
        logger.warning("direct turn usage capture failed", exc_info=True)
    try:
        # TASK-1538: the open utility call (any path) counts this response too.
        from ..service.usage.utility_usage import note_response
        note_response(response)
    except Exception:  # noqa: BLE001
        logger.warning("utility usage capture failed", exc_info=True)
    observer = getattr(client, "usage_observer", None)
    if observer is None:
        return
    try:
        observer(response)
    except Exception:  # noqa: BLE001
        logger.warning("usage observer failed for %s", getattr(client, "model", "?"), exc_info=True)
