"""A bot's queue waits while its user is in the middle of a live call (TASK-4807).

The voice backend holds the bot from the first word the caller says until the
call has gone quiet, renewing the hold as they talk. Meanwhile only the user's
own chat and an ops resume run; everything else keeps its place and goes once
the call is quiet, unless the user presses Send now on it (TASK-4824). The
holds live in the app process, the only one that claims deliveries. A lost
voice backend or an app restart just lets the hold lapse.
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from threading import Lock
from typing import Any

from .steer_only import is_interrupt, is_steer_only

#: Metadata of a message the user sent on with Send now while a call held it.
PASSES_CALL_KEY = "passes_call"
WAITING_FOR_CALL = "Waiting for the live call to go quiet"
#: The longest one request can hold for; the voice backend renews sooner.
MAX_SECONDS = 120.0

_until: dict[tuple[str, str], float] = {}
_lock = Lock()


def hold(bot_id: str, call_id: str, seconds: float) -> bool:
    """Hold ``bot_id`` for this call, or let go with 0; True if nothing holds it now."""
    now = time.monotonic()
    with _lock:
        for key in [key for key, until in _until.items() if until <= now]:
            del _until[key]
        if seconds > 0:
            _until[bot_id, call_id] = now + min(seconds, MAX_SECONDS)
        else:
            _until.pop((bot_id, call_id), None)
        return not any(bot == bot_id for bot, _ in _until)


def held(bot_id: str) -> bool:
    now = time.monotonic()
    with _lock:
        return any(bot == bot_id and until > now for (bot, _), until in _until.items())


def waits_for_call(row: Mapping[str, Any]) -> bool:
    """Whether a live call holds this queued row: new work that isn't the user's own chat or choice."""
    if not held(row["target_bot_id"]):
        return False
    metadata, payload = row.get("metadata_json") or {}, row.get("payload_json") or {}
    if metadata.get(PASSES_CALL_KEY):
        return False
    if row.get("author_entity_type") == "user" and not metadata.get("prompt_schedule") and (
            metadata.get("ordinary_chat") or metadata.get("maintenance_user_queue")):
        return False
    # A row already sent to a turn keeps its claim on that turn.
    sent = row.get("target_turn_id") and row.get("delivery_mode") != "steer_rejected"
    return not (sent or row.get("message_kind") == "OPS_RESUME" or is_steer_only(payload)
                or is_interrupt(payload))
