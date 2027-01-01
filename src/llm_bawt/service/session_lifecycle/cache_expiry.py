"""TASK-3918: has the session's prompt cache expired since it was last used?

The expiry is what the session itself recorded: the TTL its last turn ran with
(or the provider reported writing), counted from that turn's last request. A
one-hour prefix from an earlier turn counts for as long as it can still be alive.
A session that recorded no lifetime (Codex, a proxied model) is taken as expired
``UNRECORDED_SECONDS`` after its last use (TASK-5143). ``None`` means it has no
finished turn yet.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import text

from agent_bridge.prompt_cache import normalize_prompt_cache_ttl

TTL_SECONDS = {"5m": 300, "1h": 3600}
UNRECORDED_SECONDS = 300

# The thread's newest finished turns. A failed turn can end without a usage
# record, and an earlier turn can have written a longer-lived prefix.
_RECENT_TURNS = text("""
    SELECT t.id, t.ended_at, t.token_usage_json
    FROM turn_logs t
    JOIN messages m ON m.bot_id=:storage_bot AND m.id=t.trigger_message_id
    WHERE t.bot_id=:bot AND t.user_id=:user AND m.session_id=:session
      AND t.ended_at IS NOT NULL
    ORDER BY t.created_at DESC, t.id DESC LIMIT 100
""")


@dataclass(frozen=True)
class CacheExpiry:
    last_used_at: float
    #: When the newest turn ended; it can work on for minutes after its last request.
    finished_at: float
    ttl_seconds: int
    turn_id: str
    #: False when the lifetime is assumed, not recorded by the session.
    recorded: bool = True

    @property
    def expires_at(self) -> float:
        return self.last_used_at + self.ttl_seconds


def _record(turn: Mapping[str, Any]) -> dict | None:
    try:
        usage = json.loads(turn.get("token_usage_json") or "null")
    except (TypeError, ValueError):
        return None
    record = usage.get("prompt_cache") if isinstance(usage, dict) else None
    return record if isinstance(record, dict) else None


def cache_expiry(
    turns: Sequence[Mapping[str, Any]], *, configured_ttl: Any, native_model: bool,
) -> CacheExpiry | None:
    """The expiry shown by a thread's finished turns, newest first.

    ``configured_ttl`` is only for a thread with no cache record at all. A
    record that says its TTL was unset or not applicable is an answer: assumed.
    """
    if not turns:
        return None
    newest = turns[0]
    record = next((r for r in map(_record, turns) if r is not None), None)
    if record is None:
        ttl = normalize_prompt_cache_ttl(configured_ttl) if native_model else None
    elif record.get("route") == "proxy":
        ttl = None
    else:
        ttl = _record_ttl(record)
    last_used = _last_used(newest, _record(newest))
    seconds = TTL_SECONDS[ttl] if ttl else UNRECORDED_SECONDS
    if _hour_prefix_until(turns) > last_used:
        seconds = TTL_SECONDS["1h"]
    return CacheExpiry(last_used, newest["ended_at"].timestamp(), seconds, str(newest["id"]),
                       recorded=ttl is not None)


def _record_ttl(record: Mapping[str, Any]) -> str | None:
    return (normalize_prompt_cache_ttl(record.get("written_ttl"))
            or normalize_prompt_cache_ttl(record.get("sdk_ttl")))


def _seconds(record: Mapping[str, Any] | None, key: str) -> float | None:
    value = (record or {}).get(key)
    return value / 1000 if type(value) in (int, float) and value > 0 else None


def _last_used(turn: Mapping[str, Any], record: Mapping[str, Any] | None) -> float:
    # A turn that didn't record its last request can't have made it after its end.
    return _seconds(record, "observed_at_ms") or turn["ended_at"].timestamp()


def _hour_prefix_until(turns: Sequence[Mapping[str, Any]]) -> float:
    """How long a one-hour prefix written by any of these turns can stay cached.

    A 5m turn that starts while that prefix is alive can read it, and a read
    renews it for its own hour. A native turn of unknown TTL may have written one.
    """
    until = 0.0
    for turn in reversed(turns):
        record = _record(turn)
        if record is not None and record.get("route") == "proxy":
            continue
        used = _last_used(turn, record)
        if record is None:
            alive = until > 0  # its start is unknown, so assume it was in time
        else:
            alive = (_record_ttl(record) != "5m"
                     or (_seconds(record, "started_at_ms") or used) < until)
        if alive:
            until = used + TTL_SECONDS["1h"]
    return until


def session_cache_expiry(
    config: Any, *, bot_id: str, user_id: str, session_id: str, native_model: bool,
) -> CacheExpiry | None:
    from ...memory.postgresql import _sanitize_table_name
    from ...runtime_setting_resolution import resolve_bot_runtime_setting
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(config)
    if engine is None:
        return None
    with engine.connect() as conn:
        turns = conn.execute(_RECENT_TURNS, {
            "bot": bot_id, "storage_bot": _sanitize_table_name(bot_id),
            "user": user_id, "session": session_id,
        }).mappings().all()
    return cache_expiry(
        turns, native_model=native_model,
        configured_ttl=resolve_bot_runtime_setting(config, bot_id, "prompt_cache_ttl"),
    )
