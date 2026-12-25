"""What a bot last ran with on each runtime it has been on (TASK-4152).

A runtime switch replaces the model, so switching back needs the choice the
bot had there before. ``bot_profile_changes`` already holds every change with
its previous value, so this walks it backwards from the current row instead of
storing the same fact twice.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sqlalchemy import text

from .bot_types import SECONDARY_PRIMARY_HARNESSES, durable_agent_backend

CHAT = "chat"
_FIELDS = ("agent_backend", "endpoint_id", "secondary_endpoint_id", "uses_tools", "agent_backend_config")
#: Bridge-owned conversation state: a switch starts a new thread, so it never comes back.
_SESSION_PREFIX = "session_"

_CHANGES_SQL = text("""
    SELECT changes FROM bot_profile_changes
    WHERE bot_slug = :bot AND created_at >= :since AND changes ?| CAST(:fields AS text[])
    ORDER BY id DESC LIMIT 500
""")


def _choice(state: Mapping[str, Any]) -> dict[str, Any]:
    config = state.get("agent_backend_config") or {}
    # Old rows can hold a secondary the profile API now refuses, and switching
    # back sends this choice through it.
    secondary = state.get("secondary_endpoint_id")
    if state["agent_backend"] not in SECONDARY_PRIMARY_HARNESSES or secondary == state["endpoint_id"]:
        secondary = None
    return {
        "endpoint_id": state["endpoint_id"],
        "secondary_endpoint_id": secondary,
        "uses_tools": bool(state.get("uses_tools")),
        "agent_backend_config": {k: v for k, v in config.items() if not k.startswith(_SESSION_PREFIX)},
    }


def last_choice_by_runtime(engine, profile) -> dict[str, dict[str, Any]]:
    """The newest model choice per runtime ("chat" or an agent backend), the current one included.

    Bounded by the profile's own creation, so a reused slug never inherits a
    deleted bot's choices.
    """
    state = {field: getattr(profile, field, None) for field in _FIELDS}
    state["agent_backend"] = durable_agent_backend(profile)
    found: dict[str, dict[str, Any]] = {}

    def note() -> None:
        runtime = state["agent_backend"] or CHAT
        if runtime not in found and state["endpoint_id"] is not None:
            found[runtime] = _choice(state)

    note()
    with engine.connect() as conn:
        rows = conn.execute(_CHANGES_SQL, {
            "bot": profile.slug, "since": profile.created_at, "fields": list(_FIELDS)}).scalars().all()
    for changes in rows:
        state.update({field: changes[field].get("before") for field in _FIELDS if field in changes})
        note()
    return found


def runtime_snapshot(engine, profile) -> dict[str, Any]:
    """How the bot runs now, in the profile API's field names, plus its last choices."""
    return {
        **{field: getattr(profile, field, None) for field in (*_FIELDS, "harness", "default_model")},
        "last_choice_by_runtime": last_choice_by_runtime(engine, profile),
    }
