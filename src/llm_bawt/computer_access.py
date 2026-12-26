"""Whether bots may use the computer BawtHub runs on (TASK-4073).

One row in ``computer_access``. A new install starts with it off; an install
that was here before the table has no row, and nothing changes for it. The
state has its own table because every runtime setting can be written by a bot
over ``/v1/settings``; the only writer after setup is the signed-in route
(``service/routes/computer_access.py``).

What a locked turn loses is decided in ``agent_bridge.computer_lock``.
"""
from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import text

from agent_bridge.computer_lock import LOCKED

logger = logging.getLogger(__name__)

NOTICE_KEY = "agents.computer_locked_notice"
#: The state couldn't be read: the turn is locked, but nothing is said about it.
UNKNOWN = "unknown"
#: Backends whose turns the lock covers. ``local`` runs a model with no tools.
LOCKABLE_BACKENDS = frozenset({"claude-code", "codex", "local"})


class BackendNotLockable(RuntimeError):
    """This agent backend can't be kept off the computer, so it may not run."""


def read(conn) -> dict[str, Any]:
    """``{allowed, changed_at, changed_by}``."""
    return _state(conn.execute(text("SELECT allowed, changed_at, changed_by FROM computer_access")))


def hold(conn) -> dict[str, Any]:
    """:func:`read`, and nobody changes the switch until this transaction ends."""
    return _state(conn.execute(text("SELECT allowed, changed_at, changed_by FROM computer_access FOR UPDATE")))


def _state(result) -> dict[str, Any]:
    row = result.mappings().first()
    if row is None:
        return {"allowed": True, "changed_at": None, "changed_by": None}
    return {"allowed": bool(row["allowed"]), "changed_at": row["changed_at"].isoformat(),
            "changed_by": row["changed_by"]}


def lock_new_install(conn) -> None:
    """Start a new install locked, in the transaction that creates its first bot."""
    conn.execute(text(
        "INSERT INTO computer_access (id, allowed, changed_by) VALUES (1, false, 'setup')"
        " ON CONFLICT (id) DO NOTHING"))


def lock_if_new(conn, slug: str) -> None:
    """Start locked when ``slug`` is the first bot this install has ever had."""
    if conn.dialect.name != "postgresql":
        return
    first = conn.execute(text(
        "SELECT NOT EXISTS (SELECT 1 FROM bot_profiles WHERE slug <> :slug)"
        " AND NOT EXISTS (SELECT 1 FROM messages)"), {"slug": slug}).scalar_one()
    if first:
        lock_new_install(conn)


def set_allowed(conn, allowed: bool, *, actor: str) -> dict[str, Any]:
    """Record a signed-in person's choice; turns already running keep theirs."""
    conn.execute(text(
        "INSERT INTO computer_access (id, allowed, changed_by) VALUES (1, :allowed, :actor)"
        " ON CONFLICT (id) DO UPDATE SET allowed = EXCLUDED.allowed,"
        " changed_by = EXCLUDED.changed_by, changed_at = now()"
        " WHERE computer_access.allowed <> EXCLUDED.allowed"), {"allowed": allowed, "actor": actor})
    return read(conn)


def lock_state(engine) -> str | None:
    """None when bots may use the computer, else :data:`LOCKED` or :data:`UNKNOWN`."""
    try:
        with engine.connect() as conn:
            return None if read(conn)["allowed"] else LOCKED
    except Exception as error:  # noqa: BLE001 - any failure to read keeps the computer closed
        logger.warning("computer access unreadable, locking: %s", type(error).__name__)
        return UNKNOWN


def tools_held() -> bool:
    """Whether BawtHub's own computer tools are refused right now."""
    from .utils.config import Config
    from .utils.db import get_shared_engine

    return lock_state(get_shared_engine(Config())) is not None


def turn_lock(engine, backend: str) -> str | None:
    """The lock state for one agent turn on ``backend``.

    Raises :class:`BackendNotLockable` for a backend that would ignore it.
    """
    state = lock_state(engine)
    if state is not None and backend not in LOCKABLE_BACKENDS:
        raise BackendNotLockable(
            f"Computer access is off, and the {backend} agent can't run without it.")
    return state


def with_locked_notice(prompt: str, state: str | None, *, bot_id: str | None,
                       reset_action: str | None = None) -> str:
    """``prompt``, prefixed with what the bot can't do while locked."""
    from .prompts.text import prompt_text
    from .turn_cutoff_notice import is_session_command

    if state != LOCKED or is_session_command(prompt, reset_action):
        return prompt
    return f"{prompt_text(NOTICE_KEY, bot_id, {})}\n\n{prompt}"
