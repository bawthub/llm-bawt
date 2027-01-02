"""Whether bots may use the computer BawtHub runs on (TASK-4073).

One row in ``computer_access``. A new install starts with it off; an install
that was here before the table has no row, and nothing changes for it. The
state has its own table because every runtime setting can be written by a bot
over ``/v1/settings``; the only writer after setup is the signed-in route
(``service/routes/computer_access.py``).

What a locked turn can reach is decided in ``agent_bridge.computer_lock``.
"""
from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import text

from agent_bridge.bot_workspace.users import project_of, workspace_key
from agent_bridge.computer_lock import LOCKED, turn_place
from agent_bridge.user_scope import session_bot

logger = logging.getLogger(__name__)

NOTICE_KEY = "agents.computer_locked_notice"
UNLOCKED_NOTICE_KEY = "agents.computer_unlocked_notice"
#: ``changed_by`` of the row a new install starts with, before anyone has chosen.
SETUP = "setup"
#: The state couldn't be read: the turn is locked, but nothing is said about it.
UNKNOWN = "unknown"
#: Backends whose turns the lock covers. ``local`` runs a model with no tools.
LOCKABLE_BACKENDS = frozenset({"claude-code", "codex", "local"})


class BackendNotLockable(RuntimeError):
    """This agent backend can't be kept off the computer, so it may not run."""


def read(conn) -> dict[str, Any]:
    """``{allowed, changed_at, changed_by, decided}``; ``decided`` once a person has chosen."""
    return _state(conn.execute(text("SELECT allowed, changed_at, changed_by FROM computer_access")))


def hold(conn) -> dict[str, Any]:
    """:func:`read`, and nobody changes the switch until this transaction ends."""
    return _state(conn.execute(text("SELECT allowed, changed_at, changed_by FROM computer_access FOR UPDATE")))


def _state(result) -> dict[str, Any]:
    row = result.mappings().first()
    if row is None:
        return {"allowed": True, "changed_at": None, "changed_by": None, "decided": False}
    return {"allowed": bool(row["allowed"]), "changed_at": row["changed_at"].isoformat(),
            "changed_by": row["changed_by"], "decided": row["changed_by"] != SETUP}


def lock_new_install(conn) -> None:
    """Start a new install locked, in the transaction that creates its first bot."""
    conn.execute(text(
        "INSERT INTO computer_access (id, allowed, changed_by) VALUES (1, false, :setup)"
        " ON CONFLICT (id) DO NOTHING"), {"setup": SETUP})


def is_new_install(conn, besides: str = "") -> bool:
    """Whether this install has never had a bot, other than ``besides``."""
    return conn.execute(text(
        "SELECT NOT EXISTS (SELECT 1 FROM bot_profiles WHERE slug <> :slug)"
        " AND NOT EXISTS (SELECT 1 FROM messages)"), {"slug": besides}).scalar_one()


def lock_if_new(conn, slug: str) -> None:
    """Start locked when ``slug`` is the first bot this install has ever had."""
    if conn.dialect.name != "postgresql":
        return
    if is_new_install(conn, besides=slug):
        lock_new_install(conn)


def set_allowed(conn, allowed: bool, *, actor: str) -> dict[str, Any]:
    """Record a signed-in person's choice; turns already running keep theirs.

    Repeating a choice keeps who made it and when; the first one counts even if
    it changes nothing, so "keep it off" is an answer.
    """
    conn.execute(text(
        "INSERT INTO computer_access (id, allowed, changed_by) VALUES (1, :allowed, :actor)"
        " ON CONFLICT (id) DO UPDATE SET allowed = EXCLUDED.allowed,"
        " changed_by = EXCLUDED.changed_by, changed_at = now()"
        " WHERE computer_access.allowed <> EXCLUDED.allowed OR computer_access.changed_by = :setup"),
        {"allowed": allowed, "actor": actor, "setup": SETUP})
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


def next_place(engine) -> str | None:
    """Where an agent turn would run now (``computer_lock.turn_place``)."""
    return turn_place(lock_state(engine) is not None)


def turn_lock(engine, backend: str) -> str | None:
    """The lock state for one agent turn on ``backend``.

    Raises :class:`BackendNotLockable` for a backend that would ignore it.
    """
    state = lock_state(engine)
    if state is not None and backend not in LOCKABLE_BACKENDS:
        raise BackendNotLockable(
            f"Computer access is off, and the {backend} agent can't run without it.")
    return state


#: A turn from before access came on, and none since that ended normally. A
#: compaction doesn't count: its summary can carry the old notice on.
_JUST_UNLOCKED = text("""
    SELECT 1 FROM computer_access a WHERE a.allowed
      AND EXISTS (SELECT 1 FROM turn_logs t WHERE t.bot_id = :bot
                  AND t.agent_session_key = :session AND t.created_at < a.changed_at)
      AND NOT EXISTS (SELECT 1 FROM turn_logs t WHERE t.bot_id = :bot
                      AND t.agent_session_key = :session AND t.created_at >= a.changed_at
                      AND t.status = 'ok' AND COALESCE(t.user_prompt, '') NOT LIKE '/compact%')
""")


def _just_unlocked(engine, bot_id: str | None, session_key: str) -> bool:
    """Whether this chat may still believe access is off. A failed read says no."""
    if engine is None or not bot_id:
        return False
    try:
        with engine.connect() as conn:
            return conn.execute(_JUST_UNLOCKED, {"bot": bot_id, "session": session_key}).first() is not None
    except Exception as error:  # noqa: BLE001 - a missing notice never blocks a turn
        logger.warning("computer access change unreadable for %s: %s", session_key, type(error).__name__)
        return False


def with_access_notice(prompt: str, state: str | None, *, engine, backend: str, bot_id: str | None,
                       session_key: str, reset_action: str | None = None, private: bool = False,
                       local_answer_only: bool = False) -> str:
    """``prompt``, prefixed with where the bot works while locked, or that it is on the computer again.

    The locked notices stay in the chat's history, so without the second a bot
    keeps believing them after a person turns access on (TASK-4632).
    """
    from .agent_backends.workspace_files import name_for
    from .prompts.text import prompt_text
    from .turn_cutoff_notice import is_session_command

    if backend == "local" or is_session_command(prompt, reset_action):
        return prompt  # a local model has no tools either way
    if state == LOCKED and local_answer_only:
        return f"{prompt_text('agents.computer_locked_answer_notice', bot_id)}\n\n{prompt}"
    if state == LOCKED:
        key = NOTICE_KEY
    elif state is None and _just_unlocked(engine, bot_id, session_key):
        key = UNLOCKED_NOTICE_KEY
    else:
        return prompt
    if private:
        folder = "a temporary folder, deleted when this private session ends"
    else:
        folder = str(project_of(workspace_key(session_key, name_for(engine, session_bot(session_key)))))
    return f"{prompt_text(key, bot_id, {'folder': folder})}\n\n{prompt}"
