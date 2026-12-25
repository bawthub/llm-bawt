"""The turn-end staging hook of the chain check (TASK-2700).

``task_chain_checks`` is the durable queue: one row per ended turn, written in
the turn's own terminal transaction, so a check can never be lost between a
turn ending and the app noticing. The app loop drains it.

``task_chain_breaks`` is one row per broken chain on a card: open while the
card lacks a next event, ``notified`` once its owner was woken, ``escalated``
once a coordinator was told, ``resolved`` when the card has a next event again
or closed. At most one open row per card.

``task_chain_events`` records each release or restart event once, so its
WAITING cards are woken once.
"""
from __future__ import annotations

import logging

from sqlalchemy import text

logger = logging.getLogger(__name__)

#: The ``task_chain_events`` row whose time marks the first run: ops jobs that
#: finished before it are never treated as events, so deploying resends nothing.
EPOCH_EVENT = "*epoch*"

_STAGE = text("""
    INSERT INTO task_chain_checks (turn_id, bot_id, task_ref)
    VALUES (:turn_id, :bot_id, :task_ref)
    ON CONFLICT (turn_id) DO NOTHING
""")


def stage_turn_end(session, row) -> None:
    """Queue a chain check for ``row``'s ended turn, in its terminal transaction.

    Called from :func:`..service.turn_terminal_effects.record_terminal_effects`
    on every update of an ended turn, so it is idempotent (one row per turn).
    It runs in a savepoint and never raises: a chain check must never stop a
    turn from ending.
    """
    bot_id = getattr(row, "bot_id", None)
    if not bot_id or getattr(row, "ended_at", None) is None or not getattr(row, "id", None):
        return
    try:
        conn = session.connection()
        if conn.dialect.name != "postgresql":
            return
        with session.begin_nested():
            result = session.connection().execute(_STAGE, {
                "turn_id": str(row.id)[:160], "bot_id": str(bot_id)[:128],
                "task_ref": (str(row.task_ref)[:128] if getattr(row, "task_ref", None) else None),
            })
        if result.rowcount:
            from ..service.commit_wake import notify_in_transaction

            notify_in_transaction(session.connection(), "task_chain")
    except Exception:  # noqa: BLE001 - the turn ends regardless
        logger.warning("chain check staging failed for turn %s", getattr(row, "id", None), exc_info=True)


__all__ = ["EPOCH_EVENT", "stage_turn_end"]
