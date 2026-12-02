"""Chain-check tables and the turn-end staging hook (TASK-2700).

``task_chain_checks`` is the durable queue: one row per ended turn, written in
the turn's own terminal transaction, so a check can never be lost between a
turn ending and the app noticing. The app loop drains it.

``task_chain_breaks`` is one row per broken chain on a card: open while the
card lacks a next event, ``notified`` once its owner was woken, ``escalated``
once a coordinator was told, ``resolved`` when the card has a next event again
or closed. At most one open row per card.

``task_chain_holds`` are next events the app can't see by itself (a host job
queue, a CI run): a runner registers one for a card with an expiry and
releases it when it finishes. An expired hold counts as gone and rechecks the
card.

``task_chain_events`` records each release or restart event once, so its
WAITING cards are woken once.
"""
from __future__ import annotations

import logging

from sqlalchemy import text

from ..utils.schema import SchemaBootstrapGuard

logger = logging.getLogger(__name__)

#: The ``task_chain_events`` row whose time marks the first run: ops jobs that
#: finished before it are never treated as events, so deploying resends nothing.
EPOCH_EVENT = "*epoch*"

_DDL = {
    "task_chain_checks": """
        CREATE TABLE IF NOT EXISTS task_chain_checks (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            turn_id VARCHAR(160) NOT NULL UNIQUE,
            bot_id VARCHAR(128) NOT NULL,
            task_ref VARCHAR(128),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            processed_at TIMESTAMPTZ
        )
    """,
    "ix_task_chain_checks_due": """
        CREATE INDEX IF NOT EXISTS ix_task_chain_checks_due
        ON task_chain_checks (id) WHERE processed_at IS NULL
    """,
    "task_chain_breaks": """
        CREATE TABLE IF NOT EXISTS task_chain_breaks (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            task_ref VARCHAR(128) NOT NULL,
            bot_id VARCHAR(128) NOT NULL,
            state VARCHAR(16) NOT NULL
              CHECK (state IN ('notified','escalated','resolved')),
            missing TEXT,
            owner_delivery_id VARCHAR(96),
            escalated_to VARCHAR(128),
            escalation_delivery_id VARCHAR(96),
            opened_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            escalated_at TIMESTAMPTZ,
            resolved_at TIMESTAMPTZ,
            resolution TEXT
        )
    """,
    "ux_task_chain_breaks_open": """
        CREATE UNIQUE INDEX IF NOT EXISTS ux_task_chain_breaks_open
        ON task_chain_breaks (task_ref) WHERE state <> 'resolved'
    """,
    "task_chain_holds": """
        CREATE TABLE IF NOT EXISTS task_chain_holds (
            id VARCHAR(64) PRIMARY KEY,
            task_ref VARCHAR(128) NOT NULL,
            bot_id VARCHAR(128),
            source VARCHAR(64) NOT NULL,
            ref VARCHAR(200) NOT NULL,
            note TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            expires_at TIMESTAMPTZ NOT NULL,
            released_at TIMESTAMPTZ,
            expiry_checked_at TIMESTAMPTZ,
            UNIQUE (source, ref)
        )
    """,
    "ix_task_chain_holds_live": """
        CREATE INDEX IF NOT EXISTS ix_task_chain_holds_live
        ON task_chain_holds (task_ref) WHERE released_at IS NULL
    """,
    "task_chain_events": """
        CREATE TABLE IF NOT EXISTS task_chain_events (
            id VARCHAR(160) PRIMARY KEY,
            kind VARCHAR(16) NOT NULL CHECK (kind IN ('epoch','release','restart')),
            note TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            processed_at TIMESTAMPTZ
        )
    """,
}

_guard = SchemaBootstrapGuard()


def _bootstrap(conn) -> None:
    for ddl in _DDL.values():
        conn.execute(text(ddl))
    conn.execute(text(
        "INSERT INTO task_chain_events (id, kind, note, processed_at)"
        " VALUES (:id, 'epoch', 'chain check first run', now()) ON CONFLICT DO NOTHING"
    ), {"id": EPOCH_EVENT})


def ensure_schema(engine) -> None:
    """Create the chain-check tables once per engine (PostgreSQL only)."""
    if getattr(getattr(engine, "dialect", None), "name", None) != "postgresql":
        return
    _guard.run(engine, "task_chain", _bootstrap)


_STAGE = text("""
    INSERT INTO task_chain_checks (turn_id, bot_id, task_ref)
    SELECT :turn_id, :bot_id, :task_ref
    WHERE to_regclass('task_chain_checks') IS NOT NULL
    ON CONFLICT (turn_id) DO NOTHING
""")


def stage_turn_end(session, row) -> None:
    """Queue a chain check for ``row``'s ended turn, in its terminal transaction.

    Called from :func:`..service.turn_terminal_effects.record_terminal_effects`
    on every update of an ended turn, so it is idempotent (one row per turn).
    It runs in a savepoint and never raises: a chain check must never stop a
    turn from ending. Before the app has created the table it does nothing.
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


__all__ = ["EPOCH_EVENT", "ensure_schema", "stage_turn_end"]
