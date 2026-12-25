"""The per-bot lock every admission, claim and reset takes."""

from __future__ import annotations

from sqlalchemy import text as sa_text


def lock_target(conn, bot_id: str) -> None:
    """The shared per-bot admission lock (no-op off PostgreSQL)."""
    if conn.dialect.name == "postgresql":
        conn.execute(
            sa_text("SELECT pg_advisory_xact_lock(hashtext(:target))"),
            {"target": bot_id},
        )
