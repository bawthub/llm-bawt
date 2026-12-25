"""Retry the drops 0020 and 0037 may have skipped, and clear dead quota fallbacks (TASK-4168).

Those revisions leave an index or column in place when its table is busy, and a
recorded revision never runs again. This tries once more. Nothing reads what is
left, so a table that is busy again keeps it with a warning and the app starts.
A fallback whose endpoint was deleted before deletes cleared it makes every
later edit of that bot's profile fail.

Revision ID: 0044_finish_drops
Revises: 0043_bot_portraits
Create Date: 2026-12-25
"""

from __future__ import annotations

import logging

from alembic import context, op
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from llm_bawt.utils.schema import drop_columns, drop_indexes

logger = logging.getLogger(__name__)

revision = "0044_finish_drops"
down_revision = "0043_bot_portraits"
branch_labels = None
depends_on = None

INDEXES = (
    "ix_tool_call_records_bash_clone", "ix_tool_call_records_file_path_trgm",
    "ix_turn_logs_stream", "ix_turn_logs_bot_id", "ix_tool_call_records_turn_id",
    "idx_system_events_outbox",
)
COLUMNS = ("overlapping", "manifest_truncated")

DEAD_FALLBACKS = text("""
    SELECT slug, secondary_endpoint_id AS dead FROM bot_profiles b
    WHERE secondary_endpoint_id IS NOT NULL
      AND NOT EXISTS (SELECT 1 FROM model_endpoints e WHERE e.id = b.secondary_endpoint_id)""")
# The running app can save a new fallback after the read, so clear only the dead id it saw.
CLEAR_FALLBACK = text("""
    UPDATE bot_profiles SET secondary_endpoint_id = NULL
    WHERE slug = :slug AND secondary_endpoint_id = :dead
      AND NOT EXISTS (SELECT 1 FROM model_endpoints e WHERE e.id = :dead)""")


def clear_dead_fallbacks(conn) -> None:
    for row in conn.execute(DEAD_FALLBACKS).mappings().all():
        try:
            with conn.begin_nested():
                conn.execute(CLEAR_FALLBACK, dict(row))
        except IntegrityError as exc:
            # The endpoint trigger refuses any write to a bot whose own model no longer fits
            # its harness. That bot needs a new model; it must not keep the app from starting.
            logger.warning("Bot %s keeps a dead quota fallback: %s", row["slug"], exc.orig)


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0044_finish_drops inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    clear_dead_fallbacks(conn)
    drop_columns(conn, "turn_changed_files", COLUMNS)
    drop_indexes(conn, INDEXES)


def downgrade() -> None:
    # Nothing reads what was dropped.
    pass
