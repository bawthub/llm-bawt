"""Renaming a bot for real: its ID follows its name (TASK-4564).

``bot_renames`` is the queue and record of ID changes: a saved name stages one,
and the app moves the bot's data once it is idle. ``bot_slug_aliases`` already
keeps the old ID from being reused; ``renamed_from`` is that ID exactly as it
was. Only a row with it set is the same bot under its earlier ID, so only then
do messages to the old ID go to the bot. Every existing row keeps NULL.

Revision ID: 0062_bot_renames
Revises: 0061_api_balance_credits
Create Date: 2026-12-27
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0062_bot_renames"
down_revision = "0061_api_balance_credits"
branch_labels = None
depends_on = None

TABLES = {
    "bot_renames": """
        CREATE TABLE bot_renames (
            id BIGSERIAL PRIMARY KEY,
            old_slug VARCHAR(128) NOT NULL,
            new_slug VARCHAR(128) NOT NULL,
            -- Put back when the move turns out to be impossible.
            old_name VARCHAR(255) NOT NULL,
            new_name VARCHAR(255) NOT NULL,
            -- pending: waiting for the bot to be idle. moved: the bot has its new
            -- ID, rows written meanwhile still follow. done / refused: finished.
            status VARCHAR(16) NOT NULL DEFAULT 'pending'
                CONSTRAINT ck_bot_renames_status CHECK (status IN ('pending', 'moved', 'done', 'refused')),
            requested_by VARCHAR(128) NOT NULL,
            -- Set while BawtHub's rows may already be under this ID and the bot
            -- isn't: they go back before anything else happens to the bot's ID.
            bawthub_slug VARCHAR(128),
            error TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            moved_at TIMESTAMPTZ,
            finished_at TIMESTAMPTZ
        )
    """,
}

INDEXES = {
    "uq_bot_renames_pending_old":
        "CREATE UNIQUE INDEX uq_bot_renames_pending_old ON bot_renames (old_slug) WHERE status = 'pending'",
    "uq_bot_renames_pending_new":
        "CREATE UNIQUE INDEX uq_bot_renames_pending_new ON bot_renames (new_slug) WHERE status = 'pending'",
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0062_bot_renames inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_relations(conn, TABLES)
    ensure_relations(conn, INDEXES)
    ensure_columns(conn, "bot_slug_aliases", {"renamed_from": ("VARCHAR(128)", None)})


def downgrade() -> None:
    # Preserve all rows.
    pass
