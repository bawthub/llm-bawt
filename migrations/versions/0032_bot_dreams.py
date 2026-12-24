"""Bot dreams: one row per quiet stretch, from claim to finished dream (TASK-4061).

A dream is its own kind of entry, never a row in ``messages``, so nothing that
reads conversation (summaries, memory, unread counts, voice) can take one for
something that was said.

Revision ID: 0032_bot_dreams
Revises: 0031_drop_task_chain_holds
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_relations

revision = "0032_bot_dreams"
down_revision = "0031_drop_task_chain_holds"
branch_labels = None
depends_on = None

TABLES = {
    "bot_dreams": """
        CREATE TABLE bot_dreams (
            id VARCHAR(36) PRIMARY KEY,
            bot_id VARCHAR(64) NOT NULL,
            user_id VARCHAR(100) NOT NULL,
            -- The user's last message before the quiet stretch, and its thread.
            anchor_message_id VARCHAR(96) NOT NULL,
            anchor_at DOUBLE PRECISION NOT NULL,
            session_id VARCHAR(36) NOT NULL,
            status VARCHAR(8) NOT NULL CHECK (status IN ('claimed', 'waiting', 'done')),
            claim_token VARCHAR(36),
            lease_expires_at DOUBLE PRECISION,
            attempts INTEGER NOT NULL DEFAULT 0,
            -- NULL on a waiting row: this stretch gets no dream.
            retry_at DOUBLE PRECISION,
            last_error TEXT,
            dreamed_at DOUBLE PRECISION NOT NULL,
            content TEXT,
            gist TEXT,
            recipe JSONB,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (bot_id, user_id, anchor_message_id),
            CHECK (status <> 'done' OR (content IS NOT NULL AND gist IS NOT NULL))
        )
    """,
}

INDEXES = {
    "ix_bot_dreams_time": "CREATE INDEX ix_bot_dreams_time ON bot_dreams (bot_id, user_id, dreamed_at)",
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0032_bot_dreams inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_relations(conn, TABLES)
    ensure_relations(conn, INDEXES)


def downgrade() -> None:
    # Preserve all rows.
    pass
