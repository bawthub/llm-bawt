"""The nightly memory update (TASK-4089).

Memories gain a mark for the user's own edits, their earlier wordings, and who
retired them and why, so a retired one can come back. ``companion_memory_updates``
holds one row per stretch of conversation a bot went over, from claim to done.

Memory is on by default from here, and talking like a companion is a setting of
its own: every scope that had turned ``companion_memory`` on gets that one too,
so its bots keep talking the way they did.

The digest and cursor tables stay: the previous release still reads them.

Revision ID: 0045_memory_update
Revises: 0044_finish_drops
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0045_memory_update"
down_revision = "0044_finish_drops"
branch_labels = None
depends_on = None

TABLES = {
    "companion_memory_updates": """
        CREATE TABLE companion_memory_updates (
            id VARCHAR(36) PRIMARY KEY,
            bot_id VARCHAR(64) NOT NULL,
            user_id VARCHAR(100) NOT NULL,
            -- The messages after from_ts, up to and including through_ts.
            -- 0 is the first one, which reads what older releases kept.
            from_ts DOUBLE PRECISION NOT NULL,
            through_ts DOUBLE PRECISION NOT NULL,
            day DATE NOT NULL,
            status VARCHAR(8) NOT NULL CHECK (status IN ('claimed', 'waiting', 'refused', 'done')),
            claim_token VARCHAR(36),
            lease_expires_at DOUBLE PRECISION,
            attempts INTEGER NOT NULL DEFAULT 0,
            tried_at DOUBLE PRECISION NOT NULL,
            retry_at DOUBLE PRECISION,
            failing_since DOUBLE PRECISION,
            last_error TEXT,
            -- Memory ids only, never their text.
            added JSONB NOT NULL DEFAULT '[]',
            revised JSONB NOT NULL DEFAULT '[]',
            retired JSONB NOT NULL DEFAULT '[]',
            finished_at DOUBLE PRECISION,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (bot_id, user_id, from_ts)
        )
    """,
}

COLUMNS = {
    "user_edited": ("BOOLEAN NOT NULL DEFAULT FALSE", None),
    "old_versions": ("JSONB NOT NULL DEFAULT '[]'", None),
    "retired_at": ("TIMESTAMP", None),
    "retired_by": ("VARCHAR(8)", None),
    "retired_why": ("TEXT", None),
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0045_memory_update inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_relations(conn, TABLES)
    ensure_columns(conn, "companion_moments", COLUMNS)
    # The previous release sorted memories by kind; nothing does now.
    op.execute("ALTER TABLE companion_moments ALTER COLUMN kind SET DEFAULT 'memory'")
    op.execute("UPDATE companion_moments SET status = 'active' WHERE status = 'resolved'")
    # It also stamped every recall; from here the stamp means the follow-up was asked about.
    op.execute("UPDATE companion_moments SET last_mentioned_at = NULL WHERE last_mentioned_at::date < follow_up_after")
    op.execute("""
        INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)
        SELECT scope_type, scope_id, 'companion_style', value_json, now()
        FROM runtime_settings WHERE key = 'companion_memory' AND value_json = 'true'
        ON CONFLICT (scope_type, scope_id, key) DO NOTHING
    """)


def downgrade() -> None:
    # Preserve all rows.
    pass
