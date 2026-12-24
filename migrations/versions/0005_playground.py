"""Playground artifact table, archive and trash times, and indexes.

A fresh database gets the table as it was at this revision; 0007 and 0013 to
0015 add the rest. On an existing one only what is missing is added; no row
changes. Online only: it inspects the live catalog.

Revision ID: 0005_playground
Revises: 0004_gates
Create Date: 2026-11-19
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0005_playground"
down_revision = "0004_gates"
branch_labels = None
depends_on = None

TABLES = {
    "playground_artifacts": """
        CREATE TABLE playground_artifacts (
            id VARCHAR(40) PRIMARY KEY,
            user_id VARCHAR(128) NOT NULL,
            sender_bot_id VARCHAR(64) NOT NULL,
            title VARCHAR(200) NOT NULL,
            note VARCHAR(300),
            kind VARCHAR(16) NOT NULL,
            mime VARCHAR(200) NOT NULL,
            filename VARCHAR(255),
            size_bytes BIGINT NOT NULL,
            blob_key VARCHAR(80),
            inline_content TEXT,
            view_token_hash VARCHAR(64),
            created_at TIMESTAMPTZ NOT NULL,
            opened_at TIMESTAMPTZ,
            expired_at TIMESTAMPTZ
        )
    """,
}

ADDED_COLUMNS = {
    "archived_at": ("TIMESTAMPTZ", None),
    "trashed_at": ("TIMESTAMPTZ", None),
}

INDEXES = {
    "idx_playground_artifacts_user_created":
        "CREATE INDEX idx_playground_artifacts_user_created ON playground_artifacts (user_id, created_at)",
    "idx_playground_artifacts_opened_live":
        "CREATE INDEX idx_playground_artifacts_opened_live ON playground_artifacts (opened_at)",
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0005_playground inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_relations(conn, TABLES)
    ensure_columns(conn, "playground_artifacts", ADDED_COLUMNS)
    ensure_relations(conn, INDEXES)


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
