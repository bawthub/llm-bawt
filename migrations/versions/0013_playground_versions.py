"""Playground history: ``playground_versions`` and nullable ``revised_by_bot_id`` (TASK-3487).

Existing rows read as never revised and have no earlier versions. Only what is
missing is added. Online only: it inspects the live catalog.

Revision ID: 0013_playground_versions
Revises: 0012_ops_job_progress
Create Date: 2026-12-18
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0013_playground_versions"
down_revision = "0012_ops_job_progress"
branch_labels = None
depends_on = None

TABLES = {
    "playground_versions": """
        CREATE TABLE playground_versions (
            artifact_id VARCHAR(40) NOT NULL,
            revision INTEGER NOT NULL,
            author_bot_id VARCHAR(64) NOT NULL,
            title VARCHAR(200) NOT NULL,
            note VARCHAR(300),
            kind VARCHAR(16) NOT NULL,
            mime VARCHAR(200) NOT NULL,
            filename VARCHAR(255),
            size_bytes BIGINT NOT NULL,
            blob_key VARCHAR(80),
            inline_content TEXT,
            created_at TIMESTAMPTZ NOT NULL,
            PRIMARY KEY (artifact_id, revision)
        )
    """,
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0013_playground_versions inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_columns(conn, "playground_artifacts", {"revised_by_bot_id": ("VARCHAR(64)", None)})
    ensure_relations(conn, TABLES)


def downgrade() -> None:
    # Prior source ignores the new table and nullable column. Preserve data.
    pass
