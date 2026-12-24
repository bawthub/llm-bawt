"""Utility usage table and its creation-time index.

A fresh database gets both; 0016 adds the cost. On an existing one only what is
missing is added, and rows, defaults and the sequence stay as they are. Online
only: it inspects the live catalog.

Revision ID: 0006_utility_usage
Revises: 0005_playground
Create Date: 2026-11-19
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_relations

revision = "0006_utility_usage"
down_revision = "0005_playground"
branch_labels = None
depends_on = None

RELATIONS = {
    "utility_usage": """
        CREATE TABLE utility_usage (
            id BIGSERIAL PRIMARY KEY,
            created_at TIMESTAMPTZ NOT NULL,
            caller VARCHAR(64) NOT NULL,
            bot_id VARCHAR(64),
            model VARCHAR(128),
            input_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            cache_write_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            estimated BOOLEAN NOT NULL,
            elapsed_ms INTEGER NOT NULL,
            outcome VARCHAR(32) NOT NULL
        )
    """,
    "ix_utility_usage_created": "CREATE INDEX ix_utility_usage_created ON utility_usage (created_at)",
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0006_utility_usage inspects the live catalog; run it online, not with --sql")
    ensure_relations(op.get_bind(), RELATIONS)


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
