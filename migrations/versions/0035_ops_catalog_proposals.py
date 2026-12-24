"""Proposed edits of the ops catalog, waiting for a person to decide.

Takes ops_catalog_proposals over from the runtime bootstrap (TASK-3977). A fresh
database gets it complete. On an existing one only what is missing is added.

Revision ID: 0035_ops_catalog_proposals
Revises: 0034_turn_side_tables
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0035_ops_catalog_proposals"
down_revision = "0034_turn_side_tables"
branch_labels = None
depends_on = None

TABLE = {
    "ops_catalog_proposals": """
        CREATE TABLE ops_catalog_proposals (
            id VARCHAR PRIMARY KEY,
            batch_id VARCHAR NOT NULL,
            position INTEGER NOT NULL,
            operation_slug VARCHAR NOT NULL,
            base_version INTEGER NOT NULL,
            before_json TEXT NOT NULL,
            after_json TEXT NOT NULL,
            reason TEXT NOT NULL,
            status VARCHAR NOT NULL,
            proposed_by VARCHAR NOT NULL,
            decided_by VARCHAR,
            decided_at TIMESTAMPTZ,
            result_version INTEGER,
            created_at TIMESTAMPTZ NOT NULL,
            proposer_turn_id VARCHAR,
            wake_delivery_id VARCHAR
        )
    """,
}

# Columns that came after the table's first release.
ADDED_COLUMNS = {
    "proposer_turn_id": ("VARCHAR", None),
    "wake_delivery_id": ("VARCHAR", None),
}

INDEXES = {
    f"ix_ops_catalog_proposals_{column}":
        f"CREATE INDEX ix_ops_catalog_proposals_{column} ON ops_catalog_proposals ({column})"
    for column in ("batch_id", "operation_slug", "status")
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0035_ops_catalog_proposals inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_relations(conn, TABLE)
    ensure_columns(conn, "ops_catalog_proposals", ADDED_COLUMNS)
    ensure_relations(conn, INDEXES)


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
