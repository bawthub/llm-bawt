"""Playground revisions: nullable ``revision``/``updated_at`` and the retired-blob table.

Existing rows read as revision 1. ``playground_retired_blobs`` records blobs a
revision replaced until the sweep deletes them. Only what is missing is added.
Online only: it inspects the live catalog.

Revision ID: 0007_playground_revisions
Revises: 0006_utility_usage
Create Date: 2026-11-25
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0007_playground_revisions"
down_revision = "0006_utility_usage"
branch_labels = None
depends_on = None

RELATIONS = {
    "playground_retired_blobs": """
        CREATE TABLE playground_retired_blobs (
            blob_key VARCHAR(80) PRIMARY KEY,
            artifact_id VARCHAR(40) NOT NULL,
            retired_at TIMESTAMPTZ NOT NULL
        )
    """,
    "idx_playground_retired_blobs_retired":
        "CREATE INDEX idx_playground_retired_blobs_retired ON playground_retired_blobs (retired_at)",
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0007_playground_revisions inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_columns(conn, "playground_artifacts", {
        "revision": ("INTEGER", None),
        "updated_at": ("TIMESTAMPTZ", None),
    })
    ensure_relations(conn, RELATIONS)


def downgrade() -> None:
    # Prior source ignores the two nullable columns. Preserve data.
    pass
