"""Playground: what a page saves for itself, ``playground_saves`` (TASK-4926).

Revision ID: 0074_playground_saves
Revises: 0073_playground_approvers
Create Date: 2026-12-31
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_relations

revision = "0074_playground_saves"
down_revision = "0073_playground_approvers"
branch_labels = None
depends_on = None

TABLES = {
    "playground_saves": """
        CREATE TABLE playground_saves (
            artifact_id VARCHAR(40) NOT NULL,
            version INTEGER NOT NULL,
            data TEXT NOT NULL,
            writers TEXT NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            PRIMARY KEY (artifact_id)
        )
    """,
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0074_playground_saves inspects the live catalog; run it online, not with --sql")
    ensure_relations(op.get_bind(), TABLES)


def downgrade() -> None:
    # Prior source ignores the new table. Preserve data.
    pass
