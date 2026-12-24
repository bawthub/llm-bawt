"""Playground: nullable ``approved_revisions`` on ``playground_artifacts`` (TASK-3801).

Existing rows read as not approved. Online only: it inspects the live catalog.

Revision ID: 0015_playground_approved
Revises: 0014_playground_task
Create Date: 2026-12-22
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns

revision = "0015_playground_approved"
down_revision = "0014_playground_task"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0015_playground_approved inspects the live catalog; run it online, not with --sql")
    ensure_columns(op.get_bind(), "playground_artifacts", {"approved_revisions": ("TEXT", None)})


def downgrade() -> None:
    # Prior source ignores the nullable column. Preserve data.
    pass
