"""Playground: nullable ``task_id`` on ``playground_artifacts`` (TASK-3631).

Existing rows read as linked to no card. Online only: it inspects the live catalog.

Revision ID: 0014_playground_task
Revises: 0013_playground_versions
Create Date: 2026-12-20
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns

revision = "0014_playground_task"
down_revision = "0013_playground_versions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0014_playground_task inspects the live catalog; run it online, not with --sql")
    ensure_columns(op.get_bind(), "playground_artifacts", {"task_id": ("VARCHAR(32)", None)})


def downgrade() -> None:
    # Prior source ignores the nullable column. Preserve data.
    pass
