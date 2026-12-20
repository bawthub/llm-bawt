"""Playground: nullable ``task_id`` on ``playground_artifacts`` (TASK-3631).

Uses the runtime's idempotent bootstrap, with no data transitions; existing
rows read as linked to no card. Online only because the bootstrap inspects
the actual catalog.

Revision ID: 0014_playground_task
Revises: 0013_playground_versions
Create Date: 2026-12-20
"""

from __future__ import annotations

from alembic import context, op

revision = "0014_playground_task"
down_revision = "0013_playground_versions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0014_playground_task inspects the live catalog; run it online, not with --sql")
    from llm_bawt.playground.store import bootstrap_playground_schema

    bootstrap_playground_schema(op.get_bind())


def downgrade() -> None:
    # Prior source ignores the nullable column. Preserve data.
    pass
