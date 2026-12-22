"""Playground: nullable ``approved_revisions`` on ``playground_artifacts`` (TASK-3801).

Uses the runtime's idempotent bootstrap, with no data transitions; existing
rows read as not approved. Online only because the bootstrap inspects
the actual catalog.

Revision ID: 0015_playground_approved
Revises: 0014_playground_task
Create Date: 2026-12-22
"""

from __future__ import annotations

from alembic import context, op

revision = "0015_playground_approved"
down_revision = "0014_playground_task"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0015_playground_approved inspects the live catalog; run it online, not with --sql")
    from llm_bawt.playground.store import bootstrap_playground_schema

    bootstrap_playground_schema(op.get_bind())


def downgrade() -> None:
    # Prior source ignores the nullable column. Preserve data.
    pass
