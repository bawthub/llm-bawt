"""Playground history: ``playground_versions`` and nullable ``revised_by_bot_id`` (TASK-3487).

Uses the runtime's idempotent bootstrap, with no data transitions; existing
rows read as never revised and have no earlier versions. A catalog that
already has both needs no DDL. Online only because the bootstrap inspects the
actual catalog.

Revision ID: 0013_playground_versions
Revises: 0012_ops_job_progress
Create Date: 2026-12-18
"""

from __future__ import annotations

from alembic import context, op

revision = "0013_playground_versions"
down_revision = "0012_ops_job_progress"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0013_playground_versions inspects the live catalog; run it online, not with --sql")
    from llm_bawt.playground.store import bootstrap_playground_schema

    bootstrap_playground_schema(op.get_bind())


def downgrade() -> None:
    # Prior source ignores the new table and nullable column. Preserve data.
    pass
