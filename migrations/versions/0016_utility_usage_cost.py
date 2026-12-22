"""Utility usage: nullable ``cost_usd`` per background call (TASK-3841).

Uses the runtime's idempotent bootstrap, with no data transitions; existing
rows read as unpriced. Online only because the bootstrap inspects the actual
catalog.

Revision ID: 0016_utility_usage_cost
Revises: 0015_playground_approved
Create Date: 2026-12-22
"""

from __future__ import annotations

from alembic import context, op

revision = "0016_utility_usage_cost"
down_revision = "0015_playground_approved"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0016_utility_usage_cost inspects the live catalog; run it online, not with --sql")
    from llm_bawt.service.usage.utility_usage import bootstrap_utility_usage_schema

    bootstrap_utility_usage_schema(op.get_bind())


def downgrade() -> None:
    # Prior source ignores the nullable column. Preserve data.
    pass
