"""Utility usage: nullable ``cost_usd`` per background call (TASK-3841).

Existing rows read as unpriced. Online only: it inspects the live catalog.

Revision ID: 0016_utility_usage_cost
Revises: 0015_playground_approved
Create Date: 2026-12-22
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns

revision = "0016_utility_usage_cost"
down_revision = "0015_playground_approved"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0016_utility_usage_cost inspects the live catalog; run it online, not with --sql")
    ensure_columns(op.get_bind(), "utility_usage", {"cost_usd": ("NUMERIC(18, 8)", None)})


def downgrade() -> None:
    # Prior source ignores the nullable column. Preserve data.
    pass
