"""Ops jobs: indexes for the finish time and undelivered receipts (TASK-3998).

Databases stamped past 0002_ops_store skip the runtime ops bootstrap, so this
revision adds them there. Idempotent, and a no-op without ops_jobs. Online
only: it inspects the catalog.

Revision ID: 0017_ops_job_indexes
Revises: 0016_utility_usage_cost
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op

revision = "0017_ops_job_indexes"
down_revision = "0016_utility_usage_cost"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0017_ops_job_indexes inspects the live catalog; run it online, not with --sql")
    from sqlalchemy import inspect

    from llm_bawt.ops.store import ensure_job_indexes

    conn = op.get_bind()
    if inspect(conn).has_table("ops_jobs"):
        ensure_job_indexes(conn)


def downgrade() -> None:
    # Prior source ignores the indexes.
    pass
