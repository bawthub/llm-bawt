"""Ops jobs: indexes for the finish time and undelivered receipts (TASK-3998).

Idempotent, and a no-op without ops_jobs. Online only: it inspects the catalog.

Revision ID: 0017_ops_job_indexes
Revises: 0016_utility_usage_cost
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import inspect

from llm_bawt.utils.schema import ensure_relations

revision = "0017_ops_job_indexes"
down_revision = "0016_utility_usage_cost"
branch_labels = None
depends_on = None

INDEXES = {
    "ix_ops_jobs_finished_at": "CREATE INDEX ix_ops_jobs_finished_at ON ops_jobs (finished_at)",
    "ix_ops_jobs_receipt_due": """
        CREATE INDEX ix_ops_jobs_receipt_due ON ops_jobs (finished_at, id)
        WHERE receipt_callback_json IS NOT NULL AND receipt_callback_delivery_id IS NULL
    """,
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0017_ops_job_indexes inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    if inspect(conn).has_table("ops_jobs"):
        ensure_relations(conn, INDEXES)


def downgrade() -> None:
    # Prior source ignores the indexes.
    pass
