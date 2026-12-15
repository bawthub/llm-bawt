"""Ops jobs: nullable ``progress_json`` (TASK-3262).

The reconciler stores a running job's latest worker progress here, such as
why a test run waits for memory. Databases already stamped past
0002_ops_store skip the runtime ops bootstrap, so this revision adds the
column there. Idempotent (IF NOT EXISTS, and a no-op without ops_jobs);
existing rows read as no progress. Online only: it inspects the catalog.

Revision ID: 0012_ops_job_progress
Revises: 0011_session_private
Create Date: 2026-12-15
"""

from __future__ import annotations

from alembic import op

revision = "0012_ops_job_progress"
down_revision = "0011_session_private"
branch_labels = None
depends_on = None


def upgrade() -> None:
    from sqlalchemy import inspect

    conn = op.get_bind()
    # No ops_jobs yet: whatever creates it later (0002 or the runtime
    # bootstrap) already includes the column.
    if inspect(conn).has_table("ops_jobs"):
        op.execute("ALTER TABLE ops_jobs ADD COLUMN IF NOT EXISTS progress_json TEXT")


def downgrade() -> None:
    # Prior source ignores the nullable column. Preserve data.
    pass
