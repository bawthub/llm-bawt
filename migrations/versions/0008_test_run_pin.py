"""Ops jobs: nullable ``test_run_pin_json`` (TASK-2699).

The reconciler writes the toolchain image ID and reuse record of a test_run
job here once, before dispatch. Databases already stamped past
0002_ops_store skip the runtime ops bootstrap, so this revision adds the
column there. Idempotent (IF NOT EXISTS, and a no-op without ops_jobs);
existing rows read as unpinned. Online only: it inspects the catalog.

Revision ID: 0008_test_run_pin
Revises: 0007_playground_revisions
Create Date: 2026-12-02
"""

from __future__ import annotations

from alembic import op

revision = "0008_test_run_pin"
down_revision = "0007_playground_revisions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    from sqlalchemy import inspect

    conn = op.get_bind()
    # No ops_jobs yet: whatever creates it later (0002 or the runtime
    # bootstrap) already includes the column.
    if inspect(conn).has_table("ops_jobs"):
        op.execute("ALTER TABLE ops_jobs ADD COLUMN IF NOT EXISTS test_run_pin_json TEXT")


def downgrade() -> None:
    # Prior source ignores the nullable column. Preserve data.
    pass
