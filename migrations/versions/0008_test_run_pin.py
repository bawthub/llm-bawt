"""Does nothing: 0075_drop_test_run_pin drops the column this added (TASK-2699).

It added ``ops_jobs.test_run_pin_json``. A database with current tables and no
recorded revision runs every revision, so adding the column again here would
lock ``ops_jobs`` and fail the start while a backup runs (TASK-3977).

Revision ID: 0008_test_run_pin
Revises: 0007_playground_revisions
Create Date: 2026-12-02
"""

from __future__ import annotations

revision = "0008_test_run_pin"
down_revision = "0007_playground_revisions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
