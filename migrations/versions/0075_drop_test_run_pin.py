"""Ops jobs: drop ``test_run_pin_json``, which nothing reads since v0.1.232 (TASK-4205).

Revision ID: 0075_drop_test_run_pin
Revises: 0074_playground_saves
Create Date: 2026-12-31
"""

from __future__ import annotations

from alembic import op

revision = "0075_drop_test_run_pin"
down_revision = "0074_playground_saves"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE IF EXISTS ops_jobs DROP COLUMN IF EXISTS test_run_pin_json")


def downgrade() -> None:
    # The source that used this column is gone; nothing to restore.
    pass
