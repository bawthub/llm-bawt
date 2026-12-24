"""Delete the scheduled job dreams had in builds before v0.1.223 (TASK-4061).

v0.1.222 doesn't know its type and can't read any job while the row is there.

Revision ID: 0040_drop_dreams_job
Revises: 0039_remaining_stores
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import op

revision = "0040_drop_dreams_job"
down_revision = "0039_remaining_stores"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # As text: an install that never had the job has no such label.
    op.execute("DELETE FROM job_runs WHERE job_id IN"
               " (SELECT id FROM scheduled_jobs WHERE job_type::text = 'DREAMS')")
    op.execute("DELETE FROM scheduled_jobs WHERE job_type::text = 'DREAMS'")


def downgrade() -> None:
    pass
