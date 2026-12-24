"""Record which schedules are reminders a person asked for, and their alert (TASK-4087).

The server default lets v0.1.222 keep adding schedules after a rollback.

Revision ID: 0041_reminder_for_user
Revises: 0040_drop_dreams_job
Create Date: 2026-12-24
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0041_reminder_for_user"
down_revision = "0040_drop_dreams_job"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("prompt_schedules", sa.Column(
        "for_user", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column("prompt_occurrences", sa.Column("user_alert", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("prompt_occurrences", "user_alert")
    op.drop_column("prompt_schedules", "for_user")
