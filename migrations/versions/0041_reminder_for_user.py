"""Record which schedules are reminders a person asked for, and their alert (TASK-4087).

The server default lets v0.1.222 keep adding schedules after a rollback. Online
only: it inspects the live catalog, so a replay takes no table lock.

Revision ID: 0041_reminder_for_user
Revises: 0040_drop_dreams_job
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns

revision = "0041_reminder_for_user"
down_revision = "0040_drop_dreams_job"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0041_reminder_for_user inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_columns(conn, "prompt_schedules", {"for_user": ("BOOLEAN NOT NULL DEFAULT false", None)})
    ensure_columns(conn, "prompt_occurrences", {"user_alert": ("VARCHAR", None)})


def downgrade() -> None:
    op.drop_column("prompt_occurrences", "user_alert")
    op.drop_column("prompt_schedules", "for_user")
