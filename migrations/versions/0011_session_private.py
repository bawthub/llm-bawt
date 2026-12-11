"""Sessions: private flag (TASK-3002).

A private session's messages are never saved: its turns resolve an ephemeral
persistence sink instead of the durable one. Idempotent; a no-op without the
sessions table.

Revision ID: 0011_session_private
Revises: 0010_drop_old_memory
Create Date: 2026-12-11
"""

from __future__ import annotations

from alembic import op

revision = "0011_session_private"
down_revision = "0010_drop_old_memory"
branch_labels = None
depends_on = None


def upgrade() -> None:
    from sqlalchemy import inspect

    if not inspect(op.get_bind()).has_table("sessions"):
        return
    op.execute("ALTER TABLE sessions ADD COLUMN IF NOT EXISTS is_private BOOLEAN NOT NULL DEFAULT FALSE")


def downgrade() -> None:
    from sqlalchemy import inspect

    if not inspect(op.get_bind()).has_table("sessions"):
        return
    op.execute("ALTER TABLE sessions DROP COLUMN IF EXISTS is_private")
