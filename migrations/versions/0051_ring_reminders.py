"""Record which reminders the person asked to be called for (TASK-4242).

The server default lets the previous release keep adding schedules after a
rollback. Online only: it inspects the live catalog, so a replay takes no lock.

Revision ID: 0051_ring_reminders
Revises: 0050_media_models
Create Date: 2026-12-25
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns

revision = "0051_ring_reminders"
down_revision = "0050_media_models"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0051_ring_reminders inspects the live catalog; run it online, not with --sql")
    ensure_columns(op.get_bind(), "prompt_schedules", {"ring": ("BOOLEAN NOT NULL DEFAULT false", None)})


def downgrade() -> None:
    op.drop_column("prompt_schedules", "ring")
