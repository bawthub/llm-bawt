"""Keep the portrait a new one replaced, so a change can be undone (TASK-4759).

NULL until a portrait is replaced. It lives on the bot's own row, so it goes when
the portrait is removed or the profile is deleted.

Revision ID: 0066_portrait_undo
Revises: 0065_told_replies
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns

revision = "0066_portrait_undo"
down_revision = "0065_told_replies"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0066_portrait_undo inspects the live catalog; run it online, not with --sql")
    ensure_columns(op.get_bind(), "bot_portraits", {
        "previous_image": ("BYTEA", None),
        "previous_sha256": ("VARCHAR(64)", None),
    })


def downgrade() -> None:
    op.drop_column("bot_portraits", "previous_sha256")
    op.drop_column("bot_portraits", "previous_image")
