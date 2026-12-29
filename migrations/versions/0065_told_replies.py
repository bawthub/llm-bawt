"""Say which reply a line Narrator said on a call tells (TASK-4742).

``tells_message_id`` is the message that reply answers. NULL on every other row and on
lines from before this, which the chat places by their order as it did.

Revision ID: 0065_told_replies
Revises: 0064_turn_usage_summary
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns

revision = "0065_told_replies"
down_revision = "0064_turn_usage_summary"
branch_labels = None
depends_on = None

TABLES = ("messages", "forgotten_messages")


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0065_told_replies inspects the live catalog; run it online, not with --sql")
    for table in TABLES:
        ensure_columns(op.get_bind(), table, {"tells_message_id": ("VARCHAR(36)", None)})


def downgrade() -> None:
    for table in TABLES:
        op.drop_column(table, "tells_message_id")
