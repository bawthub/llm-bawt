"""Say which later messages a saved message includes (TASK-4901).

``joined_message_ids`` lists the ids of the user's messages that were added to this one
while it waited, so a retry of one finds it. NULL on every other row.

Revision ID: 0071_joined_messages
Revises: 0070_report_turns
Create Date: 2026-12-30
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns

revision = "0071_joined_messages"
down_revision = "0070_report_turns"
branch_labels = None
depends_on = None

TABLES = ("messages", "forgotten_messages")


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0071_joined_messages inspects the live catalog; run it online, not with --sql")
    for table in TABLES:
        ensure_columns(op.get_bind(), table, {"joined_message_ids": ("JSONB", None)})


def downgrade() -> None:
    for table in TABLES:
        op.drop_column(table, "joined_message_ids")
