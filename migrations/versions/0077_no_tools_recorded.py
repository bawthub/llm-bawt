"""Keep whether an agent's reply ran any tools (TASK-5067).

``no_tools_recorded`` is true on a finished agent turn whose reply has no recorded tool
call. The chat marks that reply. NULL on every other turn and on turns from before this.

Revision ID: 0077_no_tools_recorded
Revises: 0076_bot_workspaces
Create Date: 2026-12-31
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns

revision = "0077_no_tools_recorded"
down_revision = "0076_bot_workspaces"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0077_no_tools_recorded inspects the live catalog; run it online, not with --sql")
    ensure_columns(op.get_bind(), "turn_logs", {"no_tools_recorded": ("BOOLEAN", None)})


def downgrade() -> None:
    op.drop_column("turn_logs", "no_tools_recorded")
