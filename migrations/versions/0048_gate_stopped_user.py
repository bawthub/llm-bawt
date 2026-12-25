"""Record whose turn a user-Stop queue hold is from (TASK-4204).

Online only: it inspects the live catalog, so a replay takes no table lock.

Revision ID: 0048_gate_stopped_user
Revises: 0047_missed_dismissed
Create Date: 2026-12-25
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns

revision = "0048_gate_stopped_user"
down_revision = "0047_missed_dismissed"
branch_labels = None
depends_on = None


def create_tables(conn) -> None:
    ensure_columns(conn, "system_gates", {"stopped_user_id": ("TEXT", None)})


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0048_gate_stopped_user inspects the live catalog; run it online, not with --sql")
    create_tables(op.get_bind())


def downgrade() -> None:
    op.drop_column("system_gates", "stopped_user_id")
