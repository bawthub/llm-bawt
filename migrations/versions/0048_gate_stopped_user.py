"""Record whose turn a user-Stop queue hold is from (TASK-4204).

Its own table, not a column on ``system_gates``: changing a gate table raises
``ops_schema_version``, and the ops service of an install that rolled back
would then refuse to work. No foreign key, so ``system_gates`` isn't locked.

Online only: it inspects the live catalog, so a replay takes no table lock.

Revision ID: 0048_gate_stopped_user
Revises: 0047_missed_dismissed
Create Date: 2026-12-25
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_relations

revision = "0048_gate_stopped_user"
down_revision = "0047_missed_dismissed"
branch_labels = None
depends_on = None

TABLES = {
    "user_stop_hold_owners": """
        CREATE TABLE IF NOT EXISTS user_stop_hold_owners (
            gate_id BIGINT PRIMARY KEY,
            user_id TEXT NOT NULL
        )
    """,
}


def create_tables(conn) -> None:
    ensure_relations(conn, TABLES)


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0048_gate_stopped_user inspects the live catalog; run it online, not with --sql")
    create_tables(op.get_bind())


def downgrade() -> None:
    op.drop_table("user_stop_hold_owners")
