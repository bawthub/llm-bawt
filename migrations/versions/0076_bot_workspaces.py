"""The name each bot's files go by in the bots' workspace, and the deleted ones (TASK-5002).

Revision ID: 0076_bot_workspaces
Revises: 0075_drop_test_run_pin
Create Date: 2026-12-31
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import ensure_relations

revision = "0076_bot_workspaces"
down_revision = "0075_drop_test_run_pin"
branch_labels = None
depends_on = None

TABLES = {
    "deleted_workspaces": "CREATE TABLE deleted_workspaces (name VARCHAR(128) PRIMARY KEY)",
    "bot_workspaces": """
        CREATE TABLE bot_workspaces (
            bot_id VARCHAR(128) PRIMARY KEY,
            name VARCHAR(128) NOT NULL UNIQUE
        )
    """,
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0076_bot_workspaces inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    if "bot_workspaces" not in ensure_relations(conn, TABLES):
        return
    # v0.1.232 named the files after the bot's ID, so every bot there is keeps its ID as
    # the name. One whose profile alone was deleted still has its sessions, and its files.
    for table, column in (("bot_profiles", "slug"), ("sessions", "bot_id")):
        if conn.execute(text("SELECT to_regclass(:table)"), {"table": table}).scalar():
            conn.execute(text(
                f"INSERT INTO bot_workspaces (bot_id, name) SELECT DISTINCT {column}, {column} FROM {table}"
                f" WHERE length({column}) BETWEEN 1 AND 128 ON CONFLICT DO NOTHING"))


def downgrade() -> None:
    # Prior source ignores the new tables. Preserve data.
    pass
