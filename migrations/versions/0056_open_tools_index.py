"""Index the tool calls still open (TASK-4364).

The startup recovery check looks for them. Without this it read every tool call
ever made: 5 GB and a minute of disk time at each start on a large database.

Revision ID: 0056_open_tools_index
Revises: 0055_any_report_topic
Create Date: 2026-12-26
"""

from __future__ import annotations

from alembic import op

revision = "0056_open_tools_index"
down_revision = "0055_any_report_topic"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # UnresolvedToolsStep.detect must repeat this exact predicate.
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_tool_call_records_open ON tool_call_records (turn_id)"
        " WHERE ended_at IS NULL AND result_text IS NULL"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_tool_call_records_open")
