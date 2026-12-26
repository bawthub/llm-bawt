"""A report can be about anything the user types (TASK-4349).

``topic`` holds the typed words, or the id of a ready-made topic as before.

Revision ID: 0055_any_report_topic
Revises: 0054_memory_leftovers
Create Date: 2026-12-26
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import text

revision = "0055_any_report_topic"
down_revision = "0054_memory_leftovers"
branch_labels = None
depends_on = None


def _length(characters: int) -> None:
    conn = op.get_bind()
    for table in ("topic_watches", "topic_reports"):
        # Altering a column that already fits would still wait for a running backup.
        current = conn.execute(text(
            "SELECT atttypmod - 4 FROM pg_attribute"
            " WHERE attrelid = to_regclass(:table) AND attname = 'topic'"), {"table": table}).scalar_one()
        if current != characters:
            op.execute(f"ALTER TABLE {table} ALTER COLUMN topic TYPE VARCHAR({characters})")


def upgrade() -> None:
    _length(60)


def downgrade() -> None:
    # Refused by the database while a longer topic is kept.
    _length(16)
