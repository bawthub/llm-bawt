"""Keep the stories a report had no room for (TASK-4435).

``unshown`` holds what a later quiet report needs to show one. It is NULL for a
story that was told or that repeats another, and for every story from before.

Revision ID: 0057_unshown_stories
Revises: 0056_open_tools_index
Create Date: 2026-12-26
"""

from __future__ import annotations

from alembic import op

revision = "0057_unshown_stories"
down_revision = "0056_open_tools_index"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE topic_stories ADD COLUMN IF NOT EXISTS unshown JSONB")


def downgrade() -> None:
    op.execute("ALTER TABLE topic_stories DROP COLUMN IF EXISTS unshown")
