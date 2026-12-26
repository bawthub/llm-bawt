"""Undo what 0053 and 0054 did before they shipped (TASK-4441).

Their first form raised the ops schema version to 2 and dropped
``companion_person_digests``; v0.1.225 can't go back to a database like that.
Only an install that ran unreleased source has one, and elsewhere this changes
nothing. The other three tables they dropped are not needed by v0.1.225.

Revision ID: 0058_going_back
Revises: 0057_unshown_stories
Create Date: 2026-12-26
"""

from __future__ import annotations

from alembic import op

revision = "0058_going_back"
down_revision = "0057_unshown_stories"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("UPDATE schema_contracts SET version = 1 WHERE name = 'ops' AND version = 2")
    op.execute("""
        CREATE TABLE IF NOT EXISTS companion_person_digests (
            bot_id VARCHAR(64) NOT NULL,
            user_id VARCHAR(100) NOT NULL,
            period VARCHAR(8) NOT NULL,
            period_start DATE NOT NULL,
            content TEXT NOT NULL,
            source_hash VARCHAR(64) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (bot_id, user_id, period, period_start)
        )
    """)


def downgrade() -> None:
    pass
