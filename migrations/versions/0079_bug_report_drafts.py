"""Bug reports this install's bots wrote for a person to send or refuse (TASK-4919).

Revision ID: 0079_bug_report_drafts
Revises: 0078_bug_reports
Create Date: 2026-12-30
"""

from __future__ import annotations

from alembic import op

revision = "0079_bug_report_drafts"
down_revision = "0078_bug_reports"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE IF NOT EXISTS bug_report_drafts (
            receipt varchar(32) PRIMARY KEY,
            user_id varchar(255) NOT NULL,
            bot_id varchar(255) NOT NULL,
            title text NOT NULL,
            asked text NOT NULL DEFAULT '',
            happened text NOT NULL,
            expected text NOT NULL DEFAULT '',
            error text NOT NULL DEFAULT '',
            state varchar(16) NOT NULL DEFAULT 'draft' CHECK (state IN ('draft', 'declined', 'unsure', 'sent')),
            sent_body text,
            attempt integer NOT NULL DEFAULT 0,
            tried_at timestamptz,
            sent_at timestamptz,
            checked_at timestamptz,
            known_state varchar(16),
            fixed_in varchar(40),
            created_at timestamptz NOT NULL DEFAULT now()
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS ix_bug_report_drafts_user ON bug_report_drafts (user_id, created_at)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS bug_report_drafts")
