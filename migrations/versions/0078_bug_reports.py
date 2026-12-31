"""Bug reports collected for review, and the bugs they are about (TASK-4919).

``bugs`` is one row per bug; ``bug_reports`` one per report, with the text as it was sent.
Both stay empty on an install that doesn't collect reports.

Revision ID: 0078_bug_reports
Revises: 0077_no_tools_recorded
Create Date: 2026-12-30
"""

from __future__ import annotations

from alembic import op

revision = "0078_bug_reports"
down_revision = "0077_no_tools_recorded"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE IF NOT EXISTS bugs (
            id varchar(32) PRIMARY KEY,
            title text NOT NULL,
            state varchar(16) NOT NULL DEFAULT 'new'
                CHECK (state IN ('new', 'reproduced', 'planned', 'fixed', 'closed')),
            fixed_in varchar(40),
            note text,
            task_ref varchar(32),
            junk_at timestamptz,
            junk_by varchar(16) CHECK (junk_by IN ('model', 'person')),
            created_at timestamptz NOT NULL DEFAULT now()
        )
    """)
    op.execute("""
        CREATE TABLE IF NOT EXISTS bug_reports (
            receipt varchar(32) PRIMARY KEY,
            bug_id varchar(32) NOT NULL REFERENCES bugs (id) ON DELETE CASCADE,
            sender varchar(64) NOT NULL,
            version varchar(40) NOT NULL DEFAULT '',
            sent_at timestamptz NOT NULL,
            collected_at timestamptz NOT NULL DEFAULT now(),
            body text NOT NULL,
            tries smallint NOT NULL DEFAULT 0,
            sorted_at timestamptz,
            told_state varchar(16) NOT NULL DEFAULT 'new',
            told_fixed_in varchar(40)
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS ix_bug_reports_bug ON bug_reports (bug_id, sent_at)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS bug_reports")
    op.execute("DROP TABLE IF EXISTS bugs")
