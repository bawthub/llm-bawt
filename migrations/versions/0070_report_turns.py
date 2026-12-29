"""A report is a turn of the bot that made it (TASK-4786).

``delivery_id`` is the request the app sent and ``turn_id`` the turn that answered it, so what a
report cost is read from that turn's own record. ``sources`` is what each source did, ``gathered``
the stories the bot was given and whether the sources answered. A turn that failed leaves the report
``failed``. A report is held by its own row now, so a watch needs no claim.

Revision ID: 0070_report_turns
Revises: 0069_lines_not_by_the_bot
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import text

revision = "0070_report_turns"
down_revision = "0069_lines_not_by_the_bot"
branch_labels = None
depends_on = None

_STATUSES = "'collecting', 'writing', 'written', 'headlines', 'nothing_new', 'no_sources'"


def _current(bind) -> bool:
    """Whether this ran here before. A replay may not wait for a lock a running backup holds."""
    return bool(bind.execute(text(
        "SELECT 1 FROM pg_constraint WHERE conrelid = to_regclass('topic_reports')"
        " AND conname = 'topic_reports_status_check' AND pg_get_constraintdef(oid) LIKE '%failed%'")).first())


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0070_report_turns inspects the live catalog; run it online, not with --sql")
    if _current(op.get_bind()):
        return
    op.execute("""
        ALTER TABLE topic_reports
            ADD COLUMN attempt integer NOT NULL DEFAULT 1,
            ADD COLUMN delivery_id varchar(96),
            ADD COLUMN turn_id varchar(128),
            ADD COLUMN sources jsonb NOT NULL DEFAULT '[]'::jsonb,
            ADD COLUMN gathered jsonb NOT NULL DEFAULT '{}'::jsonb,
            DROP CONSTRAINT IF EXISTS topic_reports_status_check
    """)
    # A report the app was still writing when it was updated.
    op.execute("UPDATE topic_reports SET status = 'failed' WHERE status IN ('collecting', 'writing')")
    op.execute(f"ALTER TABLE topic_reports ADD CONSTRAINT topic_reports_status_check"
               f" CHECK (status IN ({_STATUSES}, 'failed'))")
    op.execute("ALTER TABLE topic_watches DROP COLUMN claimed_until")


def downgrade() -> None:
    op.execute("ALTER TABLE topic_watches ADD COLUMN IF NOT EXISTS claimed_until timestamptz")
    op.execute("UPDATE topic_reports SET status = 'no_sources' WHERE status = 'failed'")
    op.execute("ALTER TABLE topic_reports DROP CONSTRAINT IF EXISTS topic_reports_status_check")
    op.execute(f"ALTER TABLE topic_reports ADD CONSTRAINT topic_reports_status_check CHECK (status IN ({_STATUSES}))")
    for column in ("gathered", "sources", "turn_id", "delivery_id", "attempt"):
        op.execute(f"ALTER TABLE topic_reports DROP COLUMN IF EXISTS {column}")
