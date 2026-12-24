"""First run: computer access, and one topic report per user (TASK-4073).

``computer_access`` holds one row on a new install and none on an older one,
where nothing changes. A report is its own entry and stays out of ``messages``
until it is written, so a failed or empty morning never reads as a reply.

Revision ID: 0042_first_run
Revises: 0041_reminder_for_user
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import ensure_relations

revision = "0042_first_run"
down_revision = "0041_reminder_for_user"
branch_labels = None
depends_on = None

TABLES = {
    "computer_access": """
        CREATE TABLE computer_access (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            allowed BOOLEAN NOT NULL,
            changed_by VARCHAR(100) NOT NULL,
            changed_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """,
    "topic_watches": """
        CREATE TABLE topic_watches (
            id VARCHAR(36) PRIMARY KEY,
            bot_id VARCHAR(64) NOT NULL,
            user_id VARCHAR(100) NOT NULL,
            topic VARCHAR(16) NOT NULL,
            state VARCHAR(8) NOT NULL DEFAULT 'on' CHECK (state IN ('on', 'paused', 'stopped')),
            cadence VARCHAR(8) NOT NULL DEFAULT 'daily' CHECK (cadence IN ('daily', 'weekly')),
            local_time VARCHAR(5) NOT NULL,
            timezone VARCHAR(64) NOT NULL,
            -- When the next report starts; NULL while paused or stopped.
            due_at TIMESTAMPTZ,
            -- A run holds the watch until then, so a crashed run is taken over.
            claimed_until TIMESTAMPTZ,
            -- Set when the user turns the offer down; it is never made again.
            phone_declined_at TIMESTAMPTZ,
            weekly_offered_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (bot_id, user_id)
        )
    """,
    "topic_reports": """
        CREATE TABLE topic_reports (
            id VARCHAR(36) PRIMARY KEY,
            watch_id VARCHAR(36) NOT NULL REFERENCES topic_watches (id) ON DELETE CASCADE,
            topic VARCHAR(16) NOT NULL,
            -- The scheduled time this report answers; one report per slot.
            slot TIMESTAMPTZ NOT NULL,
            status VARCHAR(12) NOT NULL
                CHECK (status IN ('collecting', 'writing', 'written', 'headlines', 'nothing_new', 'no_sources')),
            items JSONB NOT NULL DEFAULT '[]'::jsonb,
            -- Names of the sources that didn't answer.
            missing JSONB NOT NULL DEFAULT '[]'::jsonb,
            message_id VARCHAR(96),
            opened_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (watch_id, slot)
        )
    """,
    "topic_stories": """
        CREATE TABLE topic_stories (
            watch_id VARCHAR(36) NOT NULL REFERENCES topic_watches (id) ON DELETE CASCADE,
            story_key VARCHAR(64) NOT NULL,
            report_id VARCHAR(36) NOT NULL REFERENCES topic_reports (id) ON DELETE CASCADE,
            title TEXT NOT NULL,
            seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (watch_id, story_key)
        )
    """,
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0042_first_run inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    if conn.execute(text("SELECT 1 FROM pg_enum WHERE enumtypid = 'jobtype'::regtype"
                         " AND enumlabel = 'TOPIC_REPORTS'")).first() is None:
        conn.execute(text("ALTER TYPE jobtype ADD VALUE 'TOPIC_REPORTS'"))
    ensure_relations(conn, TABLES)


def downgrade() -> None:
    # Preserve all rows.
    pass
