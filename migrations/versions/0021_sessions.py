"""Sessions and the new-session event outbox.

Takes both tables over from the runtime bootstrap (TASK-3977). A fresh database
gets them complete. On an existing one only what is missing is added, so a
database the previous release ran on needs no DDL.

Revision ID: 0021_sessions
Revises: 0020_turn_logs
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0021_sessions"
down_revision = "0020_turn_logs"
branch_labels = None
depends_on = None

TABLES = {
    "sessions": """
        CREATE TABLE sessions (
            id VARCHAR(36) PRIMARY KEY,
            bot_id VARCHAR(64) NOT NULL,
            user_id VARCHAR(64),
            started_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            ended_at TIMESTAMP,
            archived_at TIMESTAMP,
            status VARCHAR(16) NOT NULL DEFAULT 'active',
            session_metadata JSONB,
            is_private BOOLEAN NOT NULL DEFAULT FALSE
        )
    """,
    "new_session_event_outbox": """
        CREATE TABLE new_session_event_outbox (
            delivery_id VARCHAR(96) PRIMARY KEY,
            bot_id VARCHAR(128) NOT NULL,
            user_id VARCHAR(128) NOT NULL,
            new_session_id VARCHAR(36) NOT NULL,
            payload_json JSONB NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            published_at TIMESTAMPTZ
        )
    """,
}

ADDED_COLUMNS = {
    "sessions": {
        "user_id": "VARCHAR(64)",
        "archived_at": "TIMESTAMP",
        "is_private": "BOOLEAN NOT NULL DEFAULT FALSE",
    },
}

ONE_ACTIVE_INDEX = "idx_sessions_one_active_per_bot_user"
ONE_ACTIVE_DEFINITION = (  # as PostgreSQL prints it; anything else is rebuilt
    f"CREATE UNIQUE INDEX {ONE_ACTIVE_INDEX} ON public.sessions USING btree (bot_id, user_id)"
    " NULLS NOT DISTINCT WHERE ((status)::text = 'active'::text)")
INDEXES = {
    "idx_sessions_bot_started": "sessions (bot_id, started_at)",
    "idx_sessions_status": "sessions (status)",
    "idx_sessions_bot_user_active": "sessions (bot_id, user_id, status, started_at)",
    "ix_new_session_event_outbox_pending": "new_session_event_outbox (created_at) WHERE published_at IS NULL",
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0021_sessions inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    created = ensure_relations(conn, TABLES)
    if "sessions" not in created:
        for table, columns in ADDED_COLUMNS.items():
            ensure_columns(conn, table, {name: (sql_type, None) for name, sql_type in columns.items()})
        _settle_old_sessions(conn)
    ensure_relations(conn, {
        **{name: f"CREATE INDEX {name} ON {target}" for name, target in INDEXES.items()},
        ONE_ACTIVE_INDEX: (
            f"CREATE UNIQUE INDEX {ONE_ACTIVE_INDEX} ON sessions (bot_id, user_id)"
            " NULLS NOT DISTINCT WHERE status = 'active'"),
    })


def _settle_old_sessions(conn) -> None:
    conn.execute(text(
        "UPDATE sessions SET status = 'archived', archived_at = COALESCE(archived_at, ended_at)"
        " WHERE status = 'completed'"))
    conn.execute(text(
        "UPDATE sessions SET archived_at = ended_at"
        " WHERE status = 'archived' AND archived_at IS NULL AND ended_at IS NOT NULL"))
    usable = conn.execute(text(
        "SELECT indisvalid AND indisready AND pg_get_indexdef(indexrelid) = :definition"
        " FROM pg_index WHERE indexrelid = to_regclass(:name)"),
        {"name": ONE_ACTIVE_INDEX, "definition": ONE_ACTIVE_DEFINITION}).scalar_one_or_none()
    if not usable:
        conn.execute(text(f"DROP INDEX IF EXISTS {ONE_ACTIVE_INDEX}"))  # a failed or older build
        # Before this index a race could leave a person two active sessions with
        # one bot. The newest stays active; the rest are archived, not removed.
        conn.execute(text(
            "UPDATE sessions old SET status = 'archived',"
            " ended_at = COALESCE(ended_at, CURRENT_TIMESTAMP),"
            " archived_at = COALESCE(archived_at, CURRENT_TIMESTAMP)"
            " WHERE status = 'active' AND EXISTS (SELECT 1 FROM sessions newer"
            " WHERE newer.status = 'active' AND newer.bot_id = old.bot_id"
            " AND newer.user_id IS NOT DISTINCT FROM old.user_id"
            " AND (newer.started_at, newer.id) > (old.started_at, old.id))"))


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
