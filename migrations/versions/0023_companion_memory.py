"""Companion moments, their read cursors and digests.

Takes the tables over from the runtime bootstrap (TASK-3977). A fresh database
gets them complete. On an existing one only what is missing is added, so a
database that already has the current tables needs no DDL.

Revision ID: 0023_companion_memory
Revises: 0022_messages
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0023_companion_memory"
down_revision = "0022_messages"
branch_labels = None
depends_on = None

TABLES = {
    "companion_person_digests": """
        CREATE TABLE companion_person_digests (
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
    """,
    "companion_moments": """
        CREATE TABLE companion_moments (
            bot_id VARCHAR(64) NOT NULL,
            id VARCHAR(36) NOT NULL,
            user_id VARCHAR(100),
            what TEXT NOT NULL,
            kind VARCHAR(16) NOT NULL,
            when_happened DATE,
            told_at TIMESTAMP NOT NULL,
            significance SMALLINT NOT NULL,
            valence REAL NOT NULL DEFAULT 0,
            arousal REAL NOT NULL DEFAULT 0.5,
            sensitivity VARCHAR(8) NOT NULL DEFAULT 'normal',
            follow_up_after DATE,
            last_mentioned_at TIMESTAMP,
            mention_count INTEGER NOT NULL DEFAULT 0,
            status VARCHAR(8) NOT NULL DEFAULT 'active',
            source_summary_id VARCHAR(36),
            source_message_ids JSONB,
            origin VARCHAR(8) NOT NULL DEFAULT 'summary',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (bot_id, id)
        )
    """,
    "companion_moment_cursors": """
        CREATE TABLE companion_moment_cursors (
            bot_id VARCHAR(64) PRIMARY KEY,
            through_ts DOUBLE PRECISION NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """,
}

ADDED_COLUMNS = {
    "companion_moments": {
        "origin": "VARCHAR(8) NOT NULL DEFAULT 'summary'",
        "user_id": "VARCHAR(100)",
    },
}

INDEXES = {
    "idx_companion_moments_bot_status": "companion_moments (bot_id, status, significance)",
}

# How a bot's slug is spelled in messages.bot_id.
_STORED_BOT = "COALESCE(NULLIF(regexp_replace(lower(c.bot_id), '[^a-z0-9_]', '', 'g'), ''), 'default')"

# Who wrote a user message: its author, or for older rows the session's person.
_PERSON = "lower(COALESCE(CASE WHEN m.author_entity_type = 'user' THEN m.author_entity_id END, s.user_id))"


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0023_companion_memory inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    _settle_old_digests(conn)
    created = ensure_relations(conn, TABLES)
    for table, columns in ADDED_COLUMNS.items():
        if table in created:
            continue
        added = ensure_columns(conn, table, {name: (sql_type, None) for name, sql_type in columns.items()})
        if any(" user_id " in ddl for ddl in added):
            assign_people(conn)
    ensure_relations(conn, {name: f"CREATE INDEX {name} ON {target}" for name, target in INDEXES.items()})


def _settle_old_digests(conn) -> None:
    """Move per-person digests to their own table; drop the ones that mixed people.

    v0.1.222 writes ``companion_digests`` without a person, so the per-person
    table can't keep that name: after a rollback its writes would fail. That
    release creates the table again when it starts and rebuilds the digests
    from the summaries.
    """
    if conn.execute(text("SELECT to_regclass('companion_digests')")).scalar_one() is None:
        return
    per_person = conn.execute(text("""
        SELECT 1 FROM pg_attribute WHERE attrelid = to_regclass('companion_digests')
          AND attname = 'user_id' AND NOT attisdropped
    """)).first()
    if per_person:  # built by an unreleased version
        conn.execute(text("ALTER TABLE companion_digests RENAME TO companion_person_digests"))
        conn.execute(text("ALTER TABLE companion_person_digests"
                          " RENAME CONSTRAINT companion_digests_pkey TO companion_person_digests_pkey"))
    else:
        conn.execute(text("DROP TABLE companion_digests"))


def assign_people(conn) -> None:
    """Give moments kept before ``user_id`` to the person talking when they were told.

    One whose person can't be found stays NULL: no conversation recalls it,
    and the Memories panel still lists it.
    """
    conn.execute(text(f"""
        UPDATE companion_moments c SET user_id = (
            SELECT {_PERSON}
            FROM messages m LEFT JOIN sessions s ON s.id = m.session_id
            WHERE m.bot_id = {_STORED_BOT} AND m.role = 'user'
              AND COALESCE(m.author_entity_type, '') <> 'bot'
              AND m.timestamp <= EXTRACT(EPOCH FROM c.told_at AT TIME ZONE 'UTC') + 1
            ORDER BY m.timestamp DESC LIMIT 1)
        WHERE c.user_id IS NULL AND NOT EXISTS (
            -- a window that mixed two people belongs to neither
            SELECT 1 FROM messages m LEFT JOIN sessions s ON s.id = m.session_id
            WHERE m.bot_id = {_STORED_BOT} AND m.role = 'user'
              AND COALESCE(m.author_entity_type, '') <> 'bot'
              AND m.id IN (SELECT jsonb_array_elements_text(
                  CASE WHEN jsonb_typeof(c.source_message_ids) = 'array'
                       THEN c.source_message_ids ELSE '[]'::jsonb END))
            HAVING count(DISTINCT {_PERSON}) > 1)
    """))


def downgrade() -> None:
    # Preserve all rows.
    pass
