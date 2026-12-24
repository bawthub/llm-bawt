"""People's and bots' profiles, what was learned about them, and runtime settings.

Takes these tables over from the runtime bootstrap (TASK-3977). A fresh
database gets them complete. On an existing one only what is missing is added,
so a database the previous release ran on needs no DDL. Profile tables from
early releases have dates without a time zone; those columns stay as they are.

Revision ID: 0026_profiles
Revises: 0025_media
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0026_profiles"
down_revision = "0025_media"
branch_labels = None
depends_on = None

TABLES = {
    "entity_profiles": """
        CREATE TABLE entity_profiles (
            id SERIAL PRIMARY KEY,
            entity_type entitytype NOT NULL,
            entity_id VARCHAR(100) NOT NULL,
            email VARCHAR(255),
            is_service BOOLEAN NOT NULL DEFAULT false,
            display_name VARCHAR(100),
            description VARCHAR(500),
            color VARCHAR(64),
            avatar VARCHAR(512),
            avatar_render TEXT,
            summary TEXT,
            summary_updated_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL
        )
    """,
    "entity_profile_attributes": """
        CREATE TABLE entity_profile_attributes (
            id SERIAL PRIMARY KEY,
            entity_type entitytype NOT NULL,
            entity_id VARCHAR(100) NOT NULL,
            category VARCHAR(50) NOT NULL,
            key VARCHAR(100) NOT NULL,
            value JSON,
            confidence DOUBLE PRECISION NOT NULL,
            source VARCHAR(50),
            source_message_id VARCHAR(100),
            status VARCHAR(16) NOT NULL DEFAULT 'live',
            retire_reason TEXT,
            owner_bot_id VARCHAR(100),
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL
        )
    """,
    "runtime_settings": """
        CREATE TABLE runtime_settings (
            id SERIAL PRIMARY KEY,
            scope_type VARCHAR(16) NOT NULL,
            scope_id VARCHAR(128) NOT NULL,
            key VARCHAR(128) NOT NULL,
            value_json TEXT NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL
        )
    """,
}

# Columns that came after each table's first release.
ADDED_COLUMNS = {
    "entity_profiles": {
        "email": "VARCHAR(255)",
        "summary_updated_at": "TIMESTAMPTZ",
        "color": "VARCHAR(64)",
        "avatar": "VARCHAR(512)",
        "avatar_render": "TEXT",
        "is_service": "BOOLEAN NOT NULL DEFAULT false",
    },
    "entity_profile_attributes": {
        "status": "VARCHAR(16) NOT NULL DEFAULT 'live'",
        "retire_reason": "TEXT",
        "owner_bot_id": "VARCHAR(100)",
    },
}

INDEXES = {
    "idx_entity_profile_unique": "UNIQUE INDEX {} ON entity_profiles (entity_type, entity_id)",
    "idx_entity_profiles_email": "INDEX {} ON entity_profiles (email) WHERE email IS NOT NULL",
    "idx_entity_profile_attr_entity": "INDEX {} ON entity_profile_attributes (entity_type, entity_id, category)",
    "idx_runtime_settings_scope_key": "UNIQUE INDEX {} ON runtime_settings (scope_type, scope_id, key)",
    **{f"ix_{table}_{column}": f"INDEX {{}} ON {table} ({column})"
       for table, columns in {
           "entity_profiles": ("entity_type", "entity_id", "email"),
           "entity_profile_attributes": ("entity_type", "entity_id", "category", "key", "owner_bot_id"),
           "runtime_settings": ("scope_type", "scope_id", "key"),
       }.items() for column in columns},
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0026_profiles inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    if conn.execute(text("SELECT to_regtype('entitytype')")).scalar_one() is None:
        conn.execute(text("CREATE TYPE entitytype AS ENUM ('USER', 'BOT')"))
    created = ensure_relations(conn, TABLES)
    for table, columns in ADDED_COLUMNS.items():
        if table not in created:
            ensure_columns(conn, table, {name: (sql_type, None) for name, sql_type in columns.items()})
    ensure_relations(conn, {name: "CREATE " + target.format(name) for name, target in INDEXES.items()})
    # Scheduled actions are shown as written by "System", which is not a bot
    # anyone can run. An existing row keeps whatever name it was given.
    conn.execute(text("""
        INSERT INTO entity_profiles
            (entity_type, entity_id, display_name, description, created_at, updated_at)
        VALUES ('BOT', 'system', 'System', 'Scheduled system actions', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
        ON CONFLICT (entity_type, entity_id) DO NOTHING
    """))


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
