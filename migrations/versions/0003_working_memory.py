"""Working memory family: tables, columns and indexes.

Owns working_memory_namespaces, working_memory_items, working_memory_changes,
working_memory_task_suppressions and working_memory_task_purge_audit. A fresh
database gets them complete. On an existing one only what is missing is added;
no row changes.

Online only: it inspects the live catalog, so --sql cannot render it.

Revision ID: 0003_working_memory
Revises: 0002_ops_store
Create Date: 2026-11-19
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0003_working_memory"
down_revision = "0002_ops_store"
branch_labels = None
depends_on = None

TABLES = {
    "working_memory_namespaces": """
        CREATE TABLE working_memory_namespaces (
            bot_id VARCHAR(128) NOT NULL,
            user_id VARCHAR(128) NOT NULL,
            version BIGINT NOT NULL DEFAULT 0,
            PRIMARY KEY (bot_id, user_id)
        )
    """,
    "working_memory_items": """
        CREATE TABLE working_memory_items (
            id UUID PRIMARY KEY,
            bot_id VARCHAR(128) NOT NULL,
            user_id VARCHAR(128) NOT NULL,
            kind VARCHAR(32) NOT NULL CHECK (kind IN ('personal', 'initiative_link')),
            initiative_task_id VARCHAR(128),
            objective TEXT NOT NULL,
            status VARCHAR(16) NOT NULL
                CHECK (status IN ('planned', 'active', 'blocked', 'done', 'cancelled')),
            next_action TEXT,
            blockers JSONB NOT NULL DEFAULT '[]'::jsonb,
            checkpoint TEXT,
            priority INTEGER,
            refs JSONB NOT NULL DEFAULT '[]'::jsonb,
            revision INTEGER NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            archived_at TIMESTAMPTZ,
            removed_at TIMESTAMPTZ,
            CHECK ((kind = 'initiative_link') = (initiative_task_id IS NOT NULL)),
            CHECK ((status IN ('done', 'cancelled')) = (archived_at IS NOT NULL))
        )
    """,
    "working_memory_task_suppressions": """
        CREATE TABLE working_memory_task_suppressions (
            bot_id VARCHAR(128) NOT NULL,
            user_id VARCHAR(128) NOT NULL,
            task_digest CHAR(64) NOT NULL,
            key_version SMALLINT NOT NULL DEFAULT 1,
            key_check CHAR(64),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (bot_id, user_id, key_version, task_digest)
        )
    """,
    "working_memory_task_purge_audit": """
        CREATE TABLE working_memory_task_purge_audit (
            item_id UUID PRIMARY KEY,
            task_digest CHAR(64),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """,
    "working_memory_changes": """
        CREATE TABLE working_memory_changes (
            seq BIGSERIAL PRIMARY KEY,
            bot_id VARCHAR(128) NOT NULL,
            user_id VARCHAR(128) NOT NULL,
            ns_version BIGINT NOT NULL,
            item_id UUID NOT NULL,
            revision INTEGER NOT NULL,
            kind VARCHAR(16) NOT NULL
                CHECK (kind IN ('create', 'update', 'archive', 'removed', 'purged')),
            actor_kind VARCHAR(8) NOT NULL CHECK (actor_kind IN ('bot', 'user')),
            actor_id VARCHAR(128) NOT NULL,
            session_id VARCHAR(64),
            turn_id VARCHAR(128),
            idempotency_key UUID,
            create_fingerprint CHAR(64),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CHECK (kind = 'create' OR (idempotency_key IS NULL AND create_fingerprint IS NULL))
        )
    """,
}

# Columns that came after each table's first release.
ADDED_COLUMNS = {
    "working_memory_items": {
        "canonical_task_id": ("VARCHAR(128)", None),
        "task_short_id": ("VARCHAR(64)", None),
        "task_title": ("VARCHAR(160)", None),
        "task_status": ("VARCHAR(32)", None),
    },
    "working_memory_task_suppressions": {"key_check": ("CHAR(64)", None)},
}

INDEXES = {
    "ix_working_memory_items_namespace": "INDEX {} ON working_memory_items (bot_id, user_id)",
    "ix_working_memory_changes_ns_version": "INDEX {} ON working_memory_changes (bot_id, user_id, ns_version)",
    "ix_working_memory_changes_item": "INDEX {} ON working_memory_changes (item_id)",
    "ux_working_memory_changes_create_key":
        "UNIQUE INDEX {} ON working_memory_changes (bot_id, user_id, idempotency_key) WHERE kind = 'create'",
    "ux_working_memory_live_task_links":
        "UNIQUE INDEX {} ON working_memory_items (bot_id, user_id, canonical_task_id)"
        " WHERE kind = 'initiative_link' AND canonical_task_id IS NOT NULL"
        " AND removed_at IS NULL AND status IN ('planned', 'active', 'blocked')",
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0003_working_memory inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_relations(conn, TABLES)
    for table, columns in ADDED_COLUMNS.items():
        ensure_columns(conn, table, columns)
    ensure_relations(conn, {name: "CREATE " + target.format(name) for name, target in INDEXES.items()})


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
