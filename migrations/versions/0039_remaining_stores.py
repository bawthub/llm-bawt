"""Chain checks, commit receipts, bot admin calls, skills, MCP servers, install mail and the vault import.

The last tables the runtime bootstrap created (TASK-3977). A fresh database
gets them complete. On an existing one only what is missing is added.

Revision ID: 0039_remaining_stores
Revises: 0038_api_balances
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0039_remaining_stores"
down_revision = "0038_api_balances"
branch_labels = None
depends_on = None

SKILL_SCOPE_CHECK = (
    "scope_type IN ('bot', 'tag', 'global') AND (scope_type <> 'global' OR scope_id = '*')")

TABLES = {
    "task_chain_checks": """
        CREATE TABLE task_chain_checks (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            turn_id VARCHAR(160) NOT NULL UNIQUE,
            bot_id VARCHAR(128) NOT NULL,
            task_ref VARCHAR(128),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            processed_at TIMESTAMPTZ
        )
    """,
    "task_chain_breaks": """
        CREATE TABLE task_chain_breaks (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            task_ref VARCHAR(128) NOT NULL,
            bot_id VARCHAR(128) NOT NULL,
            state VARCHAR(16) NOT NULL CHECK (state IN ('notified', 'escalated', 'resolved')),
            missing TEXT,
            owner_delivery_id VARCHAR(96),
            escalated_to VARCHAR(128),
            escalation_delivery_id VARCHAR(96),
            opened_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            escalated_at TIMESTAMPTZ,
            resolved_at TIMESTAMPTZ,
            resolution TEXT
        )
    """,
    "task_chain_events": """
        CREATE TABLE task_chain_events (
            id VARCHAR(160) PRIMARY KEY,
            kind VARCHAR(16) NOT NULL CHECK (kind IN ('epoch', 'release', 'restart')),
            note TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            processed_at TIMESTAMPTZ
        )
    """,
    "commit_authoring_turns": """
        CREATE TABLE commit_authoring_turns (
            repo_key VARCHAR(128) NOT NULL,
            commit_sha VARCHAR(64) NOT NULL,
            turn_id VARCHAR(128) NOT NULL,
            bot_id VARCHAR(128) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            PRIMARY KEY (repo_key, commit_sha)
        )
    """,
    "bot_admin_calls": """
        CREATE TABLE bot_admin_calls (
            id VARCHAR PRIMARY KEY,
            bot_id VARCHAR NOT NULL,
            user_id VARCHAR NOT NULL,
            turn_id VARCHAR NOT NULL,
            method VARCHAR NOT NULL,
            path VARCHAR NOT NULL,
            created_at TIMESTAMPTZ NOT NULL
        )
    """,
    "skill_assignments": f"""
        CREATE TABLE skill_assignments (
            scope_type TEXT NOT NULL CONSTRAINT skill_assignments_scope_vocab CHECK ({SKILL_SCOPE_CHECK}),
            scope_id TEXT NOT NULL,
            skill_ref TEXT NOT NULL,
            mode TEXT NOT NULL CONSTRAINT skill_assignments_mode_vocab
                CHECK (mode IN ('enable', 'disable', 'inject', 'available', 'off', 'injected')),
            position INTEGER NOT NULL DEFAULT 0 CHECK (position >= 0),
            updated_by TEXT,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (scope_type, scope_id, skill_ref)
        )
    """,
    "skill_sources": """
        CREATE TABLE skill_sources (
            id TEXT PRIMARY KEY,
            label TEXT NOT NULL,
            kind TEXT NOT NULL CHECK (kind IN ('git', 'archive')),
            url TEXT NOT NULL,
            ref TEXT,
            subdir TEXT NOT NULL DEFAULT '',
            credential TEXT NOT NULL DEFAULT 'none' CHECK (credential IN ('none', 'github')),
            priority INTEGER NOT NULL DEFAULT 100,
            builtin BOOLEAN NOT NULL DEFAULT false,
            active_revision TEXT,
            active_skills JSONB NOT NULL DEFAULT '{}'::jsonb,
            previous_revision TEXT,
            previous_skills JSONB,
            latest_revision TEXT,
            last_checked_at TIMESTAMPTZ,
            last_error TEXT,
            updated_by TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """,
    "mcp_servers": """
        CREATE TABLE mcp_servers (
            slug TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            url TEXT NOT NULL,
            transport TEXT NOT NULL CHECK (transport IN ('streamable_http', 'sse')),
            auth_kind TEXT NOT NULL CHECK (auth_kind IN ('oauth', 'bearer', 'none')),
            enabled BOOLEAN NOT NULL DEFAULT true,
            generation TEXT NOT NULL,
            updated_by TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """,
    "mcp_server_grants": """
        CREATE TABLE mcp_server_grants (
            server_slug TEXT NOT NULL REFERENCES mcp_servers(slug) ON DELETE CASCADE,
            scope_type TEXT NOT NULL CHECK (scope_type IN ('bot', 'tag')),
            scope_id TEXT NOT NULL,
            updated_by TEXT,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (server_slug, scope_type, scope_id)
        )
    """,
    "remote_installs": """
        CREATE TABLE remote_installs (
            install_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            is_self BOOLEAN NOT NULL DEFAULT false,
            connection_slug TEXT,
            last_seen TIMESTAMPTZ NOT NULL DEFAULT now(),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            account TEXT
        )
    """,
    "remote_outbox": """
        CREATE TABLE remote_outbox (
            id TEXT PRIMARY KEY,
            to_install_id TEXT NOT NULL,
            envelope JSONB NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            delivered_at TIMESTAMPTZ
        )
    """,
    "vault_import_ledger": """
        CREATE TABLE vault_import_ledger (
            name VARCHAR(128) PRIMARY KEY,
            vault_updated_at TIMESTAMPTZ,
            source_sha256 VARCHAR(64) NOT NULL,
            destination VARCHAR(128),
            outcome VARCHAR(32) NOT NULL,
            detail_code VARCHAR(64),
            at TIMESTAMPTZ NOT NULL
        )
    """,
}

# Columns that came after each table's first release, with the default they keep.
ADDED_COLUMNS = {"remote_installs": {"account": ("TEXT", None)}}

INDEXES = {
    "ix_task_chain_checks_due":
        "CREATE INDEX ix_task_chain_checks_due ON task_chain_checks (id) WHERE processed_at IS NULL",
    # At most one open break per card.
    "ux_task_chain_breaks_open":
        "CREATE UNIQUE INDEX ux_task_chain_breaks_open ON task_chain_breaks (task_ref) WHERE state <> 'resolved'",
    "ix_commit_authoring_turns_commit_sha":
        "CREATE INDEX ix_commit_authoring_turns_commit_sha ON commit_authoring_turns (commit_sha)",
    "ix_bot_admin_calls_bot_id": "CREATE INDEX ix_bot_admin_calls_bot_id ON bot_admin_calls (bot_id)",
    "ix_bot_admin_calls_created_at":
        "CREATE INDEX ix_bot_admin_calls_created_at ON bot_admin_calls (created_at)",
    "remote_installs_self": "CREATE UNIQUE INDEX remote_installs_self ON remote_installs (is_self) WHERE is_self",
    "remote_outbox_pending":
        "CREATE INDEX remote_outbox_pending ON remote_outbox (to_install_id, created_at) WHERE delivered_at IS NULL",
}


def widen_skill_scope(conn) -> None:
    """Allow the all-bots scope on a table from before it existed."""
    if not conn.exec_driver_sql(
            "SELECT count(*) FROM pg_constraint WHERE conrelid = 'skill_assignments'::regclass"
            " AND conname = 'skill_assignments_scope_vocab'").scalar_one():
        conn.exec_driver_sql(
            "ALTER TABLE skill_assignments DROP CONSTRAINT IF EXISTS skill_assignments_scope_type_check,"
            f" ADD CONSTRAINT skill_assignments_scope_vocab CHECK ({SKILL_SCOPE_CHECK})")


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0039_remaining_stores inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_relations(conn, TABLES)
    for table, columns in ADDED_COLUMNS.items():
        ensure_columns(conn, table, columns)
    ensure_relations(conn, INDEXES)
    widen_skill_scope(conn)
    # Releases and restarts that finished before this time never wake a card.
    conn.exec_driver_sql(
        "INSERT INTO task_chain_events (id, kind, note, processed_at)"
        " VALUES ('*epoch*', 'epoch', 'chain check first run', now()) ON CONFLICT DO NOTHING")


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
