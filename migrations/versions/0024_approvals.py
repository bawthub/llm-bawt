"""Approval rules, their history, requests, the decision log and approver notices.

Takes these tables over from the runtime bootstrap (TASK-3977). A fresh
database gets them complete. On an existing one only what is missing is added,
so a database the previous release ran on needs no DDL.

Revision ID: 0024_approvals
Revises: 0023_companion_memory
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0024_approvals"
down_revision = "0023_companion_memory"
branch_labels = None
depends_on = None

TABLES = {
    "tool_approval_policies": """
        CREATE TABLE tool_approval_policies (
            id VARCHAR(64) PRIMARY KEY,
            enabled BOOLEAN NOT NULL,
            backend_scope VARCHAR(64) NOT NULL,
            tool_name VARCHAR(128) NOT NULL,
            matcher_type VARCHAR(16) NOT NULL,
            pattern TEXT NOT NULL,
            field VARCHAR(128) NOT NULL,
            action VARCHAR(24) NOT NULL,
            severity VARCHAR(16) NOT NULL,
            category VARCHAR(64),
            approval_prompt TEXT,
            order_index INTEGER NOT NULL,
            version INTEGER NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            created_by VARCHAR(128),
            updated_by VARCHAR(128)
        )
    """,
    "tool_approval_policy_revisions": """
        CREATE TABLE tool_approval_policy_revisions (
            id VARCHAR(128) PRIMARY KEY,
            policy_id VARCHAR NOT NULL,
            version INTEGER NOT NULL,
            change VARCHAR NOT NULL,
            actor VARCHAR,
            created_at TIMESTAMPTZ NOT NULL,
            snapshot_json TEXT NOT NULL
        )
    """,
    "tool_approval_requests": """
        CREATE TABLE tool_approval_requests (
            id VARCHAR(128) PRIMARY KEY,
            created_at TIMESTAMPTZ NOT NULL,
            bot_id VARCHAR(128) NOT NULL,
            user_id VARCHAR(128) NOT NULL,
            turn_id VARCHAR(128) NOT NULL,
            trigger_message_id VARCHAR(128),
            session_key VARCHAR(128),
            backend VARCHAR(64) NOT NULL,
            tool_name VARCHAR(128) NOT NULL,
            tool_arguments_json TEXT NOT NULL,
            subject TEXT NOT NULL,
            grant_key VARCHAR(64) NOT NULL,
            policy_id VARCHAR(64),
            severity VARCHAR(16) NOT NULL,
            prompt TEXT NOT NULL,
            status VARCHAR(24) NOT NULL,
            resolved_at TIMESTAMPTZ,
            resolved_by VARCHAR(128),
            resolved_turn_id VARCHAR(128),
            resolution_message TEXT NOT NULL DEFAULT '',
            resolved_via TEXT NOT NULL DEFAULT 'user',
            continuation_owner VARCHAR(16) NOT NULL DEFAULT 'client',
            operations_snapshot_json TEXT,
            execution_claim_token VARCHAR(64),
            continuation_claim_token VARCHAR(64),
            continuation_id VARCHAR(128),
            grant_state VARCHAR(24) NOT NULL DEFAULT 'pending',
            grant_error TEXT,
            request_kind VARCHAR(16) NOT NULL DEFAULT 'harness',
            tool_use_id VARCHAR(128),
            mcp_server VARCHAR(128),
            invocation_hash VARCHAR(64),
            caller_context_json TEXT,
            continuation_capable BOOLEAN NOT NULL DEFAULT false,
            execution_state VARCHAR(16) NOT NULL DEFAULT 'not_applicable',
            execution_attempts INTEGER NOT NULL DEFAULT 0,
            execution_started_at TIMESTAMPTZ,
            execution_finished_at TIMESTAMPTZ,
            execution_error TEXT,
            result_json TEXT,
            result_is_error BOOLEAN,
            continuation_state VARCHAR(16) NOT NULL DEFAULT 'not_needed',
            continuation_attempts INTEGER NOT NULL DEFAULT 0,
            continuation_last_error TEXT,
            continuation_next_attempt_at TIMESTAMPTZ,
            continuation_delivered_at TIMESTAMPTZ
        )
    """,
    "tool_approval_decisions": """
        CREATE TABLE tool_approval_decisions (
            id VARCHAR PRIMARY KEY,
            created_at TIMESTAMPTZ NOT NULL,
            backend VARCHAR NOT NULL,
            tool_name VARCHAR NOT NULL,
            action VARCHAR NOT NULL,
            severity VARCHAR NOT NULL,
            subject TEXT NOT NULL,
            policy_id VARCHAR,
            policy_version INTEGER,
            policy_snapshot_json TEXT,
            bundle_etag VARCHAR NOT NULL,
            invocation_hash VARCHAR NOT NULL,
            bot_id VARCHAR,
            user_id VARCHAR,
            turn_id VARCHAR,
            source VARCHAR NOT NULL,
            session_key VARCHAR,
            session_id VARCHAR,
            request_id VARCHAR,
            tool_use_id VARCHAR,
            outcome VARCHAR
        )
    """,
    "approval_approver_fanout": """
        CREATE TABLE approval_approver_fanout (
            request_id TEXT NOT NULL,
            approver_bot_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            state TEXT NOT NULL,
            request_delivery_id TEXT,
            resolved_delivery_id TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (request_id, approver_bot_id)
        )
    """,
}

# Columns that came after each table's first release.
ADDED_COLUMNS = {
    "tool_approval_requests": {
        "request_kind": "VARCHAR(16) NOT NULL DEFAULT 'harness'",
        "tool_use_id": "VARCHAR(128)",
        "mcp_server": "VARCHAR(128)",
        "invocation_hash": "VARCHAR(64)",
        "caller_context_json": "TEXT",
        "continuation_capable": "BOOLEAN NOT NULL DEFAULT false",
        "execution_state": "VARCHAR(16) NOT NULL DEFAULT 'not_applicable'",
        "execution_attempts": "INTEGER NOT NULL DEFAULT 0",
        "execution_started_at": "TIMESTAMPTZ",
        "execution_finished_at": "TIMESTAMPTZ",
        "execution_error": "TEXT",
        "result_json": "TEXT",
        "result_is_error": "BOOLEAN",
        "continuation_state": "VARCHAR(16) NOT NULL DEFAULT 'not_needed'",
        "continuation_attempts": "INTEGER NOT NULL DEFAULT 0",
        "continuation_last_error": "TEXT",
        "continuation_next_attempt_at": "TIMESTAMPTZ",
        "continuation_delivered_at": "TIMESTAMPTZ",
        "resolution_message": "TEXT NOT NULL DEFAULT ''",
        "resolved_via": "TEXT NOT NULL DEFAULT 'user'",
        "continuation_owner": "VARCHAR(16) NOT NULL DEFAULT 'client'",
        "operations_snapshot_json": "TEXT",
        "execution_claim_token": "VARCHAR(64)",
        "continuation_claim_token": "VARCHAR(64)",
        "continuation_id": "VARCHAR(128)",
        "grant_state": "VARCHAR(24) NOT NULL DEFAULT 'pending'",
        "grant_error": "TEXT",
    },
    "tool_approval_decisions": {
        "session_key": "VARCHAR",
        "session_id": "VARCHAR",
        "request_id": "VARCHAR",
        "tool_use_id": "VARCHAR",
        "outcome": "VARCHAR",
    },
}

INDEXES = {
    **{f"ix_{table}_{column}": f"{table} ({column})" for table, columns in {
        "tool_approval_policies": ("enabled", "backend_scope", "tool_name", "order_index"),
        "tool_approval_policy_revisions": ("policy_id",),
        "tool_approval_decisions": ("policy_id",),
        "tool_approval_requests": (
            "bot_id", "user_id", "turn_id", "trigger_message_id", "grant_key", "policy_id", "status",
            "request_kind", "tool_use_id", "execution_state", "continuation_state",
            "continuation_next_attempt_at"),
    }.items() for column in columns},
    "ix_approval_approver_fanout_open": "approval_approver_fanout (request_id) WHERE state = 'requested'",
}

ROUTABLE = "ck_tool_approval_requests_pending_mcp_routable"


def _blank(column: str) -> str:
    return (f"{column} IS NULL OR btrim({column}) = ''"
            f" OR lower(btrim({column})) IN ('unknown','none','null','undefined')")


# A pending MCP approval that couldn't be carried out once approved.
UNROUTABLE = " OR ".join([
    *(_blank(column) for column in (
        "bot_id", "user_id", "turn_id", "trigger_message_id", "session_key", "backend", "tool_use_id", "mcp_server")),
    "invocation_hash IS NULL OR invocation_hash !~ '^[0-9a-f]{64}$'",
    "caller_context_json IS NULL OR btrim(caller_context_json) = ''",
    "continuation_capable IS NOT TRUE",
])


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0024_approvals inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    created = ensure_relations(conn, TABLES)
    for table, columns in ADDED_COLUMNS.items():
        if table not in created:
            ensure_columns(conn, table, {name: (sql_type, None) for name, sql_type in columns.items()})
    ensure_relations(conn, {name: f"CREATE INDEX {name} ON {target}" for name, target in INDEXES.items()})
    _require_routable(conn)
    if "approval_approver_fanout" in created and "tool_approval_requests" not in created:
        _skip_old_cards(conn)


def _require_routable(conn) -> None:
    """Close pending MCP requests nothing could carry out, then forbid new ones."""
    validated = conn.execute(text(
        "SELECT convalidated FROM pg_constraint"
        " WHERE conname = :name AND conrelid = to_regclass('tool_approval_requests')"
    ), {"name": ROUTABLE}).scalar()
    if validated:
        return
    conn.execute(text(f"""
        UPDATE tool_approval_requests
           SET status = 'superseded',
               resolved_at = COALESCE(resolved_at, now()),
               resolution_message = CASE WHEN btrim(resolution_message) = ''
                   THEN 'TASK-873: superseded unroutable legacy MCP approval' ELSE resolution_message END,
               execution_state = 'failed',
               execution_finished_at = COALESCE(execution_finished_at, now()),
               execution_error = COALESCE(execution_error,
                   'Unroutable legacy MCP approval context; execution was blocked')
         WHERE request_kind = 'mcp' AND status = 'pending' AND ({UNROUTABLE})
    """))
    if validated is None:
        conn.execute(text(
            f"ALTER TABLE tool_approval_requests ADD CONSTRAINT {ROUTABLE}"
            f" CHECK (request_kind <> 'mcp' OR status <> 'pending' OR NOT ({UNROUTABLE}))"))
    else:
        conn.execute(text(f"ALTER TABLE tool_approval_requests VALIDATE CONSTRAINT {ROUTABLE}"))


def _skip_old_cards(conn) -> None:
    """Don't notify any bot of a card that was already waiting before notices existed."""
    if conn.execute(text("SELECT to_regclass('bot_profiles')")).scalar() is None:
        return
    conn.execute(text("""
        INSERT INTO approval_approver_fanout (request_id, approver_bot_id, user_id, state)
        SELECT r.id, b.slug, r.user_id, 'baseline'
        FROM tool_approval_requests r CROSS JOIN bot_profiles b
        WHERE r.request_kind = 'mcp' AND r.tool_name = 'ops_run' AND r.status = 'pending'
          AND r.operations_snapshot_json IS NOT NULL
    """))


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
