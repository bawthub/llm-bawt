"""Turn log, tool call, model response, worker, changed file and egress tables.

Takes these tables over from the runtime bootstrap (TASK-3977). A fresh
database gets them complete. On an existing one only what is missing is added,
so a database the previous release ran on needs no DDL.

Revision ID: 0020_turn_logs
Revises: 0019_media_asset_last_used
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import drop_columns, drop_indexes, ensure_columns, ensure_relations

revision = "0020_turn_logs"
down_revision = "0019_media_asset_last_used"
branch_labels = None
depends_on = None

TABLES = {
    "tool_call_records": """
        CREATE TABLE tool_call_records (
            id SERIAL PRIMARY KEY,
            created_at TIMESTAMPTZ NOT NULL,
            turn_id VARCHAR,
            bot_id VARCHAR,
            user_id VARCHAR,
            call_id VARCHAR,
            tool_name VARCHAR(128) NOT NULL,
            arguments_json TEXT,
            result_text TEXT,
            iteration INTEGER NOT NULL,
            started_at FLOAT,
            ended_at FLOAT,
            exec_started_at FLOAT,
            exec_tracked BOOLEAN NOT NULL DEFAULT false,
            duration_ms FLOAT,
            text_offset INTEGER,
            reasoning_offset INTEGER,
            is_error BOOLEAN,
            tool_use_id VARCHAR,
            parent_tool_use_id VARCHAR,
            response_id VARCHAR(128),
            approval_request_id VARCHAR,
            approval_status VARCHAR,
            preapproved BOOLEAN,
            result_total_chars INTEGER,
            result_total_bytes BIGINT,
            result_total_tokens INTEGER,
            skill_context_tokens INTEGER,
            result_accounting INTEGER,
            result_media_blocks INTEGER,
            result_sha256 VARCHAR(64),
            result_content_type VARCHAR(128),
            result_complete BOOLEAN,
            result_payload_available BOOLEAN NOT NULL DEFAULT false,
            result_blob_key VARCHAR(128),
            attachments_json TEXT
        )
    """,
    "tool_call_result_payloads": """
        CREATE TABLE tool_call_result_payloads (
            tool_call_record_id SERIAL PRIMARY KEY,
            content_text TEXT NOT NULL,
            content_type VARCHAR(128) NOT NULL,
            total_chars INTEGER NOT NULL,
            total_bytes BIGINT NOT NULL,
            sha256 VARCHAR(64) NOT NULL,
            complete BOOLEAN NOT NULL,
            created_at TIMESTAMPTZ NOT NULL
        )
    """,
    "llm_response_records": """
        CREATE TABLE llm_response_records (
            id SERIAL PRIMARY KEY,
            turn_id VARCHAR(64) NOT NULL,
            response_id VARCHAR(128) NOT NULL,
            bot_id VARCHAR,
            user_id VARCHAR,
            host_parent VARCHAR(128),
            first_seen_seq INTEGER NOT NULL,
            model VARCHAR(128),
            fresh_input_tokens INTEGER,
            cache_read_tokens INTEGER,
            cache_write_tokens INTEGER,
            output_tokens INTEGER,
            usage_state VARCHAR(16) NOT NULL,
            wait_ms INTEGER,
            stream_ms INTEGER,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            CONSTRAINT uq_llm_response_turn_response UNIQUE (turn_id, response_id)
        )
    """,
    "worker_lifecycle_records": """
        CREATE TABLE worker_lifecycle_records (
            id SERIAL PRIMARY KEY,
            turn_id VARCHAR(64) NOT NULL,
            task_id VARCHAR(128) NOT NULL,
            tool_use_id VARCHAR(128),
            bot_id VARCHAR,
            user_id VARCHAR,
            description TEXT,
            task_type VARCHAR(64),
            provider VARCHAR(64),
            status VARCHAR(16) NOT NULL,
            summary TEXT,
            last_tool_name VARCHAR(128),
            usage JSON,
            failure JSON,
            first_event_ts FLOAT,
            last_event_ts FLOAT,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            CONSTRAINT uq_worker_lifecycle_turn_task UNIQUE (turn_id, task_id)
        )
    """,
    "turn_changed_files": """
        CREATE TABLE turn_changed_files (
            id SERIAL PRIMARY KEY,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ,
            turn_id VARCHAR(128) NOT NULL,
            bot_id VARCHAR,
            user_id VARCHAR,
            trigger_message_id VARCHAR,
            repo_key VARCHAR(128) NOT NULL,
            repo_label VARCHAR(255),
            in_repo BOOLEAN,
            path TEXT NOT NULL,
            old_path TEXT,
            change_kind VARCHAR(16) NOT NULL,
            additions INTEGER,
            deletions INTEGER,
            "binary" BOOLEAN NOT NULL,
            truncated BOOLEAN NOT NULL,
            before_sha256 VARCHAR(64),
            before_bytes BIGINT,
            before_blob_key VARCHAR(128),
            after_sha256 VARCHAR(64),
            after_bytes BIGINT,
            after_blob_key VARCHAR(128),
            content_type VARCHAR(128),
            source_tool_call_ids TEXT,
            ignored_version VARCHAR(64),
            restored_version VARCHAR(64),
            commit_requested_at TIMESTAMPTZ,
            workspace_repo_id VARCHAR(128),
            workspace_repo_name VARCHAR(255),
            workspace_id VARCHAR(160),
            workspace_kind VARCHAR(16),
            repo_relative_path TEXT,
            git_branch VARCHAR(255),
            git_head_sha VARCHAR(64),
            git_base_sha VARCHAR(64),
            identity_status VARCHAR(16),
            provenance VARCHAR(32)
        )
    """,
    "turn_diff_payloads": """
        CREATE TABLE turn_diff_payloads (
            sha256 VARCHAR(64) PRIMARY KEY,
            content TEXT NOT NULL,
            total_bytes BIGINT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL
        )
    """,
    "turn_egress_requests": """
        CREATE TABLE turn_egress_requests (
            id SERIAL PRIMARY KEY,
            turn_id VARCHAR(64) NOT NULL,
            request_id VARCHAR(128) NOT NULL,
            seq INTEGER NOT NULL,
            attempt INTEGER NOT NULL,
            provider VARCHAR(64),
            transport VARCHAR(64),
            model VARCHAR(128),
            body_bytes INTEGER NOT NULL,
            body_sha256 VARCHAR(64) NOT NULL,
            body_json TEXT,
            body_state VARCHAR(16) NOT NULL,
            captured_at TIMESTAMPTZ NOT NULL,
            CONSTRAINT uq_turn_egress_request_seq UNIQUE (request_id, seq)
        )
    """,
    "turn_logs": """
        CREATE TABLE turn_logs (
            id VARCHAR PRIMARY KEY,
            created_at TIMESTAMPTZ NOT NULL,
            request_id VARCHAR,
            path VARCHAR(128) NOT NULL,
            stream BOOLEAN NOT NULL,
            model VARCHAR,
            bot_id VARCHAR,
            user_id VARCHAR,
            status VARCHAR(32) NOT NULL,
            latency_ms FLOAT,
            user_prompt TEXT,
            request_json TEXT,
            response_text TEXT,
            reasoning TEXT,
            tool_calls_json TEXT,
            error_text TEXT,
            trigger_message_id VARCHAR,
            assistant_message_id VARCHAR,
            task_ref VARCHAR(128),
            task_attribution_source VARCHAR(32),
            agent_session_key VARCHAR(128),
            agent_request_id VARCHAR(128),
            agent_backend VARCHAR(64),
            agent_steer_caps VARCHAR(64),
            animation VARCHAR(255),
            token_usage_json TEXT,
            quota_snapshot_json TEXT,
            tts_scrubbed BOOLEAN,
            end_reason VARCHAR(32),
            error_code VARCHAR(64),
            fallback_digest_json TEXT,
            fallback_digest_claimed_by VARCHAR(64),
            question_id VARCHAR(128),
            parent_turn_id VARCHAR(128),
            ended_at TIMESTAMPTZ,
            terminal_protocol_state VARCHAR(32),
            history_session_id VARCHAR,
            lane VARCHAR(16) NOT NULL DEFAULT 'main',
            follower_owner VARCHAR,
            follower_lease_until TIMESTAMPTZ,
            terminal_snapshot_json TEXT,
            terminal_history_projected_at TIMESTAMPTZ,
            terminal_publication_deadline TIMESTAMPTZ,
            terminal_published_stream_id VARCHAR,
            terminal_published_at TIMESTAMPTZ
        )
    """,
    "session_resumption_receipts": """
        CREATE TABLE session_resumption_receipts (
            bot_id VARCHAR(128) NOT NULL,
            trigger_message_id VARCHAR(128) NOT NULL,
            turn_id VARCHAR(128) NOT NULL,
            user_id VARCHAR(128) NOT NULL,
            session_id VARCHAR(36) NOT NULL,
            previous_session_id VARCHAR(36) NOT NULL,
            accepted_at FLOAT NOT NULL,
            session_started_at FLOAT,
            title TEXT,
            PRIMARY KEY (bot_id, trigger_message_id)
        )
    """,
}

# Columns a release added after the table first shipped.
ADDED_COLUMNS = {
    "tool_call_records": {
        "exec_started_at": "FLOAT",
        "exec_tracked": "BOOLEAN NOT NULL DEFAULT false",
        "text_offset": "INTEGER",
        "reasoning_offset": "INTEGER",
        "is_error": "BOOLEAN",
        "tool_use_id": "VARCHAR",
        "parent_tool_use_id": "VARCHAR",
        "response_id": "VARCHAR(128)",
        "approval_request_id": "VARCHAR",
        "approval_status": "VARCHAR",
        "preapproved": "BOOLEAN",
        "result_total_chars": "INTEGER",
        "result_total_bytes": "BIGINT",
        "result_total_tokens": "INTEGER",
        "skill_context_tokens": "INTEGER",
        "result_accounting": "INTEGER",
        "result_media_blocks": "INTEGER",
        "result_sha256": "VARCHAR(64)",
        "result_content_type": "VARCHAR(128)",
        "result_complete": "BOOLEAN",
        "result_payload_available": "BOOLEAN NOT NULL DEFAULT false",
        "result_blob_key": "VARCHAR(128)",
        "attachments_json": "TEXT",
    },
    "llm_response_records": {"wait_ms": "INTEGER", "stream_ms": "INTEGER"},
    "turn_changed_files": {
        "updated_at": "TIMESTAMPTZ",
        "in_repo": "BOOLEAN",
        "ignored_version": "VARCHAR(64)",
        "restored_version": "VARCHAR(64)",
        "commit_requested_at": "TIMESTAMPTZ",
        "workspace_repo_id": "VARCHAR(128)",
        "workspace_repo_name": "VARCHAR(255)",
        "workspace_id": "VARCHAR(160)",
        "workspace_kind": "VARCHAR(16)",
        "repo_relative_path": "TEXT",
        "git_branch": "VARCHAR(255)",
        "git_head_sha": "VARCHAR(64)",
        "git_base_sha": "VARCHAR(64)",
        "identity_status": "VARCHAR(16)",
        "provenance": "VARCHAR(32)",
    },
    "turn_logs": {
        "reasoning": "TEXT",
        "trigger_message_id": "VARCHAR",
        "assistant_message_id": "VARCHAR",
        "task_ref": "VARCHAR(128)",
        "task_attribution_source": "VARCHAR(32)",
        "agent_session_key": "VARCHAR(128)",
        "agent_request_id": "VARCHAR(128)",
        "agent_backend": "VARCHAR(64)",
        "agent_steer_caps": "VARCHAR(64)",
        "animation": "VARCHAR(255)",
        "token_usage_json": "TEXT",
        "quota_snapshot_json": "TEXT",
        "tts_scrubbed": "BOOLEAN",
        "end_reason": "VARCHAR(32)",
        "error_code": "VARCHAR(64)",
        "fallback_digest_json": "TEXT",
        "fallback_digest_claimed_by": "VARCHAR(64)",
        "question_id": "VARCHAR(128)",
        "parent_turn_id": "VARCHAR(128)",
        "ended_at": "TIMESTAMPTZ",
        "terminal_protocol_state": "VARCHAR(32)",
        "history_session_id": "VARCHAR",
        "lane": "VARCHAR(16) NOT NULL DEFAULT 'main'",
        "follower_owner": "VARCHAR",
        "follower_lease_until": "TIMESTAMPTZ",
        "terminal_snapshot_json": "TEXT",
        "terminal_history_projected_at": "TIMESTAMPTZ",
        "terminal_publication_deadline": "TIMESTAMPTZ",
        "terminal_published_stream_id": "VARCHAR",
        "terminal_published_at": "TIMESTAMPTZ",
    },
}

_FILE_PATH = (
    "substring(arguments_json from "
    """'^\\{(?:"[a-z_]+": (?:true|false|null|-?[0-9]+|"[^"\\\\]*"), )*"file_path": "([^"\\\\]+)"')"""
).replace(":", "\\:")  # text() would read "(?:true" as a bind parameter
# tool_call_store.SEARCH_VECTOR_SQL and SEARCH_TOOLS_SQL must stay the same
# expression, or PostgreSQL can't use this index.
_TOOL_SEARCH = (
    "USING gin ((to_tsvector('english', regexp_replace("
    f"CASE WHEN tool_name IN ('Read', 'Write', 'Edit') THEN {_FILE_PATH} || ' ' || "
    f"regexp_replace({_FILE_PATH}, '([a-z0-9])([A-Z])', '\\1 \\2', 'g') "
    "ELSE replace(left(arguments_json, 8000), '\\n', ' ') END, "
    "'[^A-Za-z0-9]+', ' ', 'g')))) "
    "WHERE tool_name IN ('Bash', 'shell', 'exec', 'Monitor', 'Read', 'Write', 'Edit', "
    "'mcp__playwright__browser_run_code_unsafe', 'mcp__playwright__browser_evaluate')"
)

# name -> what follows "CREATE INDEX <name> ON"
INDEXES = {
    **{f"ix_tool_call_records_{column}": f"tool_call_records ({column})" for column in (
        "approval_request_id", "bot_id", "call_id", "created_at", "parent_tool_use_id", "tool_use_id", "user_id")},
    "ix_tool_call_records_turn_call": "tool_call_records (turn_id, call_id)",
    "ix_tool_call_records_blob_key": "tool_call_records (result_blob_key)",
    "ix_tool_call_records_search": f"tool_call_records {_TOOL_SEARCH}",
    # Every column the tool-waste report reads, so it never touches the wide rows.
    "ix_tool_call_records_waste": (
        "tool_call_records (created_at) INCLUDE (bot_id, turn_id, tool_name, response_id, "
        "result_total_tokens, result_accounting, result_sha256)"),
    "ix_tool_call_records_task_tools": (
        "tool_call_records (turn_id) WHERE tool_name ~ '(^|__)(tasks|steps)_'"),
    "ix_llm_response_records_turn_id": "llm_response_records (turn_id)",
    "ix_worker_lifecycle_records_turn_id": "worker_lifecycle_records (turn_id)",
    **{f"ix_turn_changed_files_{column}": f"turn_changed_files ({column})" for column in (
        "bot_id", "commit_requested_at", "created_at", "trigger_message_id", "turn_id", "user_id")},
    "ix_turn_changed_files_owner_created": "turn_changed_files (bot_id, user_id, created_at)",
    "ix_turn_changed_files_repo_path": "turn_changed_files (repo_key, path)",
    "ix_turn_changed_files_workspace_path": "turn_changed_files (workspace_repo_id, repo_relative_path)",
    "ix_turn_egress_requests_captured_at": "turn_egress_requests (captured_at)",
    "ix_turn_egress_requests_turn_id": "turn_egress_requests (turn_id)",
    **{f"ix_turn_logs_{column}": f"turn_logs ({column})" for column in (
        "agent_request_id", "agent_session_key", "assistant_message_id", "created_at", "ended_at", "model",
        "parent_turn_id", "question_id", "request_id", "task_ref", "trigger_message_id", "user_id")},
    "ix_turn_logs_terminal_recovery": (
        "turn_logs (terminal_protocol_state, follower_lease_until) WHERE terminal_protocol_state IS NOT NULL"),
    "ix_turn_logs_active": "turn_logs (bot_id, created_at) WHERE ended_at IS NULL",
    # turn_log_schema.CONTEXT_ACTION_SQL must stay the same predicate.
    "ix_turn_logs_context_action": "turn_logs (created_at) WHERE token_usage_json LIKE '%\"context_action\"%'",
    "ix_turn_logs_bot_created": "turn_logs (bot_id, created_at DESC, id DESC)",
    "ix_turn_logs_bot_ended": "turn_logs (bot_id, ended_at DESC) WHERE ended_at IS NOT NULL",
    "ix_turn_logs_errors": "turn_logs (ended_at) WHERE status = 'error'",
    "ix_turn_logs_fallback_digest": (
        "turn_logs (bot_id, history_session_id) WHERE fallback_digest_json IS NOT NULL"),
}

RETIRED_INDEXES = (
    "ix_tool_call_records_bash_clone", "ix_tool_call_records_file_path_trgm",
    "ix_turn_logs_stream", "ix_turn_logs_bot_id", "ix_tool_call_records_turn_id",
)


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0020_turn_logs inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    created = ensure_relations(conn, TABLES)
    for table, columns in ADDED_COLUMNS.items():
        if table not in created:
            ensure_columns(conn, table, {name: (sql_type, None) for name, sql_type in columns.items()})
    if "turn_changed_files" not in created:
        drop_columns(conn, "turn_changed_files", ("overlapping", "manifest_truncated"))
        _widen(conn, "turn_changed_files", "provenance", "VARCHAR(32)", "character varying(16)")
    if "session_resumption_receipts" not in created:
        _widen(conn, "session_resumption_receipts", "title", "TEXT", "character varying(300)")
    if "turn_logs" in created:
        # An existing install without this key keeps running without it: its
        # orphaned tool rows would make the constraint fail.
        conn.execute(text(
            "ALTER TABLE tool_call_records ADD CONSTRAINT fk_toolcalls_turn"
            " FOREIGN KEY (turn_id) REFERENCES turn_logs(id) ON DELETE SET NULL"))
    else:
        _settle_old_turns(conn)
    indexed = ensure_relations(conn, {
        **{name: f"CREATE INDEX {name} ON {target}" for name, target in INDEXES.items()},
        "ux_turn_changed_files_turn_repo_path": (
            "CREATE UNIQUE INDEX ux_turn_changed_files_turn_repo_path"
            " ON turn_changed_files (turn_id, repo_key, path)"),
    })
    if not conn.execute(text(
            "SELECT 1 FROM pg_class WHERE oid = to_regclass('tool_call_records')"
            " AND 'autovacuum_vacuum_scale_factor=0.02' = ANY(reloptions)")).first():
        # The waste index only avoids the wide rows on vacuumed pages, and the
        # default threshold leaves this table unvacuumed for days.
        conn.execute(text("ALTER TABLE tool_call_records SET (autovacuum_vacuum_scale_factor=0.02)"))
    if "ix_tool_call_records_search" in indexed:
        # Recall reads this index's statistics; autovacuum may take days to make them.
        conn.execute(text("ANALYZE tool_call_records"))
    drop_indexes(conn, RETIRED_INDEXES)  # last: it locks readers out until commit


def _widen(conn, table: str, column: str, wanted: str, narrow: str) -> None:
    current = conn.execute(text(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute"
        " WHERE attrelid = to_regclass(:table) AND attname = :column"
    ), {"table": table, "column": column}).scalar_one()
    if current == narrow:
        conn.execute(text(f"ALTER TABLE {table} ALTER COLUMN {column} TYPE {wanted}"))


def _settle_old_turns(conn) -> None:
    """End turns an older release left open; nothing can finish them now.

    Every turn admitted since then has a protocol state, so rows without one
    are never live.
    """
    conn.execute(text(
        "UPDATE turn_logs SET ended_at = created_at + (COALESCE(latency_ms, 0) * interval '1 millisecond')"
        " WHERE ended_at IS NULL AND terminal_protocol_state IS NULL"
        " AND (status IN ('ok','completed','error','timeout','cancelled','aborted') OR end_reason IS NOT NULL)"))
    # Ending an unconsumed reservation would leave its queued message a turn id
    # it can never claim, so those go instead.
    conn.execute(text(
        "DELETE FROM turn_logs WHERE status = 'reserved'"
        " AND ended_at IS NULL AND terminal_protocol_state IS NULL"))
    conn.execute(text(
        "UPDATE turn_logs SET status = 'aborted', end_reason = 'aborted', ended_at = now()"
        " WHERE ended_at IS NULL AND terminal_protocol_state IS NULL"))


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
