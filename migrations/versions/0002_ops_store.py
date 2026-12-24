"""Ops store family: the operation catalog, jobs, releases and host access.

Owns ops_operations, ops_jobs, ops_operation_revisions, ops_bell_outbox,
ops_release_runs, ops_release_events, quiesce_run_sightings and ops_host_access.
A fresh database gets them complete. On an existing one only what is missing is
added, and the release columns nothing reads are dropped; no row changes.

Online only: it inspects the live catalog, so --sql cannot render it.

Revision ID: 0002_ops_store
Revises: 0001_baseline
Create Date: 2026-11-19
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import inspect, text

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0002_ops_store"
down_revision = "0001_baseline"
branch_labels = None
depends_on = None

TABLES = {
    "ops_operations": """
        CREATE TABLE ops_operations (
            id VARCHAR(64) PRIMARY KEY,
            slug VARCHAR(128) NOT NULL,
            title VARCHAR(256) NOT NULL,
            description TEXT NOT NULL,
            enabled BOOLEAN NOT NULL DEFAULT false,
            executor_kind VARCHAR(32) NOT NULL,
            target_host VARCHAR(256) NOT NULL,
            run_as_user VARCHAR(64),
            working_directory VARCHAR(1024),
            command_script TEXT NOT NULL,
            args_schema_json TEXT NOT NULL,
            args_defaults_json TEXT NOT NULL,
            timeout_seconds INTEGER NOT NULL DEFAULT '300',
            start_delay_seconds INTEGER NOT NULL DEFAULT '0',
            max_output_bytes INTEGER NOT NULL DEFAULT '65536',
            max_concurrent INTEGER,
            risk_level VARCHAR(16) NOT NULL DEFAULT 'medium',
            category VARCHAR(64),
            approval_required BOOLEAN NOT NULL DEFAULT true,
            approval_prompt_prefix TEXT,
            execution_tag VARCHAR(64),
            version INTEGER NOT NULL DEFAULT '1',
            script_hash VARCHAR(64) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            created_by VARCHAR(128),
            updated_by VARCHAR(128),
            soft_deleted_at TIMESTAMPTZ,
            quiesce_enabled BOOLEAN NOT NULL DEFAULT false,
            notify_bell BOOLEAN NOT NULL DEFAULT false,
            quiesce_timeout_seconds INTEGER NOT NULL DEFAULT '600',
            quiesce_scope_json TEXT
        )
    """,
    "ops_jobs": """
        CREATE TABLE ops_jobs (
            id VARCHAR(64) PRIMARY KEY,
            operation_slug VARCHAR(128) NOT NULL,
            operation_version INTEGER NOT NULL DEFAULT '1',
            operation_script_hash VARCHAR(64) NOT NULL,
            args_json TEXT NOT NULL,
            display_args_json TEXT NOT NULL,
            invocation_snapshot_json TEXT,
            request_payload_json TEXT,
            caller_actor VARCHAR(128),
            caller_bot_id VARCHAR(128),
            caller_user_id VARCHAR(128),
            caller_turn_id VARCHAR(128),
            caller_session_key VARCHAR(128),
            caller_backend VARCHAR(64),
            approval_request_id VARCHAR(128),
            state VARCHAR(16) NOT NULL DEFAULT 'queued',
            host_unit_name VARCHAR(128),
            submitted_at TIMESTAMPTZ NOT NULL,
            dispatched_at TIMESTAMPTZ,
            started_at TIMESTAMPTZ,
            finished_at TIMESTAMPTZ,
            exit_code INTEGER,
            output_tail TEXT,
            sequence_json TEXT,
            error_text TEXT,
            status_file_path VARCHAR(1024),
            log_file_path VARCHAR(1024),
            idempotency_key VARCHAR(128) NOT NULL,
            retry_count INTEGER NOT NULL DEFAULT '0',
            last_reconcile_at TIMESTAMPTZ,
            quiesce_gate_id BIGINT,
            quiesce_driver_id VARCHAR(64),
            quiesce_driver_lease_expires_at TIMESTAMPTZ,
            quiesce_deadline_at TIMESTAMPTZ,
            quiesce_fence_json TEXT,
            quiesce_json TEXT,
            receipt_callback_json TEXT,
            receipt_callback_delivery_id VARCHAR(128),
            CONSTRAINT uq_ops_jobs_idempotency_key UNIQUE (idempotency_key)
        )
    """,
    "ops_operation_revisions": """
        CREATE TABLE ops_operation_revisions (
            id VARCHAR PRIMARY KEY,
            operation_id VARCHAR NOT NULL,
            operation_slug VARCHAR NOT NULL,
            version INTEGER NOT NULL,
            snapshot_json TEXT NOT NULL,
            actor VARCHAR,
            recorded_at TIMESTAMPTZ NOT NULL,
            CONSTRAINT uq_ops_revision UNIQUE (operation_id, version)
        )
    """,
    "ops_bell_outbox": """
        CREATE TABLE ops_bell_outbox (
            id SERIAL PRIMARY KEY,
            event_key VARCHAR(160) NOT NULL UNIQUE,
            job_id VARCHAR(64) NOT NULL,
            phase VARCHAR(16) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            attempts INTEGER NOT NULL DEFAULT '0',
            next_attempt_at TIMESTAMPTZ NOT NULL,
            delivered_at TIMESTAMPTZ,
            gave_up_at TIMESTAMPTZ,
            last_error VARCHAR(256)
        )
    """,
    "ops_release_runs": """
        CREATE TABLE ops_release_runs (
            id VARCHAR(64) PRIMARY KEY,
            parent_job_id VARCHAR(64) NOT NULL,
            release_request_id VARCHAR(128) NOT NULL,
            state VARCHAR(40) NOT NULL DEFAULT 'preflight',
            release_task VARCHAR(64) NOT NULL,
            bump VARCHAR(16) NOT NULL,
            github_repository VARCHAR(256) NOT NULL,
            workflow_path VARCHAR(512) NOT NULL,
            canonical_branch VARCHAR(256) NOT NULL,
            source_sha VARCHAR(40),
            release_plan_json TEXT,
            dispatch_started_at TIMESTAMPTZ,
            github_run_id VARCHAR(32),
            github_run_attempt INTEGER,
            github_run_url TEXT,
            rerun_count INTEGER NOT NULL DEFAULT '0',
            receipt_json TEXT,
            receipt_verified_at TIMESTAMPTZ,
            deployable BOOLEAN NOT NULL DEFAULT false,
            version VARCHAR(32),
            tag VARCHAR(128),
            digest VARCHAR(80),
            image_repository VARCHAR(256),
            deploy_approval_request_id VARCHAR(128),
            deploy_job_id VARCHAR(64),
            next_check_at TIMESTAMPTZ,
            phase_deadline_at TIMESTAMPTZ,
            error_code VARCHAR(64),
            error_text TEXT,
            claim_token VARCHAR(64),
            claim_expires_at TIMESTAMPTZ,
            reconcile_attempts INTEGER NOT NULL DEFAULT '0',
            event_seq INTEGER NOT NULL DEFAULT '0',
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            finished_at TIMESTAMPTZ,
            CONSTRAINT uq_ops_release_parent_job UNIQUE (parent_job_id),
            CONSTRAINT uq_ops_release_request UNIQUE (release_request_id)
        )
    """,
    "ops_release_events": """
        CREATE TABLE ops_release_events (
            id VARCHAR PRIMARY KEY,
            release_run_id VARCHAR(64) NOT NULL,
            sequence INTEGER NOT NULL,
            event_type VARCHAR(64) NOT NULL,
            state VARCHAR(40) NOT NULL,
            detail_json TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            CONSTRAINT uq_ops_release_event_sequence UNIQUE (release_run_id, sequence)
        )
    """,
    "quiesce_run_sightings": """
        CREATE TABLE quiesce_run_sightings (
            backend VARCHAR(64) NOT NULL,
            request_id VARCHAR(128) NOT NULL,
            boot_id VARCHAR(128) NOT NULL,
            pid1 BOOLEAN,
            first_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (backend, request_id)
        )
    """,
    "ops_host_access": """
        CREATE TABLE ops_host_access (
            id SERIAL PRIMARY KEY,
            label VARCHAR(64) NOT NULL,
            host VARCHAR(253) NOT NULL,
            port INTEGER NOT NULL,
            login_user VARCHAR(32) NOT NULL,
            known_host_keys_json TEXT NOT NULL,
            status VARCHAR(32) NOT NULL,
            passwordless_sudo BOOLEAN,
            last_op VARCHAR(16),
            last_job_id VARCHAR(64),
            last_result_json TEXT,
            last_checked_at TIMESTAMPTZ,
            created_by VARCHAR(128),
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL
        )
    """,
}

# Columns that came after each table's first release. An existing row gets the
# default; a value an admin set is never rewritten.
ADDED_COLUMNS = {
    "ops_operations": {
        "quiesce_enabled": ("BOOLEAN NOT NULL DEFAULT false", None),
        "quiesce_timeout_seconds": ("INTEGER NOT NULL DEFAULT 600", None),
        "quiesce_scope_json": ("TEXT", None),
        "execution_tag": ("VARCHAR(64)", None),
        "notify_bell": ("BOOLEAN NOT NULL DEFAULT false", None),
        "approval_required": ("BOOLEAN NOT NULL DEFAULT true", None),
    },
    "ops_jobs": {
        "invocation_snapshot_json": ("TEXT", None),
        "request_payload_json": ("TEXT", None),
        "caller_actor": ("VARCHAR(128)", None),
        "quiesce_gate_id": ("BIGINT", None),
        "quiesce_driver_id": ("VARCHAR(64)", None),
        "quiesce_driver_lease_expires_at": ("TIMESTAMPTZ", None),
        "quiesce_deadline_at": ("TIMESTAMPTZ", None),
        "quiesce_fence_json": ("TEXT", None),
        "quiesce_json": ("TEXT", None),
        "receipt_callback_json": ("TEXT", None),
        "receipt_callback_delivery_id": ("VARCHAR(128)", None),
        "sequence_json": ("TEXT", None),
    },
}

INDEXES = {
    "ix_ops_operations_slug": "UNIQUE INDEX {} ON ops_operations (slug)",
    "ix_ops_operations_enabled": "INDEX {} ON ops_operations (enabled)",
    "ix_ops_operations_category": "INDEX {} ON ops_operations (category)",
    "ix_ops_jobs_operation_slug": "INDEX {} ON ops_jobs (operation_slug)",
    "ix_ops_jobs_caller_bot_id": "INDEX {} ON ops_jobs (caller_bot_id)",
    "ix_ops_jobs_caller_turn_id": "INDEX {} ON ops_jobs (caller_turn_id)",
    "ix_ops_jobs_approval_request_id": "INDEX {} ON ops_jobs (approval_request_id)",
    "ix_ops_jobs_state": "INDEX {} ON ops_jobs (state)",
    "ix_ops_jobs_submitted_at": "INDEX {} ON ops_jobs (submitted_at)",
    "ix_ops_operation_revisions_operation_id": "INDEX {} ON ops_operation_revisions (operation_id)",
    "ix_ops_operation_revisions_operation_slug": "INDEX {} ON ops_operation_revisions (operation_slug)",
    "ix_ops_bell_outbox_job_id": "INDEX {} ON ops_bell_outbox (job_id)",
    "ix_ops_bell_outbox_next_attempt_at": "INDEX {} ON ops_bell_outbox (next_attempt_at)",
    "ix_ops_release_runs_parent_job_id": "INDEX {} ON ops_release_runs (parent_job_id)",
    "ix_ops_release_runs_release_request_id": "INDEX {} ON ops_release_runs (release_request_id)",
    "ix_ops_release_runs_state": "INDEX {} ON ops_release_runs (state)",
    "ix_ops_release_runs_github_run_id": "INDEX {} ON ops_release_runs (github_run_id)",
    "ix_ops_release_runs_deploy_approval_request_id": "INDEX {} ON ops_release_runs (deploy_approval_request_id)",
    "ix_ops_release_runs_deploy_job_id": "INDEX {} ON ops_release_runs (deploy_job_id)",
    "ix_ops_release_runs_next_check_at": "INDEX {} ON ops_release_runs (next_check_at)",
    "ix_ops_release_runs_claim_token": "INDEX {} ON ops_release_runs (claim_token)",
    "ix_ops_release_runs_claim_expires_at": "INDEX {} ON ops_release_runs (claim_expires_at)",
    "ix_ops_release_runs_created_at": "INDEX {} ON ops_release_runs (created_at)",
    "ix_ops_release_runs_updated_at": "INDEX {} ON ops_release_runs (updated_at)",
    "ix_ops_release_events_release_run_id": "INDEX {} ON ops_release_events (release_run_id)",
    "ix_ops_release_events_event_type": "INDEX {} ON ops_release_events (event_type)",
    "ix_ops_release_events_state": "INDEX {} ON ops_release_events (state)",
    "ix_ops_release_events_created_at": "INDEX {} ON ops_release_events (created_at)",
    "ix_quiesce_run_sightings_last_seen": "INDEX {} ON quiesce_run_sightings (last_seen_at)",
    "ix_ops_host_access_label": "UNIQUE INDEX {} ON ops_host_access (label)",
}

# llm-bawt release tagging was removed. Its values remain in each run's plan,
# receipt and events.
REMOVED_RELEASE_COLUMNS = {
    "llm_bawt_mode", "llm_bawt_repository", "llm_bawt_branch", "llm_bawt_sha", "warning_text",
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0002_ops_store inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_relations(conn, TABLES)
    for table, columns in ADDED_COLUMNS.items():
        ensure_columns(conn, table, columns)
    ensure_relations(conn, {name: "CREATE " + target.format(name) for name, target in INDEXES.items()})
    present = {column["name"] for column in inspect(conn).get_columns("ops_release_runs")}
    for column in sorted(REMOVED_RELEASE_COLUMNS & present):
        conn.execute(text(f"ALTER TABLE ops_release_runs DROP COLUMN {column}"))


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
