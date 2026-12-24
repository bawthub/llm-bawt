"""The small tables a turn reads and writes beside its messages.

Routing, accepted runs, pending questions, Talk replies, recall evidence, the
history read cursor and user guidance. Takes them over from the runtime
bootstrap (TASK-3977). On an existing database only what is missing is added.

Revision ID: 0034_turn_side_tables
Revises: 0033_scheduler
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0034_turn_side_tables"
down_revision = "0033_scheduler"
branch_labels = None
depends_on = None

TABLES = {
    "message_route_eligibility": """
        CREATE TABLE message_route_eligibility (
            owner_user_id VARCHAR(128) NOT NULL,
            bot_id VARCHAR(128) NOT NULL,
            enabled BOOLEAN NOT NULL DEFAULT FALSE,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (owner_user_id, bot_id)
        )
    """,
    "message_routes": """
        CREATE TABLE message_routes (
            id VARCHAR(96) PRIMARY KEY,
            owner_user_id VARCHAR(128) NOT NULL,
            actor_entity_type VARCHAR(16) NOT NULL,
            actor_entity_id VARCHAR(128) NOT NULL,
            idempotency_key VARCHAR(256) NOT NULL,
            intent_hash VARCHAR(64) NOT NULL,
            selected_bot_id VARCHAR(128),
            model_endpoint_id INTEGER,
            model_ref VARCHAR(256),
            session_policy VARCHAR(32) NOT NULL,
            scope VARCHAR(16) NOT NULL,
            reason TEXT NOT NULL DEFAULT '',
            ranking_json JSONB,
            delivery_id VARCHAR(96),
            state VARCHAR(24) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (owner_user_id, actor_entity_type, actor_entity_id, idempotency_key)
        )
    """,
    "bridge_run_accepts": """
        CREATE TABLE bridge_run_accepts (
            backend VARCHAR(64) NOT NULL,
            request_id VARCHAR(128) NOT NULL,
            boot_id VARCHAR(128) NOT NULL,
            pid1 BOOLEAN,
            accepted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (backend, request_id)
        )
    """,
    "chat_pending_questions": """
        CREATE TABLE chat_pending_questions (
            tool_use_id VARCHAR(128) PRIMARY KEY,
            created_at TIMESTAMPTZ NOT NULL,
            bot_id VARCHAR(128) NOT NULL,
            user_id VARCHAR(128) NOT NULL,
            turn_id VARCHAR(128) NOT NULL,
            trigger_message_id VARCHAR(128),
            session_key VARCHAR(128),
            tool_name VARCHAR(128) NOT NULL,
            origin_harness VARCHAR(32) NOT NULL DEFAULT 'claude',
            arguments_json TEXT NOT NULL,
            status VARCHAR(32) NOT NULL,
            live_deadline TIMESTAMPTZ,
            answer TEXT,
            answer_json TEXT,
            answered_turn_id VARCHAR(128),
            answered_at TIMESTAMPTZ
        )
    """,
    "talk_reply_subscriptions": """
        CREATE TABLE talk_reply_subscriptions (
            message_id VARCHAR(96) PRIMARY KEY,
            bot_id VARCHAR(128) NOT NULL,
            user_id VARCHAR(128) NOT NULL,
            source_type VARCHAR(16) NOT NULL CHECK (source_type IN ('delivery','turn')),
            source_id VARCHAR(128) NOT NULL,
            backend TEXT NOT NULL,
            conversation_token TEXT NOT NULL,
            reply_to BIGINT,
            state VARCHAR(16) NOT NULL DEFAULT 'PENDING'
                CHECK (state IN ('PENDING','SENDING','SENT','UNCERTAIN')),
            last_error TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            next_check_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """,
    "recall_evidence_ledgers": """
        CREATE TABLE recall_evidence_ledgers (
            handle_sha256 CHAR(64) PRIMARY KEY,
            bot_id VARCHAR(128) NOT NULL,
            user_id VARCHAR(128) NOT NULL,
            session_id VARCHAR(128) NOT NULL,
            coverage JSONB NOT NULL CHECK (jsonb_typeof(coverage) = 'object'),
            entries JSONB NOT NULL CHECK (jsonb_typeof(entries) = 'array'),
            omitted INTEGER NOT NULL DEFAULT 0 CHECK (omitted >= 0),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            expires_at TIMESTAMPTZ NOT NULL
        )
    """,
    "history_read_cursors": """
        CREATE TABLE history_read_cursors (
            bot_id VARCHAR(128) NOT NULL,
            user_id VARCHAR(128) NOT NULL,
            cursor_ts DOUBLE PRECISION,
            cursor_message_id TEXT,
            processed_rows_total BIGINT NOT NULL DEFAULT 0,
            last_run_at TIMESTAMPTZ,
            last_coverage JSONB,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (bot_id, user_id),
            CHECK ((cursor_ts IS NULL) = (cursor_message_id IS NULL))
        )
    """,
    "guidance_proposals": """
        CREATE TABLE guidance_proposals (
            id BIGSERIAL PRIMARY KEY,
            user_id VARCHAR(128) NOT NULL,
            guidance_key VARCHAR(255) NOT NULL,
            base_version INTEGER,
            base_version_row_id BIGINT,
            proposed_body TEXT NOT NULL,
            diff TEXT NOT NULL,
            reason TEXT NOT NULL,
            evidence_json JSONB NOT NULL,
            status VARCHAR(16) NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'approved', 'rejected', 'stale')),
            proposed_by VARCHAR(128) NOT NULL,
            decided_by VARCHAR(128),
            decided_at TIMESTAMPTZ,
            result_version_row_id BIGINT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """,
    "guidance_run_receipts": """
        CREATE TABLE guidance_run_receipts (
            id BIGSERIAL PRIMARY KEY,
            bot_id VARCHAR(128) NOT NULL,
            user_id VARCHAR(128) NOT NULL,
            guidance_key VARCHAR(255) NOT NULL,
            guidance_version INTEGER,
            guidance_version_row_id BIGINT,
            body_sha256 CHAR(64),
            cursor_before_ts DOUBLE PRECISION,
            cursor_before_id TEXT,
            cursor_after_ts DOUBLE PRECISION,
            cursor_after_id TEXT,
            consumed_count INTEGER,
            status VARCHAR(16) NOT NULL DEFAULT 'started'
                CHECK (status IN ('started', 'committed', 'failed')),
            started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            finished_at TIMESTAMPTZ
        )
    """,
}

# Columns that came after each table's first release, with the default they keep.
ADDED_COLUMNS = {
    "message_routes": {"ranking_json": ("JSONB", None)},
    "chat_pending_questions": {
        "origin_harness": ("VARCHAR(32) NOT NULL DEFAULT 'claude'", "'claude'::character varying"),
        "answer_json": ("TEXT", None),
        "answered_turn_id": ("VARCHAR(128)", None),
        "live_deadline": ("TIMESTAMPTZ", None),
    },
    "talk_reply_subscriptions": {"next_check_at": ("TIMESTAMPTZ NOT NULL DEFAULT now()", "now()")},
}

INDEXES = {
    "ix_message_routes_pending": "ON message_routes (selected_bot_id) WHERE state = 'queued'",
    "ix_bridge_run_accepts_accepted_at": "ON bridge_run_accepts (accepted_at)",
    "ix_chat_pending_questions_created_at": "ON chat_pending_questions (created_at)",
    "ix_chat_pending_questions_bot_id": "ON chat_pending_questions (bot_id)",
    "ix_chat_pending_questions_user_id": "ON chat_pending_questions (user_id)",
    "ix_chat_pending_questions_turn_id": "ON chat_pending_questions (turn_id)",
    "ix_chat_pending_questions_trigger_message_id": "ON chat_pending_questions (trigger_message_id)",
    "ix_chat_pending_questions_status": "ON chat_pending_questions (status)",
    "ix_pending_questions_bot_status_created":
        "ON chat_pending_questions (bot_id, user_id, status, created_at DESC)",
    "ix_talk_reply_subscriptions_ready": "ON talk_reply_subscriptions (next_check_at) WHERE state = 'PENDING'",
    "recall_evidence_ledgers_expires_idx": "ON recall_evidence_ledgers (expires_at)",
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0034_turn_side_tables inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_relations(conn, TABLES)
    for table, columns in ADDED_COLUMNS.items():
        ensure_columns(conn, table, columns)
    ensure_relations(conn, {name: f"CREATE INDEX {name} {target}" for name, target in INDEXES.items()})


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
