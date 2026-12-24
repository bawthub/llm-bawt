"""Uploaded and generated media, saved spoken replies and the GPU handoff ledger.

Takes these tables over from the runtime bootstrap (TASK-3977). A fresh
database gets them complete. On an existing one only what is missing is added,
so a database the previous release ran on needs no DDL.

Revision ID: 0025_media
Revises: 0024_approvals
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0025_media"
down_revision = "0024_approvals"
branch_labels = None
depends_on = None

SOURCE_CHECK = (
    "CONSTRAINT media_assets_source_check"
    " CHECK (source IN ('chat_upload', 'tool_generated', 'agent_attachment', 'tts_response'))")

TABLES = {
    "media_assets": f"""
        CREATE TABLE media_assets (
            id TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL,
            mime_type TEXT NOT NULL,
            original_mime_type TEXT,
            size_bytes INTEGER NOT NULL,
            width INTEGER,
            height INTEGER,
            kind TEXT NOT NULL DEFAULT 'image',
            filename TEXT,
            storage_key TEXT,
            source TEXT NOT NULL,
            owner_user_id TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            last_used_at TIMESTAMPTZ,
            expires_at TIMESTAMPTZ,
            caption TEXT,
            caption_status TEXT,
            caption_attempts INTEGER NOT NULL DEFAULT 0,
            caption_claimed_at TIMESTAMPTZ,
            {SOURCE_CHECK}
        )
    """,
    "media_generations": """
        CREATE TABLE media_generations (
            id TEXT PRIMARY KEY,
            status TEXT NOT NULL DEFAULT 'pending',
            media_type TEXT NOT NULL DEFAULT 'video',
            prompt TEXT NOT NULL,
            revised_prompt TEXT,
            original_prompt TEXT,
            negative_prompt TEXT,
            provider TEXT NOT NULL DEFAULT 'xai',
            model TEXT NOT NULL DEFAULT 'grok-imagine-video',
            aspect_ratio TEXT DEFAULT '16:9',
            duration REAL,
            actual_duration REAL,
            resolution TEXT DEFAULT '720p',
            width INTEGER,
            height INTEGER,
            file_path TEXT,
            thumbnail_path TEXT,
            file_size_bytes BIGINT,
            mime_type TEXT,
            provider_job_id TEXT,
            source_image_hash TEXT,
            error TEXT,
            progress INTEGER DEFAULT 0,
            created_at TIMESTAMPTZ DEFAULT now(),
            completed_at TIMESTAMPTZ
        )
    """,
    "response_audio": """
        CREATE TABLE response_audio (
            id TEXT PRIMARY KEY,
            turn_id TEXT NOT NULL UNIQUE,
            assistant_message_id TEXT UNIQUE,
            bot_id TEXT NOT NULL,
            session_id TEXT,
            owner_user_id TEXT NOT NULL,
            status TEXT NOT NULL,
            media_asset_id TEXT,
            duration_ms INTEGER,
            size_bytes INTEGER,
            lease_token TEXT,
            lease_expires_at TIMESTAMPTZ,
            error TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT response_audio_status_check
                CHECK (status IN ('recording', 'finalized', 'partial', 'failed'))
        )
    """,
    "gpu_handoff_state": """
        CREATE TABLE gpu_handoff_state (
            id SERIAL PRIMARY KEY,
            owner VARCHAR(32) NOT NULL,
            phase VARCHAR(32) NOT NULL,
            generation INTEGER NOT NULL,
            offer_hash VARCHAR(64),
            offer_user VARCHAR(128),
            offer_target VARCHAR(32),
            offer_expires DOUBLE PRECISION,
            actions TEXT,
            next_action INTEGER NOT NULL,
            pending_action VARCHAR(128),
            last_job_id VARCHAR(128),
            last_error TEXT,
            tts_restart_key VARCHAR(160),
            reconcile_key VARCHAR(160)
        )
    """,
    "gpu_handoff_plans": """
        CREATE TABLE gpu_handoff_plans (
            generation SERIAL PRIMARY KEY,
            plan_json TEXT NOT NULL,
            voice_lease VARCHAR(32)
        )
    """,
    "gpu_handoff_video_jobs": """
        CREATE TABLE gpu_handoff_video_jobs (
            id VARCHAR(32) PRIMARY KEY,
            generation INTEGER NOT NULL
        )
    """,
    "gpu_handoff_resolved_video_jobs": """
        CREATE TABLE gpu_handoff_resolved_video_jobs (
            id VARCHAR(32) PRIMARY KEY,
            claim_generation INTEGER NOT NULL,
            owner_generation INTEGER NOT NULL,
            reviewed_by VARCHAR(128) NOT NULL,
            outcome VARCHAR(32) NOT NULL,
            evidence TEXT NOT NULL,
            observations_json TEXT NOT NULL,
            resolved_at DOUBLE PRECISION NOT NULL
        )
    """,
    "gpu_video_calibrations": """
        CREATE TABLE gpu_video_calibrations (
            generation SERIAL PRIMARY KEY,
            job_id VARCHAR(32) NOT NULL UNIQUE,
            measurement_json TEXT
        )
    """,
}

# Columns that came after each table's first release. ``last_used_at`` is 0019's.
ADDED_COLUMNS = {
    "media_assets": {
        "kind": "TEXT NOT NULL DEFAULT 'image'",
        "filename": "TEXT",
        "storage_key": "TEXT",
        "caption": "TEXT",
        "caption_status": "TEXT",
        "caption_attempts": "INTEGER NOT NULL DEFAULT 0",
        "caption_claimed_at": "TIMESTAMPTZ",
    },
    "media_generations": {"original_prompt": "TEXT", "negative_prompt": "TEXT"},
    "gpu_handoff_state": {"tts_restart_key": "VARCHAR(160)", "reconcile_key": "VARCHAR(160)"},
}

INDEXES = {
    # Named slots and immutable assets can hold the same bytes; only immutable ones are deduplicated.
    "idx_media_assets_immutable_sha": "UNIQUE INDEX {} ON media_assets (sha256) WHERE storage_key IS NULL",
    "idx_media_assets_storage_key": "UNIQUE INDEX {} ON media_assets (storage_key)",
    "idx_media_assets_caption_queue":
        "INDEX {} ON media_assets (created_at) WHERE caption_status IN ('pending', 'running')",
    "idx_media_assets_owner_created": "INDEX {} ON media_assets (owner_user_id, created_at DESC)",
    "idx_media_assets_expires_at": "INDEX {} ON media_assets (expires_at) WHERE expires_at IS NOT NULL",
    **{f"idx_media_generations_{column}": f"INDEX {{}} ON media_generations ({column})"
       for column in ("status", "media_type", "created_at", "provider_job_id")},
    "idx_response_audio_owner": "INDEX {} ON response_audio (owner_user_id, created_at DESC)",
    "idx_response_audio_asset": "INDEX {} ON response_audio (media_asset_id)",
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0025_media inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    created = ensure_relations(conn, TABLES)
    for table, columns in ADDED_COLUMNS.items():
        if table not in created:
            ensure_columns(conn, table, {name: (sql_type, None) for name, sql_type in columns.items()})
    ensure_relations(conn, {name: "CREATE " + target.format(name) for name, target in INDEXES.items()})
    _replace_old_asset_rules(conn)
    _widen_offer_target(conn)


def _replace_old_asset_rules(conn) -> None:
    """Drop the old one-row-per-content rule and let spoken replies be saved."""
    rules = dict(conn.execute(text(
        "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint"
        " WHERE conrelid = to_regclass('media_assets')")).tuples().all())
    if "media_assets_sha256_key" in rules:
        conn.execute(text("ALTER TABLE media_assets DROP CONSTRAINT media_assets_sha256_key"))
    if "tts_response" not in rules.get("media_assets_source_check", "tts_response"):
        conn.execute(text(
            f"ALTER TABLE media_assets DROP CONSTRAINT media_assets_source_check, ADD {SOURCE_CHECK}"))


def _widen_offer_target(conn) -> None:
    """It was varchar(16) once, and "video_calibration" is 17 characters."""
    width = conn.execute(text(
        "SELECT atttypmod - 4 FROM pg_attribute"
        " WHERE attrelid = to_regclass('gpu_handoff_state') AND attname = 'offer_target'")).scalar_one()
    if 0 < width < 32:
        conn.execute(text("ALTER TABLE gpu_handoff_state ALTER COLUMN offer_target TYPE VARCHAR(32)"))


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
