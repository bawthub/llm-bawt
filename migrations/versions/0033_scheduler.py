"""Scheduled jobs, their runs, and the prompts bots and people schedule.

Takes these tables over from the runtime bootstrap (TASK-3977). A fresh
database gets them complete. On an existing one only what is missing is added.

A new ``JobType`` needs its own revision that adds the label to ``jobtype``.

Revision ID: 0033_scheduler
Revises: 0032_bot_dreams
Create Date: 2026-12-24
"""

from __future__ import annotations

from uuid import NAMESPACE_URL, uuid5

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0033_scheduler"
down_revision = "0032_bot_dreams"
branch_labels = None
depends_on = None

ENUMS = {
    "jobstatus": ("PENDING", "RUNNING", "SUCCESS", "FAILED", "SKIPPED"),
    "jobtype": (
        "PROFILE_MAINTENANCE", "HISTORY_SUMMARIZATION", "MEDIA_GC", "TOOL_RESULT_GC", "HARNESS_VERSION_CHECK",
        "PLAYGROUND_EXPIRY", "SEND_PROMPT", "IDLE_CONTEXT_RESET", "THREAD_AUTO_ARCHIVE", "GUIDANCE_RUN",
        "DREAMS",
    ),
}

TABLES = {
    "scheduled_jobs": """
        CREATE TABLE scheduled_jobs (
            id VARCHAR PRIMARY KEY,
            job_type jobtype NOT NULL,
            bot_id VARCHAR NOT NULL,
            enabled BOOLEAN NOT NULL,
            interval_minutes INTEGER NOT NULL,
            last_run_at TIMESTAMPTZ,
            next_run_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ,
            config_json TEXT
        )
    """,
    "job_runs": """
        CREATE TABLE job_runs (
            id VARCHAR PRIMARY KEY,
            job_id VARCHAR NOT NULL REFERENCES scheduled_jobs (id),
            bot_id VARCHAR NOT NULL,
            status jobstatus NOT NULL,
            started_at TIMESTAMPTZ,
            finished_at TIMESTAMPTZ,
            duration_ms INTEGER,
            result_json TEXT,
            error_message TEXT
        )
    """,
    "prompt_schedules": """
        CREATE TABLE prompt_schedules (
            job_id VARCHAR PRIMARY KEY REFERENCES scheduled_jobs (id),
            owner_user_id VARCHAR NOT NULL,
            creator_bot_id VARCHAR,
            name VARCHAR(120) NOT NULL CHECK (length(trim(name)) BETWEEN 1 AND 120),
            description TEXT NOT NULL,
            prompt TEXT NOT NULL CHECK (length(trim(prompt)) BETWEEN 1 AND 100000),
            task_id VARCHAR,
            task_owner_bot_id VARCHAR,
            requested_model VARCHAR,
            target_mode VARCHAR NOT NULL DEFAULT 'specific',
            candidate_bot_ids JSON,
            create_request_hash VARCHAR,
            timing_json JSON NOT NULL,
            clear_context BOOLEAN NOT NULL,
            augment_memory BOOLEAN NOT NULL,
            dedicated_session_id VARCHAR,
            missed_policy VARCHAR NOT NULL CHECK (missed_policy IN ('skip','run_latest')),
            misfire_grace_seconds INTEGER NOT NULL CHECK (misfire_grace_seconds BETWEEN 60 AND 604800),
            lifecycle VARCHAR NOT NULL CHECK (lifecycle IN ('active','paused','completed','cancelled')),
            revision INTEGER NOT NULL CHECK (revision > 0),
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            cancelled_at TIMESTAMPTZ
        )
    """,
    "prompt_occurrences": """
        CREATE TABLE prompt_occurrences (
            run_id VARCHAR PRIMARY KEY REFERENCES job_runs (id),
            job_id VARCHAR NOT NULL REFERENCES scheduled_jobs (id),
            occurrence_key VARCHAR NOT NULL,
            scheduled_for TIMESTAMPTZ NOT NULL,
            kind VARCHAR NOT NULL CHECK (kind IN ('scheduled','manual')),
            schedule_revision INTEGER NOT NULL,
            snapshot_json JSON NOT NULL,
            session_id VARCHAR,
            delivery_id VARCHAR UNIQUE,
            state VARCHAR NOT NULL CHECK (state IN
                ('pending','queued','running','succeeded','failed','skipped','cancelled','unknown')),
            main_notice_json JSON,
            main_notice_turn_id VARCHAR,
            enqueue_attempts INTEGER NOT NULL,
            last_error TEXT,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            CONSTRAINT uq_prompt_occurrence_key UNIQUE (job_id, occurrence_key)
        )
    """,
}

# Columns that came after each table's first release, with the default they keep.
ADDED_COLUMNS = {
    "prompt_schedules": {
        "target_mode": ("VARCHAR NOT NULL DEFAULT 'specific'", "'specific'::character varying"),
        "candidate_bot_ids": ("JSON", None),
        "creator_bot_id": ("VARCHAR", None),
        "task_id": ("VARCHAR", None),
        "task_owner_bot_id": ("VARCHAR", None),
    },
    "prompt_occurrences": {
        "main_notice_json": ("JSON", None),
        "main_notice_turn_id": ("VARCHAR", None),
    },
}

INDEXES = {
    "ix_scheduled_jobs_job_type": "INDEX {} ON scheduled_jobs (job_type)",
    "ix_scheduled_jobs_bot_id": "INDEX {} ON scheduled_jobs (bot_id)",
    "ix_job_runs_job_id": "INDEX {} ON job_runs (job_id)",
    "ix_job_runs_bot_id": "INDEX {} ON job_runs (bot_id)",
    "ix_job_runs_unfinished": "INDEX {} ON job_runs (started_at) WHERE finished_at IS NULL",
    "ix_prompt_schedules_owner_user_id": "INDEX {} ON prompt_schedules (owner_user_id)",
    "ix_prompt_schedules_owner_lifecycle": "INDEX {} ON prompt_schedules (owner_user_id, lifecycle)",
    "ix_prompt_occurrences_job_id": "INDEX {} ON prompt_occurrences (job_id)",
    "ix_prompt_occurrences_state": "INDEX {} ON prompt_occurrences (state)",
    "ix_prompt_occurrences_job_created": "INDEX {} ON prompt_occurrences (job_id, created_at)",
    "uq_prompt_occurrences_active":
        "UNIQUE INDEX {} ON prompt_occurrences (job_id) WHERE state IN ('pending','queued','running')",
}


def ensure_enums(conn) -> None:
    for name, labels in ENUMS.items():
        if conn.execute(text("SELECT to_regtype(:name)"), {"name": name}).scalar_one() is None:
            conn.execute(text(f"CREATE TYPE {name} AS ENUM ({', '.join(repr(label) for label in labels)})"))
            continue
        present = set(conn.execute(text(
            "SELECT enumlabel FROM pg_enum WHERE enumtypid = to_regtype(:name)"), {"name": name}).scalars())
        for label in labels:
            if label not in present:
                conn.execute(text(f"ALTER TYPE {name} ADD VALUE '{label}'"))


def name_wakeup_creators(conn) -> None:
    """Fill in who set each wake-up made before the creator was recorded.

    Those wake-ups are named ``wakeup:<bot>:<nonce>:...`` and their id is derived
    from the same bot and nonce. Anyone can work that id out, so it says nothing
    about newer rows: run this only while adding the column.
    """
    rows = conn.execute(text(
        "SELECT job_id, owner_user_id, name FROM prompt_schedules WHERE name LIKE 'wakeup:%'")).all()
    for job_id, owner, name in rows:
        _, bot, nonce, *_ = [*name.split(":", 3), "", ""]
        key = uuid5(NAMESPACE_URL, f"schedule_wakeup:{bot}:{nonce}")
        if bot and nonce and job_id == str(uuid5(NAMESPACE_URL, f"prompt-schedule:{owner}:{key}")):
            conn.execute(text("UPDATE prompt_schedules SET creator_bot_id = :bot WHERE job_id = :id"),
                         {"bot": bot, "id": job_id})


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0033_scheduler inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_enums(conn)
    ensure_relations(conn, TABLES)
    added = [ddl for table, columns in ADDED_COLUMNS.items() for ddl in ensure_columns(conn, table, columns)]
    ensure_relations(conn, {name: "CREATE " + target.format(name) for name, target in INDEXES.items()})
    if any("ADD COLUMN IF NOT EXISTS creator_bot_id " in ddl for ddl in added):
        name_wakeup_creators(conn)
    # Schedules paused or cancelled by early releases kept their next run time.
    conn.execute(text("""
        UPDATE scheduled_jobs SET next_run_at = NULL
        WHERE next_run_at IS NOT NULL
          AND id IN (SELECT job_id FROM prompt_schedules WHERE lifecycle <> 'active')
    """))


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
