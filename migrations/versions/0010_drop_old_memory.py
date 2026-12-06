"""Drop the retired long-term memory system's data (TASK-2875).

The old extracted-memory system is gone from the code: its ``memories``
parent (with every ``memories_p_*`` partition), its scheduled jobs and their
run history, its runtime settings, its extraction/maintenance prompts and the
extraction-only ``messages.processed``, ``forgotten_messages.processed`` and
``prompt_schedules.extract_memory`` columns are removed here. Companion
memory, summaries, profiles, working memory and the
``memory_ownership_activations`` markers are untouched; the ``jobtype`` enum
keeps its labels. Idempotent: every statement tolerates an already-clean
database. No backup by request; downgrade restores nothing.

Revision ID: 0010_drop_old_memory
Revises: 0009_drop_gate_custody_columns
Create Date: 2026-12-06
"""

from __future__ import annotations

from alembic import context, op

revision = "0010_drop_old_memory"
down_revision = "0009_drop_gate_custody_columns"
branch_labels = None
depends_on = None

_JOB_TYPES = ("MEMORY_EXTRACTION", "MEMORY_CONSOLIDATION", "MEMORY_DECAY")
_SETTING_KEYS = (
    "memory_system_enabled",
    "memory_n_results",
    "memory_min_relevance",
    "memory_dedup_similarity",
    "memory_embedding_repair_mode",
)
_PROMPT_PATTERNS = ("memory.extraction.%", "memory.maintenance.%")


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0010_drop_old_memory inspects the live catalog; run it online, not with --sql")
    from sqlalchemy import inspect, text

    conn = op.get_bind()
    tables = set(inspect(conn).get_table_names())

    # CASCADE drops every attached memories_p_* partition with the parent.
    op.execute("DROP TABLE IF EXISTS memories CASCADE")
    # Detached leftovers would otherwise trip the orphan-partition check.
    for (name,) in conn.execute(text(
        "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace "
        "WHERE n.nspname=current_schema() AND c.relkind IN ('r','p') "
        "AND c.relname LIKE 'memories\\_p\\_%'"
    )).all():
        op.execute(f'DROP TABLE IF EXISTS "{name}" CASCADE')

    if "scheduled_jobs" in tables:
        job_filter = "SELECT id::text FROM scheduled_jobs WHERE job_type::text = ANY(:types)"
        params = {"types": list(_JOB_TYPES)}
        if "job_runs" in tables:
            conn.execute(text(f"DELETE FROM job_runs WHERE job_id IN ({job_filter})"), params)
        conn.execute(text("DELETE FROM scheduled_jobs WHERE job_type::text = ANY(:types)"), params)
        # Summarization no longer extracts facts; its strict parameters would
        # reject the two retired extraction controls.
        conn.execute(text("""
            UPDATE scheduled_jobs
            SET config_json = ((config_json::jsonb) - 'min_importance' - 'profile_enabled')::text
            WHERE job_type::text = 'HISTORY_SUMMARIZATION'
              AND config_json IS NOT NULL AND config_json LIKE '{%'
              AND (config_json::jsonb) ?| array['min_importance', 'profile_enabled']
        """))

    if "runtime_settings" in tables:
        conn.execute(text("DELETE FROM runtime_settings WHERE key = ANY(:keys)"),
                     {"keys": list(_SETTING_KEYS)})

    # Extraction-only columns. A parent drop cascades to every partition and
    # takes its idx_messages_processed index with it.
    for table, column in (("messages", "processed"), ("forgotten_messages", "processed"),
                          ("prompt_schedules", "extract_memory")):
        if table in tables:
            op.execute(f"ALTER TABLE {table} DROP COLUMN IF EXISTS {column}")

    for table in ("prompt_template_versions", "prompt_templates"):
        if table in tables:
            conn.execute(text(f"DELETE FROM {table} WHERE key LIKE :a OR key LIKE :b"),
                         {"a": _PROMPT_PATTERNS[0], "b": _PROMPT_PATTERNS[1]})


def downgrade() -> None:
    # The dropped data is intentionally gone; prior source recreates an empty
    # memories parent through its runtime bootstrap.
    pass
