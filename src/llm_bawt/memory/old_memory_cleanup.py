"""Drop the retired long-term memory system's data (TASK-2875).

One idempotent cleanup shared by Alembic revision ``0010_drop_old_memory`` and
the runtime bootstrap of unstamped databases, so the two paths cannot diverge.
It removes the ``memories`` parent with every ``memories_p_*`` partition, the
retired scheduled jobs and their runs, runtime settings and prompts, and the
extraction-only columns. Companion memory, summaries, profiles and working
memory are untouched. No backup by request.
"""

from __future__ import annotations

import logging

from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import OperationalError

from ..utils.schema import LOCK_NOT_AVAILABLE, SchemaBootstrapGuard, drop_columns

logger = logging.getLogger(__name__)

REVISION = "0010_drop_old_memory"

JOB_TYPES = ("MEMORY_EXTRACTION", "MEMORY_CONSOLIDATION", "MEMORY_DECAY")
SETTING_KEYS = (
    "memory_system_enabled",
    "memory_n_results",
    "memory_min_relevance",
    "memory_dedup_similarity",
    "memory_embedding_repair_mode",
)
PROMPT_PATTERNS = ("memory.extraction.%", "memory.maintenance.%")
# prompt_schedules first: its NOT NULL extract_memory blocks every new schedule.
RETIRED_COLUMNS = (
    ("prompt_schedules", "extract_memory"),
    ("forgotten_messages", "processed"),
    ("messages", "processed"),
)

_guard = SchemaBootstrapGuard()


def drop_old_memory(conn: Connection, *, lock_timeout: str = "5s") -> list[str]:
    """Run the cleanup on ``conn``; return the (table, column) pairs still present.

    Row deletions come first: the retired ``jobtype`` rows otherwise make every
    ``select(ScheduledJob)`` fail. Each DDL statement waits at most
    ``lock_timeout`` and is skipped on a lock timeout, so the caller decides
    whether a leftover column is fatal (the migration) or retried at the next
    start (the runtime bootstrap).
    """
    tables = set(inspect(conn).get_table_names())

    if "scheduled_jobs" in tables:
        job_filter = "SELECT id::text FROM scheduled_jobs WHERE job_type::text = ANY(:types)"
        params = {"types": list(JOB_TYPES)}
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
        conn.execute(text("DELETE FROM runtime_settings WHERE key = ANY(:keys)"), {"keys": list(SETTING_KEYS)})

    for table in ("prompt_template_versions", "prompt_templates"):
        if table in tables:
            conn.execute(text(f"DELETE FROM {table} WHERE key LIKE :a OR key LIKE :b"),
                         {"a": PROMPT_PATTERNS[0], "b": PROMPT_PATTERNS[1]})

    left: list[str] = []
    for table, column in RETIRED_COLUMNS:
        if table in tables:
            # A parent drop cascades to every partition and its index.
            dropped = drop_columns(conn, table, [column], lock_timeout=lock_timeout)
            if not dropped and column in {c["name"] for c in inspect(conn).get_columns(table)}:
                left.append(f"{table}.{column}")

    # CASCADE drops every attached memories_p_* partition with the parent;
    # detached leftovers would otherwise trip the orphan-partition check.
    names = (["memories"] if "memories" in tables else []) + [r[0] for r in conn.execute(text(
        "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace "
        "WHERE n.nspname=current_schema() AND c.relkind IN ('r','p') "
        "AND c.relname LIKE 'memories\\_p\\_%'"
    ))]
    previous = conn.execute(text("SELECT current_setting('lock_timeout')")).scalar_one()
    for name in names:
        savepoint = conn.begin_nested()
        try:
            conn.execute(text("SELECT set_config('lock_timeout', :v, true)"), {"v": lock_timeout})
            conn.execute(text(f'DROP TABLE IF EXISTS "{name}" CASCADE'))
        except OperationalError as exc:
            savepoint.rollback()  # also restores lock_timeout
            if getattr(exc.orig, "pgcode", None) != LOCK_NOT_AVAILABLE:
                raise
            logger.warning("old memory cleanup: %s is locked; the next start retries", name)
            left.append(name)
            continue
        savepoint.commit()
        conn.execute(text("SELECT set_config('lock_timeout', :v, true)"), {"v": previous})
    return left


def ensure_old_memory_dropped(engine: Engine | None) -> None:
    """Runtime path for unstamped databases; stamped ones get revision 0010."""
    if engine is None or engine.dialect.name != "postgresql":
        return
    from ..utils.alembic_state import owns

    if owns(engine, REVISION):
        return

    def _run(conn: Connection) -> None:
        left = drop_old_memory(conn)
        if left:
            logger.warning("old memory cleanup left %s; the next start retries", left)

    _guard.run(engine, "old-memory-cleanup", _run)
