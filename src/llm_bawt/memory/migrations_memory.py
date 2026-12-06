"""Memory/history schema migrations for llm-bawt.

Split out of ``migrations.py`` (TASK-553). These migrations touch the
per-bot message tables and the shared ``sessions`` table: the
``recalled_history`` column and the ``sessions`` backfill from historical
message rows.

The public ``migrations`` facade re-exports every function here, so
``from llm_bawt.memory.migrations import backfill_sessions`` keeps working.
"""

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def add_recalled_history_column(backend: Any, dry_run: bool = False) -> dict:
    """Add recalled_history boolean column to message tables if missing.

    This column tracks messages that were re-inserted into context via the
    history recall tool. Future summarization passes should skip these
    to avoid creating duplicate summaries.

    Args:
        backend: PostgreSQLMemoryBackend instance
        dry_run: If True, only report what would be done

    Returns:
        Dict with migration statistics
    """
    from sqlalchemy import text

    table_name = backend._messages_table_name

    with backend.engine.connect() as conn:
        # Check if column already exists
        check_sql = text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = :table_name AND column_name = 'recalled_history'
        """)
        exists = conn.execute(check_sql, {"table_name": table_name}).fetchone()
        if exists:
            logger.debug(f"recalled_history column already exists on {table_name}")
            return {"added": False, "already_exists": True}

        if dry_run:
            logger.debug(f"[DRY RUN] Would add recalled_history column to {table_name}")
            return {"added": False, "dry_run": True}

        alter_sql = text(f"""
            ALTER TABLE {table_name}
            ADD COLUMN recalled_history BOOLEAN DEFAULT FALSE
        """)
        conn.execute(alter_sql)
        conn.commit()
        logger.debug(f"Added recalled_history column to {table_name}")
        return {"added": True}


def backfill_sessions(
    backend: Any,
    dry_run: bool = False,
) -> dict:
    """Backfill the shared `sessions` table from existing message history.

    Scans every `*_messages` table in the database, finds each distinct
    session_id, and inserts a corresponding session row with started_at /
    ended_at inferred from MIN/MAX message timestamps. The bot_id is
    derived from the table name prefix (`{bot_id}_messages`).

    Sessions backfilled this way are marked `status='archived'` since
    they predate the new tracking — there's no live process holding them
    open. Existing rows are left alone (ON CONFLICT DO NOTHING).

    Args:
        backend: PostgreSQLMemoryBackend instance — only used for the engine.
        dry_run: If True, only report what would be done.

    Returns:
        Dict with counts: {scanned_tables, distinct_sessions,
        inserted, skipped, dry_run}.
    """
    from sqlalchemy import text
    from datetime import datetime, timezone

    inserted = 0
    skipped = 0
    distinct_sessions = 0

    with backend.engine.connect() as conn:
        # Preview must not create/alter tables or migrate existing sessions.
        if not dry_run:
            _prepare_sessions(conn)

        # Discover all *_messages tables. Excludes *_forgotten_messages by
        # requiring the suffix to be _messages exactly.
        tables_sql = text("""
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
              AND table_name LIKE '%\\_messages' ESCAPE '\\'
              AND table_name NOT LIKE '%\\_forgotten\\_messages' ESCAPE '\\'
        """)
        tables = [row.table_name for row in conn.execute(tables_sql).fetchall()]
        logger.debug(f"Found {len(tables)} message tables: {tables}")

        for table_name in tables:
            # Bot id is the part before "_messages"
            if not table_name.endswith("_messages"):
                continue
            bot_id = table_name[: -len("_messages")]

            # Find distinct session_ids and their time ranges. Skip rows
            # where session_id is NULL — those messages had no session.
            sessions_sql = text(f"""
                SELECT
                    session_id,
                    MIN(timestamp) AS first_ts,
                    MAX(timestamp) AS last_ts,
                    COUNT(*) AS msg_count
                FROM {table_name}
                WHERE session_id IS NOT NULL
                GROUP BY session_id
            """)
            rows = conn.execute(sessions_sql).fetchall()
            logger.debug(
                f"Bot {bot_id}: {len(rows)} distinct session(s) in {table_name}"
            )

            for row in rows:
                distinct_sessions += 1
                if dry_run:
                    skipped += 1
                    continue

                # Convert UNIX timestamps (seconds) to datetimes.
                started_at = datetime.fromtimestamp(
                    row.first_ts, tz=timezone.utc
                )
                ended_at = datetime.fromtimestamp(
                    row.last_ts, tz=timezone.utc
                )

                # TASK-250 (review finding): an archived row must carry its
                # archival timestamp — use the inferred ended_at.
                insert_sql = text("""
                    INSERT INTO sessions
                        (id, bot_id, started_at, ended_at, archived_at, status,
                         session_metadata)
                    VALUES
                        (:id, :bot_id, :started_at, :ended_at, :ended_at,
                         'archived', CAST(:metadata AS jsonb))
                    ON CONFLICT (id) DO NOTHING
                """)
                metadata_json = json.dumps({
                    "backfilled": True,
                    "message_count": int(row.msg_count),
                })
                result = conn.execute(insert_sql, {
                    "id": row.session_id,
                    "bot_id": bot_id,
                    "started_at": started_at,
                    "ended_at": ended_at,
                    "metadata": metadata_json,
                })
                if result.rowcount and result.rowcount > 0:
                    inserted += 1
                else:
                    skipped += 1

            if not dry_run:
                conn.commit()

    return {
        "scanned_tables": len(tables) if 'tables' in locals() else 0,
        "distinct_sessions": distinct_sessions,
        "inserted": inserted,
        "skipped": skipped,
        "dry_run": dry_run,
    }


def _prepare_sessions(conn) -> None:
    """Bootstrap and migrate session schema only for an executing backfill."""
    from sqlalchemy import text

    conn.execute(text("""
        CREATE TABLE IF NOT EXISTS sessions (
            id VARCHAR(36) PRIMARY KEY,
            bot_id VARCHAR(64) NOT NULL,
            started_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            ended_at TIMESTAMP,
            archived_at TIMESTAMP,
            status VARCHAR(16) NOT NULL DEFAULT 'active',
            session_metadata JSONB
        )
    """))
    conn.execute(text("""
        ALTER TABLE sessions ADD COLUMN IF NOT EXISTS user_id VARCHAR(64)
    """))
    conn.execute(text("""
        ALTER TABLE sessions ADD COLUMN IF NOT EXISTS archived_at TIMESTAMP
    """))
    conn.execute(text("""
        UPDATE sessions
        SET status = 'archived',
            archived_at = COALESCE(archived_at, ended_at)
        WHERE status = 'completed'
    """))
    conn.execute(text("""
        UPDATE sessions
        SET archived_at = ended_at
        WHERE status = 'archived'
          AND archived_at IS NULL
          AND ended_at IS NOT NULL
    """))
    conn.execute(text("""
        CREATE INDEX IF NOT EXISTS idx_sessions_bot_started
        ON sessions(bot_id, started_at)
    """))
    conn.execute(text("""
        CREATE INDEX IF NOT EXISTS idx_sessions_status
        ON sessions(status)
    """))
    conn.commit()
