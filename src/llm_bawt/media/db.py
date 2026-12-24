"""PostgreSQL database operations for the media_generations table.

No binary data is stored -- only metadata. Migration 0025 owns the table.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import text

from ..service.commit_wake import notify_in_transaction
from ..utils.config import Config

logger = logging.getLogger(__name__)

TABLE_NAME = "media_generations"


def _build_engine(config: Config):
    """Return the process-wide shared SQLAlchemy engine (TASK-202).

    Every Store in llm-bawt connects to the same Postgres database, so
    they all share one engine + connection pool — see
    ``llm_bawt.utils.db.get_shared_engine``.
    """
    from ..utils.db import get_shared_engine
    return get_shared_engine(config)


class MediaGenerationStore:
    """CRUD operations for the media_generations table."""

    def __init__(self, config: Config):
        self.engine = _build_engine(config)

    # ------------------------------------------------------------------
    # Insert
    # ------------------------------------------------------------------

    def insert(self, row: dict[str, Any]) -> None:
        """Insert a new generation record."""
        columns = ", ".join(row.keys())
        placeholders = ", ".join(f":{k}" for k in row.keys())
        sql = text(f"INSERT INTO {TABLE_NAME} ({columns}) VALUES ({placeholders})")

        with self.engine.connect() as conn:
            conn.execute(sql, row)
            notify_in_transaction(conn)
            conn.commit()

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update(self, gen_id: str, updates: dict[str, Any]) -> bool:
        """Update fields on an existing generation record.

        Returns True if a row was updated.
        """
        if not updates:
            return False

        set_clauses = ", ".join(f"{k} = :{k}" for k in updates.keys())
        sql = text(f"UPDATE {TABLE_NAME} SET {set_clauses} WHERE id = :_id")
        params = {**updates, "_id": gen_id}

        with self.engine.connect() as conn:
            result = conn.execute(sql, params)
            notify_in_transaction(conn)
            conn.commit()
            return result.rowcount > 0

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_by_id(self, gen_id: str) -> dict[str, Any] | None:
        """Fetch a single generation by ID."""
        sql = text(f"SELECT * FROM {TABLE_NAME} WHERE id = :id")
        with self.engine.connect() as conn:
            row = conn.execute(sql, {"id": gen_id}).mappings().first()
            return dict(row) if row else None

    def get_by_provider_job_id(self, provider_job_id: str) -> dict[str, Any] | None:
        """Fetch a generation by its provider job ID."""
        sql = text(f"SELECT * FROM {TABLE_NAME} WHERE provider_job_id = :pjid")
        with self.engine.connect() as conn:
            row = conn.execute(sql, {"pjid": provider_job_id}).mappings().first()
            return dict(row) if row else None

    def unfinished(self) -> list[dict[str, Any]]:
        """Generations still open, or marked completed without a stored file."""
        sql = text(f"SELECT * FROM {TABLE_NAME} WHERE status IN ('pending', 'processing') "
                   "OR (status = 'completed' AND file_path IS NULL) ORDER BY created_at")
        with self.engine.connect() as conn:
            return [dict(row) for row in conn.execute(sql).mappings()]

    def list_generations(
        self,
        media_type: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """List generations with optional filtering and pagination.

        Returns (rows, total_count).
        """
        where = ""
        params: dict[str, Any] = {"limit": limit, "offset": offset}

        if media_type:
            where = "WHERE media_type = :media_type"
            params["media_type"] = media_type

        count_sql = text(f"SELECT COUNT(*) FROM {TABLE_NAME} {where}")
        list_sql = text(
            f"SELECT * FROM {TABLE_NAME} {where} "
            f"ORDER BY created_at DESC LIMIT :limit OFFSET :offset"
        )

        with self.engine.connect() as conn:
            total = conn.execute(count_sql, params).scalar() or 0
            rows = conn.execute(list_sql, params).mappings().all()
            return [dict(r) for r in rows], total

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete(self, gen_id: str) -> bool:
        """Delete a generation record. Returns True if deleted."""
        sql = text(f"DELETE FROM {TABLE_NAME} WHERE id = :id")
        with self.engine.connect() as conn:
            result = conn.execute(sql, {"id": gen_id})
            notify_in_transaction(conn)
            conn.commit()
            return result.rowcount > 0
