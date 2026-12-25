"""PostgreSQL database operations for the media_generations table.

No binary data is stored -- only metadata. Migrations 0025 and 0045 own the table.

A picture a bot makes in chat is listed here too: its row points at the stored
picture (``asset_id``) and has no file of its own. Removing the row leaves the
picture in the chat; deleting the picture takes the row (TASK-4126).
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text

from ..service.commit_wake import notify_in_transaction
from ..utils.config import Config

logger = logging.getLogger(__name__)

TABLE_NAME = "media_generations"


def new_generation_id() -> str:
    return f"gen_{uuid.uuid4().hex[:20]}"


@dataclass(frozen=True)
class Viewer:
    """Who is asking, as far as it was proven. A private bot's pictures are
    only for it and its person; a caller that proved neither sees none of them.
    """

    bot: str | None = None
    user: str | None = None

    def may_see(self, row: dict[str, Any]) -> bool:
        private = row.get("private_bot_id")
        if not private:
            return True
        if self.bot:
            return private == self.bot
        return bool(self.user) and row.get("owner_user_id") == self.user

    def clause(self) -> tuple[str, dict[str, Any]]:
        """:meth:`may_see` as SQL."""
        if self.bot:
            return "(private_bot_id IS NULL OR private_bot_id = :viewer)", {"viewer": self.bot}
        if self.user:
            return "(private_bot_id IS NULL OR owner_user_id = :viewer)", {"viewer": self.user}
        return "private_bot_id IS NULL", {}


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

    def link_picture(self, asset: Any, *, prompt: str, provider: str, model: str,
                     revised_prompt: str | None = None, aspect_ratio: str | None = None,
                     resolution: str | None = None, turn_id: str | None = None) -> None:
        """List a picture a bot made. The same picture is listed once."""
        now = datetime.now(timezone.utc)
        row = {
            "id": new_generation_id(), "status": "completed", "progress": 100, "media_type": "image",
            "prompt": prompt, "revised_prompt": revised_prompt, "provider": provider, "model": model,
            "aspect_ratio": aspect_ratio, "resolution": resolution, "duration": None,
            "width": asset.width, "height": asset.height, "file_size_bytes": asset.size_bytes,
            "mime_type": asset.mime_type, "created_at": now, "completed_at": now,
            "asset_id": asset.id, "turn_id": turn_id,
            "private_bot_id": asset.private_bot_id, "owner_user_id": asset.owner_user_id,
        }
        sql = text(f"INSERT INTO {TABLE_NAME} ({', '.join(row)}) VALUES ({', '.join(f':{k}' for k in row)}) "
                   "ON CONFLICT (asset_id) DO NOTHING")
        with self.engine.begin() as conn:
            conn.execute(sql, row)
            notify_in_transaction(conn)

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
                   "OR (status = 'completed' AND file_path IS NULL AND asset_id IS NULL) ORDER BY created_at")
        with self.engine.connect() as conn:
            return [dict(row) for row in conn.execute(sql).mappings()]

    def list_generations(
        self,
        media_type: str | None = None,
        limit: int = 20,
        offset: int = 0,
        viewer: Viewer = Viewer(),
    ) -> tuple[list[dict[str, Any]], int]:
        """List generations with optional filtering and pagination.

        Returns (rows, total_count).
        """
        visible, viewer_params = viewer.clause()
        where = f"WHERE {visible}"
        params: dict[str, Any] = {"limit": limit, "offset": offset, **viewer_params}

        if media_type:
            where += " AND media_type = :media_type"
            params["media_type"] = media_type

        count_sql = text(f"SELECT COUNT(*) FROM {TABLE_NAME} {where}")
        list_sql = text(
            f"SELECT * FROM {TABLE_NAME} {where} "
            f"ORDER BY created_at DESC, id DESC LIMIT :limit OFFSET :offset"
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

    def forget_private_bot(self, bot_id: str, user_id: str | None = None) -> int:
        """Take a private bot's pictures out of Studio when its chat is cleared."""
        params = {"bot": bot_id.strip().lower(), "user": user_id}
        mine = " AND owner_user_id = :user" if user_id else ""
        with self.engine.begin() as conn:
            gone = conn.execute(text(f"DELETE FROM {TABLE_NAME} WHERE private_bot_id = :bot "
                                     f"AND asset_id IS NOT NULL{mine}"), params).rowcount
            if gone:
                notify_in_transaction(conn)
        return gone
