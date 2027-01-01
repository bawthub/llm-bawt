"""PostgreSQL store for the ``media_assets`` table.

This is the canonical registry for normalized, content-addressed media
blobs that get attached to chat messages, tool outputs, or agent payloads.
The actual bytes live on disk (see :mod:`llm_bawt.media.storage`); only
metadata is persisted here.

TASK-222 foundation — read together with:

- ``media_generations`` table (legacy job-tracker; different concern).
- ``messages.attachments`` JSONB column:
  every chat-history row carries a tiny array of ``{"asset_id": "ma_...",
  "kind": "image"}`` references that join back to this table on read.

Migration 0025 owns the table.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import Column, DateTime, Integer, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, SQLModel

from ..utils.config import Config
from ..utils.db import get_shared_engine
from ..utils.error_text import store_errors

logger = logging.getLogger(__name__)

TABLE_NAME = "media_assets"
# True of a file somebody besides its owner uploaded in the last ``:days``.
SHARED_LATELY = ("EXISTS (SELECT 1 FROM jsonb_each_text(shared_by) AS sharer "
                 "WHERE CAST(sharer.value AS timestamptz) > NOW() - make_interval(days => :days))")

# Allowed values for media_assets.source. Also a CHECK constraint (0025) so
# typos in producer code surface as a DB error instead of silently writing
# garbage that the GC job can't reason about.
ALLOWED_SOURCES = ("chat_upload", "tool_generated", "agent_attachment", "tts_response")

# Allowed values for media_assets.kind (TASK-847). Canonical list lives with
# the strategy registry; mirrored here so the DB layer validates without
# importing Pillow-backed code.
ALLOWED_KINDS = ("image", "file")

#: ``storage_key`` prefix of a private session's own files,
#: ``private/<session_id>/<asset_id>`` (TASK-4167). They are never listed,
#: captioned or shared, and are deleted when the session ends
#: (``sessions/private_media.py``).
PRIVATE_PREFIX = "private/"
#: Individually deletable copies of local pictures opened by verified bot turns.
AGENT_COPY_PREFIX = "agent-copy/"

# ---------------------------------------------------------------------------
# ID generation
# ---------------------------------------------------------------------------

# Crockford's base32 alphabet — the ULID spec. Lexicographically ordered
# when encoded as a 26-char string, which means ``id`` sorts the same as
# ``created_at``. Useful for batch fetches that don't want to sort.
_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def _encode_crockford(value: int, length: int) -> str:
    chars: list[str] = []
    for _ in range(length):
        chars.append(_CROCKFORD[value & 0x1F])
        value >>= 5
    return "".join(reversed(chars))


def new_asset_id() -> str:
    """Return a fresh ``ma_<ulid>`` identifier.

    No external ulid library — we generate the canonical 26-char encoding
    from a 48-bit millisecond timestamp + 80 bits of cryptographic entropy.
    Roughly 1.2 * 10^24 ids/ms before a collision becomes likely; good
    enough for chat uploads and tool outputs.
    """
    ms = int(time.time() * 1000)
    rand = int.from_bytes(os.urandom(10), "big")
    return "ma_" + _encode_crockford(ms, 10) + _encode_crockford(rand, 16)


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


#: The library's rows changed: ``{change: "added"|"removed", item, at}`` with the item
#: as ``GET /v1/uploads`` lists it, so windows edit their list without a refetch.
#: ``at`` (ms) against that list's ``as_of`` says whether the list already counts it.
LIBRARY_EVENT = "media_library_changed"


def is_listed(row: Any) -> bool:
    """Whether the library shows this row; :meth:`MediaAssetStore.browse` in Python.

    A private bot's or private session's file is listed for nobody.
    """
    return not row.get("private_bot_id") and not (row.get("storage_key") or "").startswith(PRIVATE_PREFIX)


# A slug alone isn't proof of ownership: the two namespaces overlap.
BOT_OWNERS = """SELECT b.slug FROM bot_profiles b WHERE NOT EXISTS (
    SELECT 1 FROM entity_profiles p WHERE lower(CAST(p.entity_type AS TEXT)) = 'user'
    AND lower(p.entity_id) = lower(b.slug))"""


def bot_owner(engine, owner: str) -> bool:
    if not owner or engine is None:
        return False
    with engine.connect() as conn:
        return bool(conn.scalar(text(f"SELECT :owner IN ({BOT_OWNERS})"), {"owner": owner}))


def shown_to(item: Any, user_id: str) -> bool:
    """Whether this person's library holds the file: ``browse(owner=...)`` in Python."""
    return bool(user_id) and item.get("owner_user_id") in (None, user_id)


class MediaAssetStore:
    """CRUD operations for the ``media_assets`` table.

    Construct once per process; the underlying engine is shared across
    every Store via ``get_shared_engine`` so this is cheap.
    """

    config: Config | None = None

    def __init__(self, config: Config):
        self.config = config
        self.engine = get_shared_engine(config)
        if self.engine is None:
            logger.warning(
                "MediaAssetStore initialized with no engine — Postgres credentials missing"
            )

    def _announce(self, change: str, row: Any) -> None:
        """Tell open windows about a committed row, unless the library hides it."""
        if not is_listed(row):
            return
        from ..redis_clients import publish_ui_event
        from .serializers import asset_row_to_library_item

        # One event for everyone; each window's stream drops it unless ``shown_to`` its user.
        publish_ui_event("system", "__config__", {
            "_type": LIBRARY_EVENT, "change": change, "item": asset_row_to_library_item(row),
            "at": int(time.time() * 1000)}, self.config)

    # ------------------------------------------------------------------
    # Insert
    # ------------------------------------------------------------------

    def _own_job_model(self, bot_id: str | None) -> bool:
        from ..runtime_settings import RuntimeSettingsStore, uses_own_job_model

        return bool(bot_id) and uses_own_job_model(RuntimeSettingsStore.on_engine(self.engine), bot_id)

    @store_errors("save the file")
    def insert(
        self,
        *,
        sha256: str,
        mime_type: str,
        size_bytes: int,
        source: str,
        original_mime_type: str | None = None,
        width: int | None = None,
        height: int | None = None,
        owner_user_id: str | None = None,
        expires_at: datetime | None = None,
        asset_id: str | None = None,
        kind: str = "image",
        filename: str | None = None,
        storage_key: str | None = None,
        private_bot_id: str | None = None,
        for_bot: str | None = None,
    ) -> dict[str, Any]:
        """Insert a new media asset row.

        ``kind`` is ``image`` (normalised WebP + variants) or ``file``
        (opaque bytes, TASK-847); ``filename`` is the caller-supplied
        display name, kept for ``Content-Disposition`` and UI chips.
        ``private_bot_id`` marks a picture a private bot made: never listed
        in the library, never captioned, and out of other bots' reach.
        ``for_bot`` is the bot that sees it; the shared job model writes captions,
        so a bot whose jobs run on its own model gets none (TASK-4776).

        Returns the inserted row as a dict. If a row with the same
        ``sha256`` already exists, returns that existing row instead
        (dedup-by-content) — callers should rely on this for idempotent
        uploads rather than catching IntegrityError themselves. A row with
        a ``storage_key`` owns its bytes, so it is never deduplicated.
        """
        if source not in ALLOWED_SOURCES:
            raise ValueError(
                f"source must be one of {ALLOWED_SOURCES!r}, got {source!r}"
            )
        if kind not in ALLOWED_KINDS:
            raise ValueError(f"kind must be one of {ALLOWED_KINDS!r}, got {kind!r}")

        existing = None if storage_key else self.reuse(sha256, owner_user_id)
        if existing is not None:
            logger.debug(
                "media_assets dedup hit: sha256=%s -> id=%s",
                sha256[:12],
                existing["id"],
            )
            return existing

        row_id = asset_id or new_asset_id()
        insert_sql = text(f"""
            INSERT INTO {TABLE_NAME}
                (id, sha256, mime_type, original_mime_type, size_bytes,
                 width, height, kind, filename, storage_key, source, owner_user_id, expires_at,
                 caption_status, private_bot_id)
            VALUES
                (:id, :sha256, :mime_type, :original_mime_type, :size_bytes,
                 :width, :height, :kind, :filename, :storage_key, :source, :owner_user_id, :expires_at,
                 :caption_status, :private_bot_id)
            ON CONFLICT (sha256) WHERE storage_key IS NULL DO NOTHING
            RETURNING *
        """)
        params = {
            "id": row_id,
            "sha256": sha256,
            "mime_type": mime_type,
            "original_mime_type": original_mime_type,
            "size_bytes": size_bytes,
            "width": width,
            "height": height,
            "kind": kind,
            "filename": filename,
            "storage_key": storage_key,
            "source": source,
            "owner_user_id": owner_user_id,
            "expires_at": expires_at,
            # TASK-3611: new images queue for a caption (media.captioner).
            "caption_status": ("pending" if kind == "image" and source != "tts_response"
                               and not private_bot_id and not self._own_job_model(for_bot)
                               and not (storage_key or "").startswith(PRIVATE_PREFIX) else None),
            "private_bot_id": private_bot_id,
        }
        with self.engine.connect() as conn:
            row = conn.execute(insert_sql, params).mappings().first()
            conn.commit()
        if row:
            self._announce("added", row)
            return dict(row)
        # A concurrent upload of the same bytes inserted first; return its row.
        existing = self.reuse(sha256, owner_user_id)
        return existing if existing is not None else {}

    @store_errors("save the file")
    def replace_named(self, *, storage_key: str, write_blob, **metadata) -> dict[str, Any]:
        """Serialize named writes and update one row, never immutable dedup rows.

        This short DB transaction spans the blob write intentionally: a slot's
        bytes and metadata must not be published by concurrent writers out of
        order. Failed writes roll back metadata; failed commits leave reads
        failing closed on checksum mismatch until a later replacement heals it.
        """
        with self.engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
                         {"key": "media-slot:" + storage_key})
            row = conn.execute(text(f"""
                INSERT INTO {TABLE_NAME}
                    (id, storage_key, sha256, mime_type, original_mime_type, size_bytes,
                     kind, filename, source, owner_user_id)
                VALUES (:id, :storage_key, :sha256, :mime_type, :original_mime_type,
                        :size_bytes, 'file', :filename, :source, :owner_user_id)
                ON CONFLICT (storage_key) DO UPDATE SET
                    sha256 = EXCLUDED.sha256, mime_type = EXCLUDED.mime_type,
                    original_mime_type = EXCLUDED.original_mime_type,
                    size_bytes = EXCLUDED.size_bytes, filename = EXCLUDED.filename,
                    source = EXCLUDED.source, owner_user_id = EXCLUDED.owner_user_id,
                    expires_at = NULL
                RETURNING *, (xmax = 0) AS inserted
            """), {"id": new_asset_id(), "storage_key": storage_key, **metadata}).mappings().one()
            write_blob()
        saved = dict(row)
        # New bytes in an existing slot keep its place in the library.
        if saved.pop("inserted", False):
            self._announce("added", saved)
        return saved

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    @store_errors("look up the file")
    def get_by_id(self, asset_id: str) -> dict[str, Any] | None:
        sql = text(f"SELECT * FROM {TABLE_NAME} WHERE id = :id")
        with self.engine.connect() as conn:
            row = conn.execute(sql, {"id": asset_id}).mappings().first()
            return dict(row) if row else None

    @store_errors("look up the files")
    def get_many(self, asset_ids: list[str]) -> list[dict[str, Any]]:
        """Batch-fetch rows by id in a single round-trip (TASK-226).

        The ``/v1/history`` enrichment path collects every distinct
        ``asset_id`` referenced by a page of messages and resolves them
        in one query — paging fan-out per row would be O(messages) DB
        hits on a chatty history endpoint.

        Returns the rows in arbitrary order; callers should index by
        ``id`` if they need stable lookup. Missing ids are silently
        omitted (the history serializer treats those as orphans).
        """
        if not asset_ids:
            return []
        # ANY(:ids) lets us send the whole id list as a single SQL array
        # parameter — works with psycopg2's list-as-array codec.
        sql = text(f"SELECT * FROM {TABLE_NAME} WHERE id = ANY(:ids)")
        with self.engine.connect() as conn:
            rows = conn.execute(sql, {"ids": list(asset_ids)}).mappings().all()
            return [dict(r) for r in rows]

    @store_errors("look up the file")
    def get_by_storage_key(self, storage_key: str) -> dict[str, Any] | None:
        """The row of one named slot (``named/…``), or None."""
        sql = text(f"SELECT * FROM {TABLE_NAME} WHERE storage_key = :key")
        with self.engine.connect() as conn:
            row = conn.execute(sql, {"key": storage_key}).mappings().first()
            return dict(row) if row else None

    @store_errors("look up the file")
    def reuse(self, sha256: str, by: str | None) -> dict[str, Any] | None:
        """The asset already holding these bytes, marked as used now.

        The nightly cleanup counts its grace period from the last upload, so a
        re-uploaded old file is not deleted before the message is sent. One sent
        by somebody other than its owner (``by``) also notes them in ``shared_by``,
        so deleting anybody else's account leaves it (``person_erasure``)."""
        sql = text(f"UPDATE {TABLE_NAME} SET last_used_at = NOW(), "
                   "shared_by = CASE WHEN CAST(:by AS text) IS NOT NULL AND owner_user_id IS DISTINCT FROM :by "
                   "THEN COALESCE(shared_by, '{}') || jsonb_build_object(COALESCE(CAST(:by AS text), ''), NOW()) "
                   "ELSE shared_by END "
                   "WHERE sha256 = :sha AND storage_key IS NULL RETURNING *")
        with self.engine.begin() as conn:
            row = conn.execute(sql, {"sha": sha256, "by": by}).mappings().first()
            return dict(row) if row else None

    @store_errors("look up the file")
    def private_copy(self, session_id: str, sha256: str) -> dict[str, Any] | None:
        """The asset holding these bytes for one private session, or None."""
        sql = text(f"SELECT * FROM {TABLE_NAME} WHERE sha256 = :sha AND storage_key LIKE :prefix "
                   "AND storage_key NOT LIKE :agent_copy ORDER BY id LIMIT 1")
        with self.engine.connect() as conn:
            row = conn.execute(sql, {
                "sha": sha256, "prefix": f"{PRIVATE_PREFIX}{session_id}/%",
                "agent_copy": f"{PRIVATE_PREFIX}{session_id}/{AGENT_COPY_PREFIX}%",
            }).mappings().first()
            return dict(row) if row else None

    @store_errors("list the files")
    def private_assets(self) -> list[dict[str, Any]]:
        """Every private session's files, for the sweep that ends them."""
        sql = text(f"SELECT id, storage_key, source, created_at FROM {TABLE_NAME} "
                   "WHERE storage_key LIKE :prefix ORDER BY id")
        with self.engine.connect() as conn:
            return [dict(row) for row in conn.execute(sql, {"prefix": PRIVATE_PREFIX + "%"}).mappings()]

    @store_errors("list the files")
    def browse(
        self, *, q: str = "", kind: str | None = None,
        source: str | None = None, limit: int = 48, offset: int = 0,
        since: datetime | None = None, until: datetime | None = None,
        owner: str | None = None, include_bots: bool = False,
    ) -> dict[str, Any]:
        """Browse the tenant's registry, not raw S3 keys or image variants.

        With ``owner``, list and count their files and unowned files. A verified
        admin may also include bot owners who have no matching user profile.

        Bound parameters and literal substring matching keep filenames containing
        SQL LIKE wildcards searchable. An image description matches when it holds
        every word of ``q``, in any order. Stable ordering breaks timestamp ties.
        ``since`` is inclusive and ``until`` exclusive, so adjacent ranges
        never share an asset. A private session's files are never listed.
        """
        if not 1 <= limit <= 100 or offset < 0:
            raise ValueError("Invalid pagination")
        if since is not None and until is not None and since >= until:
            raise ValueError("Invalid date range")
        if kind is not None and kind not in ALLOWED_KINDS:
            raise ValueError("Invalid asset kind")
        if source is not None and source not in ALLOWED_SOURCES:
            raise ValueError("Invalid asset source")
        clauses = ["private_bot_id IS NULL",
                   "(storage_key IS NULL OR storage_key NOT LIKE :private)"]
        params: dict[str, Any] = {"limit": limit, "offset": offset, "private": PRIVATE_PREFIX + "%"}
        if q.strip():
            def like(column: str, name: str, needle: str) -> str:
                escaped = needle.lower().replace("!", "!!").replace("%", "!%").replace("_", "!_")
                params[name] = f"%{escaped}%"
                return f"LOWER(COALESCE({column}, '')) LIKE :{name} ESCAPE '!'"

            matches = [like(column, "query", q.strip())
                       for column in ("id", "filename", "mime_type", "storage_key", "owner_user_id")]
            matches.append("(" + " AND ".join(
                like("caption", f"word{i}", word) for i, word in enumerate(q.split())) + ")")
            clauses.append("(" + " OR ".join(matches) + ")")
        if kind:
            clauses.append("kind = :kind")
            params["kind"] = kind
        if source:
            clauses.append("source = :source")
            params["source"] = source
        if since is not None:
            clauses.append("created_at >= :since")
            params["since"] = since
        if until is not None:
            clauses.append("created_at < :until")
            params["until"] = until
        if owner is not None:
            extra = f" OR owner_user_id IN ({BOT_OWNERS})" if include_bots else ""
            clauses.append(f"(owner_user_id IS NULL OR owner_user_id = :owner{extra})")
            params["owner"] = owner
        where = " WHERE " + " AND ".join(clauses)
        as_of = int(time.time() * 1000)
        with self.engine.connect() as conn:
            totals = conn.execute(text(
                f"SELECT COUNT(*) AS total, COALESCE(SUM(size_bytes), 0) AS total_bytes "
                f"FROM {TABLE_NAME}{where}"
            ), params).mappings().one()
            rows = conn.execute(text(
                f"SELECT * FROM {TABLE_NAME}{where} "
                "ORDER BY created_at DESC, id DESC LIMIT :limit OFFSET :offset"
            ), params).mappings().all()
        return {"items": [dict(row) for row in rows], "total": totals["total"],
                "total_bytes": totals["total_bytes"], "limit": limit, "offset": offset, "as_of": as_of}

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    @store_errors("delete the file")
    def delete(self, asset_id: str) -> bool:
        """Hard-delete a row. Caller is responsible for removing the
        on-disk blob first (see :class:`MediaStorage`). Returns True if a
        row was removed."""
        sql = text(f"DELETE FROM {TABLE_NAME} WHERE id = :id RETURNING *")
        with self.engine.connect() as conn:
            row = conn.execute(sql, {"id": asset_id}).mappings().first()
            conn.commit()
        if row is None:
            return False
        self._announce("removed", row)
        return True

    @store_errors("delete the file")
    def delete_unless_shared(self, asset_id: str, *, days: int, remove_blobs) -> bool:
        """Delete a file and its row, unless somebody else uploaded its bytes in the last ``days``.

        The row stays locked until its blobs are gone, so the same bytes
        arriving meanwhile wait in :meth:`reuse` and are then stored afresh."""
        with self.engine.begin() as conn:
            row = conn.execute(text(
                f"SELECT * FROM {TABLE_NAME} WHERE id = :id AND NOT {SHARED_LATELY} FOR UPDATE"),
                {"id": asset_id, "days": days}).mappings().first()
            if row is None:
                return False
            remove_blobs(dict(row))
            conn.execute(text(f"DELETE FROM {TABLE_NAME} WHERE id = :id"), {"id": asset_id})
        self._announce("removed", row)
        return True


# ---------------------------------------------------------------------------
# SQLModel mirror
# ---------------------------------------------------------------------------


class MediaAsset(SQLModel, table=True):
    """Declarative mirror of the ``media_assets`` table.

    Provided so other Python code can ``from llm_bawt.media.assets import
    MediaAsset`` and use it with SQLModel / FastAPI response models.
    Migration 0025 creates the actual table; this class never does.

    Field names mirror the SQL schema 1:1. ``created_at`` is timezone-aware
    (TIMESTAMPTZ); ``expires_at`` is nullable.
    """

    __tablename__ = "media_assets"
    __table_args__ = {"extend_existing": True}

    id: str = Field(default_factory=new_asset_id, primary_key=True)
    sha256: str = Field(index=True)
    storage_key: Optional[str] = Field(default=None, unique=True)
    mime_type: str
    original_mime_type: Optional[str] = Field(default=None)
    size_bytes: int = Field(sa_column=Column(Integer, nullable=False))
    width: Optional[int] = Field(default=None)
    height: Optional[int] = Field(default=None)
    kind: str = Field(default="image", description="image | file (TASK-847)")
    filename: Optional[str] = Field(default=None)
    caption: Optional[str] = Field(default=None, description="one-line image caption (TASK-3611)")
    caption_status: Optional[str] = Field(default=None)
    caption_attempts: int = Field(default=0)
    caption_claimed_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=True),
    )
    source: str = Field(description="chat_upload | tool_generated | agent_attachment | tts_response")
    owner_user_id: Optional[str] = Field(default=None, index=True)
    private_bot_id: Optional[str] = Field(default=None, description="the private bot that made this picture")
    created_at: datetime = Field(
        sa_column=Column(DateTime(timezone=True), nullable=False, server_default=text("NOW()")),
    )
    last_used_at: Optional[datetime] = Field(
        default=None, description="last upload of the same bytes",
        sa_column=Column(DateTime(timezone=True), nullable=True),
    )
    shared_by: Optional[dict[str, str]] = Field(
        default=None, description="everyone besides the owner who uploaded the same bytes, and when they last did",
        sa_column=Column(JSONB, nullable=True),
    )
    expires_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=True),
    )
