"""MediaStore — normalized, content-addressed asset storage (TASK-223 / TASK-847).

This is the single entry point for bytes flowing into llm-bawt's chat asset
store: chat uploads, tool-generated images, agent attachments, and (since
TASK-847) arbitrary files agents want to hand the user a link to.

Two asset *kinds*, one store
----------------------------
Per-kind policy lives in :mod:`llm_bawt.media.asset_kinds`; MediaStore is
kind-agnostic and only orchestrates dedup → blob writes → DB row.

``image`` (jpeg / png / gif / webp uploads)
    Pipeline on upload:

    1. ``Pillow.Image.open(BytesIO(raw_bytes))``
    2. Strip EXIF / GPS / ICC profile / XMP — we rebuild the image from its
       RGB(A) pixel buffer, which leaves no metadata behind by construction.
    3. Convert ``CMYK`` / ``P`` palette modes to ``RGB``; keep ``RGBA``.
    4. If ``max(w, h) > 1568``: ``image.thumbnail((1568, 1568), LANCZOS)``.
    5. Encode WebP, ``quality=85``, ``method=6`` → the stored "original".
    6. ``sha256(stored_original_bytes)`` — computed **after** normalization,
       so two upload paths that produce the same normalized buffer dedup. With
       a ``full`` copy (below) its hash counts too.

    From the same normalized buffer: ``thumb_256`` (fit 256, Q80) and
    ``preview_1024`` (fit 1024, Q82 — the vision-model feed size).

    Why a 1568px cap? Anthropic's vision API downsizes anything over ~1.15 MP
    server-side, so extra pixels only inflate the upload and the token bill.
    Measured on real 4K screenshots: ~8 MB PNG → ~200–400 KB WebP, ~2,500–
    3,000 → ~1,200 vision tokens, no visible quality loss.

    That makes "original" the size models read. For the sources in
    ``KEEP_FULL_SOURCES`` a ``full`` copy is kept beside it: the picture as it
    was sent, metadata removed, pixels untouched (TASK-5127). People open and
    download that one, through :meth:`MediaStore.read_full`.

``file`` (everything else)
    Stored verbatim — bytes, MIME, and the caller's filename are preserved.
    ``sha256(raw_bytes)`` keys dedup. One ``original`` variant; ``thumb`` /
    ``preview`` raise :class:`~llm_bawt.media.asset_kinds.UnsupportedVariant`.

Storage layout
--------------
``<MEDIA_ROOT>`` (env: ``LLM_BAWT_MEDIA_ROOT``, default
``/var/lib/llm-bawt/media/blobs``; S3 backend prefixes ``blobs/``)::

    originals/<aa>/<bb>/<sha256>.webp
    thumb_256/<aa>/<bb>/<sha256>.webp
    preview_1024/<aa>/<bb>/<sha256>.webp
    full/<aa>/<bb>/<sha256>                 (the same sha as its original)
    files/<aa>/<bb>/<sha256>

The ``<aa>/<bb>`` shard prefix keeps any single directory from growing past
a few thousand entries. Same convention as :class:`llm_bawt.media.storage.MediaStorage`.

Database
--------
Metadata lives in the ``media_assets`` table managed by
:class:`llm_bawt.media.assets.MediaAssetStore` (TASK-222). MediaStore wraps
that Store for inserts / lookups / deletes — it doesn't talk to Postgres
directly. The ``sha256`` UNIQUE constraint there is the source of truth
for dedup; we do an explicit ``reuse`` first to avoid the bytes
write entirely when we already have the asset. The row's ``kind`` column
selects the strategy on read / delete.
"""

from __future__ import annotations

import base64
import hashlib
import re
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from .asset_kinds import (  # noqa: F401  (constants re-exported for back-compat)
    ALLOWED_KINDS,
    FILE_KIND,
    FILES_DIR,
    FULL_SIZE_IMAGE_KIND,
    IMAGE_KIND,
    IMAGE_MIME_TYPES,
    MAX_LONG_EDGE,
    ORIGINAL_WEBP_QUALITY,
    PREVIEW_MAX,
    PREVIEW_WEBP_QUALITY,
    THUMB_MAX,
    THUMB_WEBP_QUALITY,
    VARIANT_DIRS,
    VARIANT_MIME,
    WEBP_METHOD,
    AssetKind,
    PreparedAsset,
    UnsupportedVariant,
    _encode_variant,
    _normalize_to_original,
    image_format,
    kind_by_name,
    kind_for_mime,
    kind_for_row,
    normalize_mime,
    shard_key,
)
from .assets import AGENT_COPY_PREFIX, PRIVATE_PREFIX, MediaAsset, MediaAssetStore, new_asset_id

# NFS ESTALE helpers + the blob-backend abstraction are canonical in
# ``object_store``. We re-export the helpers here for back-compat — older
# call sites (and tests that pre-date TASK-266) reach into
# ``llm_bawt.media.store`` for them. New code should import directly
# from ``llm_bawt.media.object_store``.
#
# Note: monkeypatching ``store._ESTALE_RETRY_DELAYS`` does NOT change the
# retry budget seen by ``_write_idempotent`` — that function lives in
# ``object_store`` and resolves the name in its own module namespace.
# Tests that need to shorten the retry budget should patch
# ``object_store._ESTALE_RETRY_DELAYS`` instead.
from .object_store import (  # noqa: F401  (re-exported for back-compat)
    BlobBackend,
    BlobBackendUnavailable,
    BlobNotFound,
    FsBlobBackend,
    S3Config,
    _ESTALE_RETRY_DELAYS,
    _flush_parent_attr_cache,
    _is_estale,
    _path_exists_nfs_safe,
    _write_idempotent,
    blob_root,
    get_blob_backend,
    s3_config_from_env,
)

logger = logging.getLogger(__name__)


# Must match the media_assets source CHECK constraint (media/assets.py).
ALLOWED_SOURCES = ("chat_upload", "tool_generated", "agent_attachment", "tts_response")

#: Pictures kept at full size as well: the ones people send and bots make for
#: them. Not ``agent_attachment``: those are the thousands of screenshots bots
#: take while working, and full-size copies of them would fill a disk.
KEEP_FULL_SOURCES = frozenset({"chat_upload", "tool_generated"})

Variant = Literal["original", "thumb", "preview", "full"]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class MediaAssetNotFound(LookupError):
    """Raised by :meth:`MediaStore.read_variant` when no DB row matches the id."""


class MediaRegistryUnavailable(BlobBackendUnavailable):
    """The running service has no ``media_assets`` DB right now; it retries by itself.

    Not "not found": the asset may well exist. A subclass so every route that
    maps an unreachable backend to 503 covers this too.
    """

    def __init__(self) -> None:
        super().__init__("image store unavailable, retry shortly")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


#: ``storage_key`` prefixes (with ``PRIVATE_PREFIX``). A named slot's bytes can
#: be replaced; a library item's or private file's never change. Cleanup and
#: dedup skip every row with a storage key.
NAMED_PREFIX = "named/"
LIBRARY_PREFIX = "library/"


def is_mutable(storage_key: str | None) -> bool:
    """Whether the bytes behind this asset can be replaced in place."""
    return bool(storage_key) and not storage_key.startswith((LIBRARY_PREFIX, PRIVATE_PREFIX, AGENT_COPY_PREFIX))


def _agent_copy_prefix(bot_id: str) -> str:
    # A fixed path segment regardless of punctuation in the verified bot ID.
    return AGENT_COPY_PREFIX + hashlib.sha256(bot_id.encode()).hexdigest() + "/"


def is_agent_copy_by(asset: MediaAsset, bot_id: str) -> bool:
    key = asset.storage_key or ""
    if key.startswith(PRIVATE_PREFIX):
        parts = key.split("/", 2)
        key = parts[2] if len(parts) == 3 else ""
    return (asset.source == "agent_attachment" and asset.kind == "image"
            and key == _agent_copy_prefix(bot_id) + asset.id)


def is_private(storage_key: str | None) -> bool:
    """Whether this asset belongs to a private session and ends with it."""
    return (storage_key or "").startswith(PRIVATE_PREFIX)


def _row_blob_key(row: dict, variant: str) -> str:
    """Where one variant of an asset lives."""
    key = row.get("storage_key")
    if not key:
        return kind_for_row(row).blob_key(variant, row["sha256"])
    return key if variant == "original" else f"{key}.{variant}"


def _row_to_asset(row: dict) -> MediaAsset:
    """Coerce a raw DB-row dict into the :class:`MediaAsset` SQLModel.

    ``MediaAssetStore`` returns ``dict[str, Any]`` from RETURNING; we want
    the typed model in the public API so downstream code can rely on
    attribute access.
    """
    return MediaAsset(**row)


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class MediaStore:
    """High-level facade over a blob backend + ``media_assets`` row.

    Construct once per process via :func:`get_media_store`. The class is
    cheap to instantiate (no network I/O — S3 clients are built lazily by
    :class:`S3BlobBackend`), so tests can build their own with a
    ``tmp_path`` root or a custom backend.

    Backend selection: files under ``LLM_BAWT_MEDIA_ROOT`` by default, or S3
    with ``LLM_BAWT_STORAGE_BACKEND=s3`` (:mod:`llm_bawt.media.object_store`).
    """

    def __init__(
        self,
        root: Path | None = None,
        db: MediaAssetStore | None = None,
        backend: BlobBackend | None = None,
        *,
        registry_required: bool = False,
    ):
        self.root = Path(root) if root is not None else blob_root("media_store")
        if backend is None:
            # Default backend: env-driven (``fs`` unless STORAGE_BACKEND=s3).
            # Construction performs no network I/O — boto3 client is lazy.
            # S3 credentials: the stored object-store connection, per
            # operation (TASK-1476).
            backend = get_blob_backend("media_store", fs_root=self.root)
        self.backend = backend
        self.db = db
        # The service's store must never answer "unknown asset" or hand out an
        # unregistered ID while its DB is down (TASK-3738). Tests may go DB-less.
        self.registry_required = registry_required

    def _check_registry(self) -> None:
        if self.db is None and self.registry_required:
            raise MediaRegistryUnavailable()

    # ------------------------------------------------------------------
    # Upload
    # ------------------------------------------------------------------

    def upload(
        self,
        raw_bytes: bytes,
        original_mime: str,
        source: str,
        owner_user_id: Optional[str],
        expires_at: Optional[datetime] = None,
        *,
        filename: Optional[str] = None,
        kind: AssetKind | str | None = None,
        replace_key: str | None = None,
        private_bot_id: str | None = None,
        private_session: str | None = None,
        for_bot: str | None = None,
        model_copy: bytes | None = None,
        copy_creator: str | None = None,
    ) -> MediaAsset:
        """Prepare, deduplicate, and persist an upload of any kind.

        ``model_copy`` is the same picture as the sender's app already shrank
        it: models get that one, and ``raw_bytes`` is kept as the full copy.

        ``private_session`` keeps the file as that private session's own copy:
        shared with nothing outside it and deleted when it ends.

        ``replace_key`` explicitly opts file uploads into one mutable named slot:
        successive uploads replace its bytes and reuse its asset ID/row. Callers
        must serialize usage (including consumers); normal uploads stay immutable.

        ``private_bot_id`` keeps a private bot's picture to that bot: its own
        row and blobs, whoever else stored the same bytes. With both, the
        picture is that bot's and still ends with the session.

        ``for_bot`` is the bot that sees the picture; it decides whether one is captioned.

        ``kind`` defaults to :func:`kind_for_mime` — the four Pillow-safe
        image MIMEs take the normalising image pipeline, everything else is
        stored verbatim as a ``file``. Pass ``kind="file"`` to force verbatim
        storage of an image (e.g. an SVG or a PNG whose metadata must
        survive).

        Dedup is keyed on the kind's sha256 (post-normalization for images,
        raw bytes for files). If a row already exists with that sha, we
        short-circuit: no re-encode, no rewrite, just return the existing
        asset. Blob writes are idempotent too — if the DB row is gone but
        the blobs are still there we skip nothing but corrupt nothing.
        """
        if source not in ALLOWED_SOURCES:
            raise ValueError(
                f"source must be one of {ALLOWED_SOURCES!r}, got {source!r}"
            )
        self._check_registry()
        strategy = self._resolve_kind(kind, original_mime)
        if copy_creator is not None:
            if source != "agent_attachment" or strategy.name != "image" or replace_key is not None:
                raise ValueError("Only agent picture copies can have a copy creator")
            if self.db is None:
                raise MediaRegistryUnavailable()
            prefix = _agent_copy_prefix(copy_creator)
            if private_session:
                prefix = f"{PRIVATE_PREFIX}{private_session}/{prefix}"
            prepared = self._prepare(strategy, raw_bytes, original_mime, source, private_bot_id, model_copy)
            return self._store_own_copy(
                prepared, strategy, original_mime, prefix,
                source=source, owner_user_id=owner_user_id, filename=filename, expires_at=expires_at,
                private_bot_id=private_bot_id, for_bot=for_bot)
        if private_session:
            if replace_key is not None:
                raise ValueError("A private session's file can't fill a named slot")
            if self.db is None:
                raise MediaRegistryUnavailable()
            prepared = self._prepare(strategy, raw_bytes, original_mime, source, private_bot_id, model_copy)
            existing = self.db.private_copy(private_session, prepared.sha256)
            if existing is not None:
                return _row_to_asset(existing)
            return self._store_own_copy(
                prepared, strategy, original_mime, f"{PRIVATE_PREFIX}{private_session}/",
                source=source, owner_user_id=owner_user_id, filename=filename, expires_at=expires_at,
                private_bot_id=private_bot_id, for_bot=for_bot)
        if replace_key is not None:
            # Internal opt-in, never accepted from the public upload route.
            # Namespace prevents overwriting immutable content-addressed blobs.
            if (not re.fullmatch(r"[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_.-]+)*", replace_key)
                    or any(p in {".", ".."} for p in replace_key.split("/"))):
                raise ValueError("replace_key must be a safe relative object name")
            if strategy.name != "file" or expires_at is not None:
                raise ValueError("Named replacement requires a file without expiration")
            if self.db is None:
                raise ValueError("Named replacement requires the asset registry")
            prepared = strategy.prepare(raw_bytes, original_mime)
            key = NAMED_PREFIX + replace_key
            row = self.db.replace_named(
                storage_key=key, sha256=prepared.sha256, mime_type=prepared.mime_type,
                original_mime_type=normalize_mime(original_mime) or None,
                size_bytes=prepared.size_bytes, filename=filename, source=source,
                owner_user_id=owner_user_id,
                write_blob=lambda: self.backend.replace(key, raw_bytes, prepared.mime_type),
            )
            return _row_to_asset(row)

        # Step 1: prepare. For images this is the only place we hold the
        # full decoded image; everything else just shuffles bytes around.
        prepared = self._prepare(strategy, raw_bytes, original_mime, source, private_bot_id, model_copy)
        sha256_hex = prepared.sha256

        # Step 2: dedup hit? Return early before touching the backend.
        # ``MediaAssetStore.insert`` would dedup internally, but checking
        # first skips the blob writes.
        #
        # Self-heal: if the row exists but any of its blobs are gone
        # (manual cleanup, partial restore, container reset that wiped the
        # bind-mount), we cannot just return the row — reads would 404.
        # Re-write the blobs from the bytes in hand and return the existing
        # row, so the caller's asset_id stays stable across the heal.
        _heal_existing_row: dict | None = None
        if self.db is not None:
            existing = self.db.reuse(sha256_hex, owner_user_id)
            if existing is not None:
                # Treat "backend can't confirm" as "not intact" so we take
                # the heal path and rewrite — safer than returning a row
                # whose blobs we can't verify (NFS ESTALE ambiguity on FS,
                # transient blips on S3; a real outage surfaces on put()).
                blobs_intact = all(
                    self._backend_exists_safe(blob.key) for blob in prepared.blobs
                )
                if blobs_intact:
                    logger.debug(
                        "MediaStore upload dedup hit: sha=%s -> id=%s",
                        sha256_hex[:12],
                        existing["id"],
                    )
                    return _row_to_asset(existing)
                logger.warning(
                    "MediaStore upload dedup hit with missing blobs — self-healing: sha=%s -> id=%s",
                    sha256_hex[:12],
                    existing["id"],
                )
                # Fall through to the idempotent writes below. The DB row
                # stays; insert() would race the sha unique constraint, so
                # we skip it on the heal path.
                _heal_existing_row = existing

        # Step 3: write every blob through the backend. Content-addressed
        # keys make the writes idempotent, so racing writers can never
        # corrupt anything.
        for blob in prepared.blobs:
            self.backend.put(blob.key, blob.data, blob.mime)

        # Step 4: register in Postgres. ``insert`` is itself dedup-safe —
        # if two callers race on the same bytes, the second one gets the
        # first one's row back instead of an IntegrityError.
        if _heal_existing_row is not None:
            return _row_to_asset(_heal_existing_row)
        if self.db is not None:
            row = self.db.insert(
                sha256=sha256_hex,
                mime_type=prepared.mime_type,
                original_mime_type=normalize_mime(original_mime) or None,
                size_bytes=prepared.size_bytes,
                width=prepared.width,
                height=prepared.height,
                source=source,
                owner_user_id=owner_user_id,
                expires_at=expires_at,
                kind=strategy.name,
                filename=filename,
                private_bot_id=private_bot_id,
                for_bot=for_bot,
            )
            return _row_to_asset(row)

        # No DB configured (test path) — synthesize an ephemeral asset so
        # the contract still holds. Production always has a DB.
        return MediaAsset(
            id=new_asset_id(),
            sha256=sha256_hex,
            mime_type=prepared.mime_type,
            original_mime_type=normalize_mime(original_mime) or None,
            size_bytes=prepared.size_bytes,
            width=prepared.width,
            height=prepared.height,
            kind=strategy.name,
            filename=filename,
            source=source,
            owner_user_id=owner_user_id,
            private_bot_id=private_bot_id,
            expires_at=expires_at,
        )

    def add_to_library(
        self, raw_bytes: bytes, mime_type: str, owner_user_id: str, *, filename: Optional[str] = None,
    ) -> MediaAsset:
        """Keep a file someone added to the media library until they delete it.

        Pictures keep their own resolution. Each one is its own item, never
        shared with a chat attachment holding the same bytes, so it has the
        uploader as owner and the cleanup of unused uploads leaves it alone.
        """
        self._check_registry()
        if self.db is None:
            raise MediaRegistryUnavailable()
        kind = kind_for_mime(mime_type)
        prepared = self._prepare(FULL_SIZE_IMAGE_KIND if kind is IMAGE_KIND else kind, raw_bytes, mime_type,
                                 "chat_upload")
        return self._store_own_copy(prepared, kind, mime_type, LIBRARY_PREFIX,
                                    source="chat_upload", owner_user_id=owner_user_id, filename=filename)

    def _store_own_copy(self, prepared, kind: AssetKind, original_mime: str, prefix: str, **fields) -> MediaAsset:
        """Store an asset that owns its bytes, at ``<prefix><asset_id>``."""
        asset_id = new_asset_id()
        location = {"storage_key": prefix + asset_id}
        written: list[str] = []
        try:
            for blob in prepared.blobs:
                key = _row_blob_key(location, blob.variant)
                written.append(key)
                self.backend.put(key, blob.data, blob.mime)
            return _row_to_asset(self.db.insert(
                asset_id=asset_id, sha256=prepared.sha256, mime_type=prepared.mime_type,
                original_mime_type=normalize_mime(original_mime) or None, size_bytes=prepared.size_bytes,
                width=prepared.width, height=prepared.height, kind=kind.name, **location, **fields,
            ))
        except Exception:
            # No row points at these, so nothing else would ever remove them.
            for key in written:
                try:
                    self.backend.delete(key)
                except Exception as error:
                    logger.warning("could not remove unsaved blob %s: %s", key, error)
            raise

    def upload_file(
        self,
        raw_bytes: bytes,
        mime_type: str,
        source: str,
        owner_user_id: Optional[str],
        *,
        filename: Optional[str] = None,
        expires_at: Optional[datetime] = None,
        private_session: str | None = None,
    ) -> MediaAsset:
        """Store bytes verbatim as a ``file`` asset regardless of MIME (TASK-847)."""
        return self.upload(
            raw_bytes,
            mime_type,
            source,
            owner_user_id,
            expires_at,
            filename=filename,
            kind=FILE_KIND,
            private_session=private_session,
        )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def read_variant(
        self,
        asset_id: str,
        variant: Variant,
    ) -> tuple[bytes, str]:
        """Return ``(bytes, mime_type)`` for the requested variant.

        :raises MediaAssetNotFound: if no DB row matches ``asset_id``.
        :raises FileNotFoundError: if the row exists but the blob has been
            evicted from the backend (e.g. volume restored without DB sync,
            S3 key deleted out-of-band).
        :raises BlobBackendUnavailable: if the backend can't be reached
            at all (network / 5xx). Route handlers should map this to 503.
        :raises UnsupportedVariant: if this asset's kind has no such variant
            (``thumb`` / ``preview`` on a ``file``; any unknown name). It is a
            ``ValueError`` subclass for pre-TASK-847 callers.
        """
        row = self._require_row(asset_id)
        strategy = kind_for_row(row)
        strategy.require_variant(variant)
        key = _row_blob_key(row, variant)
        try:
            data = self.backend.get(key)
        except BlobNotFound as e:
            # Preserve the legacy contract: callers expect FileNotFoundError
            # for "DB row exists but blob is gone". 404-mapping is the same
            # on the route side regardless of source.
            raise FileNotFoundError(
                f"MediaStore blob missing for asset={asset_id} variant={variant} key={key}"
            ) from e
        if is_mutable(row.get("storage_key")) and hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise BlobBackendUnavailable("Named asset replacement is not yet consistent; retry")
        # Image rows store VARIANT_MIME; file rows store the declared MIME.
        # Legacy rows always have mime_type set, so the fallback is only
        # for hand-built test fakes.
        return data, row.get("mime_type") or VARIANT_MIME

    def read_full(self, asset_id: str) -> tuple[bytes, str, bool]:
        """``(bytes, mime_type, is_full)``: the picture as it was sent, in its own format.

        For people and for jobs that need every pixel; models get "original".
        Falls back to "original" (``is_full`` False) for a file, and for a
        picture stored without a full copy. Raises like :meth:`read_variant`.
        """
        try:
            data, _ = self.read_variant(asset_id, "full")
            return data, f"image/{image_format(data)}", True
        except (FileNotFoundError, UnsupportedVariant):
            return *self.read_variant(asset_id, "original"), False

    def read_original_as_data_url(self, asset_id: str) -> str:
        """Return the original variant as a ``data:<mime>;base64,...`` URL.

        Convenience for the LLM inlining path (TASK-225). Always returns
        the cap-bounded original — callers that want the smaller preview
        should use :meth:`read_preview_as_data_url`.
        """
        data, mime = self.read_variant(asset_id, "original")
        b64 = base64.b64encode(data).decode("ascii")
        return f"data:{mime};base64,{b64}"

    def read_preview_as_data_url(self, asset_id: str) -> str:
        """Return the 1024px preview variant as a ``data:image/webp;base64,...`` URL.

        Preferred for LLM vision inlining: ~55% fewer pixels than the 1568px
        original (1024² vs 1568²) at Q82, cutting the per-image token bill with
        only a modest quality loss. Callers that need maximum fidelity (e.g.
        reading dense fine print) should use :meth:`read_original_as_data_url`.
        Images only — raises :class:`UnsupportedVariant` for ``file`` assets.
        """
        data, mime = self.read_variant(asset_id, "preview")
        b64 = base64.b64encode(data).decode("ascii")
        return f"data:{mime};base64,{b64}"

    def stat(self, asset_id: str) -> MediaAsset | None:
        """Return the asset row without reading any bytes, or ``None``."""
        self._check_registry()
        if self.db is None:
            return None
        row = self.db.get_by_id(asset_id)
        return _row_to_asset(row) if row is not None else None

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete(self, asset_id: str) -> None:
        """Remove every blob for the asset's kind + the DB row. Idempotent.

        Order: blobs first, then DB row. If the process dies between the
        two, the next ``upload`` of the same content will overwrite
        nothing (idempotent backend put) and re-insert the row — the
        system self-heals.

        Backend deletes are idempotent: missing keys are not an error.
        Empty shard-dir cleanup (the ``<aa>/<bb>`` fan-out) lives inside
        :meth:`FsBlobBackend.delete`; the S3 backend has no equivalent
        notion of an empty prefix.

        :raises BlobBackendUnavailable: if the backend can't be reached
            at all. The DB row is left in place so the GC pass can retry.
        """
        self._check_registry()
        if self.db is None:  # tests
            return
        row = self.db.get_by_id(asset_id)
        if row is None:
            return  # nothing to do

        self._delete_blobs(row)
        self.db.delete(asset_id)

    def delete_unless_shared(self, asset_id: str, *, days: int) -> bool:
        """:meth:`delete`, unless somebody other than its owner uploaded the same bytes in the last ``days``."""
        if self.db is None:
            raise MediaRegistryUnavailable()
        return self.db.delete_unless_shared(asset_id, days=days, remove_blobs=self._delete_blobs)

    def _delete_blobs(self, row: dict) -> None:
        for variant in kind_for_row(row).variants:
            self.backend.delete(_row_blob_key(row, variant))

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _prepare(
        strategy: AssetKind, raw: bytes, mime: str, source: str, private_bot_id: str | None = None,
        model_copy: bytes | None = None,
    ) -> PreparedAsset:
        """Every blob this upload stores, under the keys of whoever owns it."""
        prepared = strategy.prepare(model_copy or raw, mime)
        if source in KEEP_FULL_SOURCES:
            prepared = strategy.with_full(prepared, raw)
        return strategy.owned_by(prepared, private_bot_id) if private_bot_id else prepared

    @staticmethod
    def _resolve_kind(kind: AssetKind | str | None, mime: str) -> AssetKind:
        if isinstance(kind, AssetKind):
            return kind
        if kind:
            return kind_by_name(kind)
        return kind_for_mime(mime)

    def _backend_exists_safe(self, key: str) -> bool:
        """Like ``backend.exists(key)`` but swallows backend-unavailable.

        Used by the dedup-heal check: if we can't tell whether a blob is
        intact, assume it isn't and force a re-write. The subsequent
        ``put`` will surface the real error if the backend is genuinely
        down — we just don't want a transient blip to confuse the heal
        decision into a false "intact" answer.
        """
        try:
            return self.backend.exists(key)
        except BlobBackendUnavailable as e:
            logger.warning(
                "backend exists() unavailable during dedup-heal check for key=%s: %s",
                key, e,
            )
            return False

    def _require_row(self, asset_id: str) -> dict:
        self._check_registry()
        if self.db is None:
            raise MediaAssetNotFound(
                f"MediaStore has no DB attached; cannot resolve asset_id={asset_id!r}"
            )
        row = self.db.get_by_id(asset_id)
        if row is None:
            raise MediaAssetNotFound(f"No media_assets row for id={asset_id!r}")
        return row


# ---------------------------------------------------------------------------
# Process-wide accessor
# ---------------------------------------------------------------------------

_singleton: MediaStore | None = None
_singleton_lock = threading.Lock()

# DB-construction retry state. A failed build (e.g. a lock timeout during
# the runtime schema bootstrap) must not leave the process DB-less until a
# restart, so later calls retry with a capped exponential backoff.
_DB_RETRY_INITIAL_S = 5.0
_DB_RETRY_MAX_S = 30.0
_db_retry_at: float = 0.0
_db_retry_delay: float = _DB_RETRY_INITIAL_S


def _build_media_asset_db() -> MediaAssetStore:
    from ..utils.config import Config  # late import to avoid cycle

    return MediaAssetStore(Config())


def _attach_db_if_due(store: MediaStore) -> None:
    """Try to attach the metadata DB to a DB-less store, honouring backoff.

    Called with ``_singleton_lock`` held. On success the existing store is
    mutated in place, so callers that kept a reference recover too.
    """
    global _db_retry_at, _db_retry_delay
    if time.monotonic() < _db_retry_at:
        return
    try:
        db = _build_media_asset_db()
    except Exception as e:
        # Calls refuse with MediaRegistryUnavailable until a retry succeeds.
        logger.warning(
            "MediaStore has no DB (retrying in %.0fs): %s", _db_retry_delay, e
        )
        # Measured at failure: a slow failing build must not eat its delay.
        _db_retry_at = time.monotonic() + _db_retry_delay
        _db_retry_delay = min(_db_retry_delay * 2, _DB_RETRY_MAX_S)
        return
    if _db_retry_at:
        logger.info("MediaStore DB connected after earlier failure")
    store.db = db
    _db_retry_at = 0.0
    _db_retry_delay = _DB_RETRY_INITIAL_S


def get_media_store() -> MediaStore:
    """Return the process-wide :class:`MediaStore`, building on first call.

    Wires up the shared :class:`MediaAssetStore` against the active
    :class:`Config` so route handlers can grab a Store without DI plumbing.
    Mirrors :func:`llm_bawt.service.dependencies._get_or_build_store` in
    spirit — a single Store per process, lazy-built. If the DB could not
    be built, later calls retry (with backoff) instead of caching the
    DB-less store forever.
    """
    global _singleton
    store = _singleton
    if store is not None and store.db is not None:
        return store
    with _singleton_lock:
        if _singleton is None:
            _singleton = MediaStore(db=None, registry_required=True)
        if _singleton.db is None:
            _attach_db_if_due(_singleton)
        return _singleton


def reset_media_store() -> None:
    """Drop the singleton. Tests only — don't call in production."""
    global _singleton, _db_retry_at, _db_retry_delay
    with _singleton_lock:
        _singleton = None
        _db_retry_at = 0.0
        _db_retry_delay = _DB_RETRY_INITIAL_S
