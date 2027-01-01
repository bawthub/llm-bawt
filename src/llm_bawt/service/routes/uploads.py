"""HTTP routes for the content-addressed media store (TASK-224 / TASK-847).

Endpoints
---------

::

    POST   /v1/uploads
        body: multipart `file=...`  OR
              application/json {"data_url": "...", "filename": "..."}
              A multipart picture may bring `model_copy=...`, the same picture
              already shrunk: models get that one, and `file` is kept as `full`.
        query: ?source=chat_upload | tool_generated | agent_attachment
               &session_id=<conversation> (or the signed turn header): a
               private conversation's files are deleted when it ends
        auth: X-Entity-Id header (owner scoping)
        returns: asset metadata + variant URLs + public_url (see
                 ``asset_to_upload_response_dict``).

    GET    /v1/uploads/{asset_id}[?download=1] -> original bytes
                                                 (WebP for images, verbatim
                                                 for files; ?download=1 forces
                                                 Content-Disposition: attachment)
                                                 Images are at most 1568px: the
                                                 size models read.
    GET    /v1/uploads/{asset_id}/full[?download=1]
                                               -> the picture as it was sent, in its
                                                 own size and format, metadata removed;
                                                 the original when none was kept
    GET    /v1/uploads/{asset_id}/thumb        -> 256px variant (images only)
    GET    /v1/uploads/{asset_id}/preview      -> 1024px variant (images only)
    DELETE /v1/uploads/{asset_id}              -> owner-only delete

These routes wrap :class:`MediaStore` (TASK-223). The store handles
normalization, dedup, variant generation, and disk layout; this module
adds the HTTP surface: auth, content negotiation, caching headers, and
error mapping.

Auth model
----------

- ``POST`` requires the ``X-Entity-Id`` header — the value is recorded as
  ``owner_user_id`` and used by ``DELETE`` to gate access.
- ``DELETE`` keeps the existing owner and web-admin rules for non-bot
  callers. A signed bot turn can delete only a local picture copy attributed
  to that bot and user when it was saved. Older copies without verified
  attribution remain subject to the existing owner rules.
- ``GET`` of one asset has no owner check: whoever has its ID may open it. Like the rest of ``/v1/*`` it needs an API
  credential, or a signed playback link for that asset (docs/API_AUTH.md).

Limits
------

- Images (``image/jpeg`` / ``png`` / ``gif`` / ``webp``): 40 MB max raw, enough
  for a phone's largest photo or a full-page screenshot, which are kept as sent.
- Every other MIME (TASK-847) is stored verbatim as a ``file`` asset, capped
  by ``LLM_BAWT_MAX_FILE_UPLOAD_BYTES`` (default 100 MB). There is no MIME
  upload allowlist: arbitrary files may still be stored. Only explicit inert
  response types are served inline; every other type downloads. Responses
  carry nosniff and a sandbox (except PDFs, whose native viewer needs it
  omitted), so stored active content cannot execute in the BawtHub origin.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import mimetypes
import re
from datetime import datetime, timezone
from typing import Annotated, Literal, Optional
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse

from ...media import (
    MediaAssetNotFound,
    MediaStore,
    asset_to_upload_response_dict,
    get_media_store,
)
from ...media.store import is_agent_copy_by, is_mutable, is_private
from ...task_turn_context import TASK_TURN_CONTEXT_HEADER, TaskTurnContextError, open_task_turn_context
from ...media.asset_kinds import (
    IMAGE_KIND,
    IMAGE_MIME_TYPES,
    OCTET_STREAM,
    AssetKind,
    UnsupportedVariant,
    kind_for_mime,
    normalize_mime,
)
from ..http_errors import internal_error
from ..request_body import capped_route
from ...media.upload_limits import max_file_upload_bytes
from ...media.assets import bot_owner, is_listed
from .service_auth import media_admin, web_user

logger = logging.getLogger(__name__)


def _max_request_bytes() -> int:
    """The largest accepted upload, as base64 in a JSON body."""
    return max(MAX_RAW_UPLOAD_BYTES, max_file_upload_bytes()) * 4 // 3 + 64 * 1024


router = APIRouter(tags=["Uploads"], route_class=capped_route(_max_request_bytes, "Upload too large"))


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Hard cap on raw *image* upload size. The composer sends a smaller copy of
#: anything over it (``MAX_ORIGINAL_BYTES`` in ``useImageAttachments.ts``).
MAX_RAW_UPLOAD_BYTES = 40 * 1024 * 1024  # 40 MB


#: MIME types routed through the image pipeline. Kept under the historic
#: name for callers that imported it; everything else is now a ``file``.
ACCEPTED_MIME_TYPES = IMAGE_MIME_TYPES

#: Fallback MIME when nothing better is known (images always report WebP).
RESPONSE_MIME = "image/webp"

#: Explicit inert inline types. No text/* or image/* wildcard: XML, XHTML,
#: XSLT, SVG, JavaScript and unknown types must download (TASK-2375).
INLINE_MIME_TYPES = frozenset(
    {
        *IMAGE_MIME_TYPES, "image/avif", "image/bmp", "image/x-icon",
        "audio/mpeg", "audio/mp4", "audio/aac", "audio/ogg", "audio/webm",
        "audio/wav", "audio/x-wav", "audio/flac", "audio/x-flac",
        "video/mp4", "video/webm", "video/ogg", "video/quicktime",
        "application/pdf", "text/plain", "text/csv", "text/markdown", "application/json",
    }
)


def _response_mime(raw: str | None) -> str:
    """Normalize stored types; preserve only a simple charset parameter for text.

    Never reflect arbitrary stored parameters into a browser response. PDF is
    exactly application/pdf, to keep the sandbox exception unambiguous.
    """
    mime = normalize_mime(raw)
    if not re.fullmatch(r"[a-z0-9!#$&^_.+-]+/[a-z0-9!#$&^_.+-]+", mime):
        return OCTET_STREAM
    if mime in {"text/plain", "text/csv", "text/markdown", "application/json"}:
        charset = re.search(r';\s*charset\s*=\s*"?([a-zA-Z0-9._-]+)"?(?=\s*(?:;|$))', raw or "", re.I)
        if charset:
            return f"{mime}; charset={charset.group(1)}"
    return mime


def _safety_headers(mime: str) -> dict[str, str]:
    # Chromium's native PDF viewer cannot render a sandboxed document.
    headers = {"X-Content-Type-Options": "nosniff"}
    if mime != "application/pdf":
        headers["Content-Security-Policy"] = "sandbox"
    return headers

#: Longest filename we will store / echo in Content-Disposition.
MAX_FILENAME_CHARS = 200

#: One year, immutable — the URL is content-addressed so the bytes can
#: never change. Browsers can cache aggressively.
CACHE_CONTROL = "private, max-age=31536000, immutable"

#: Data URL regex: ``data:<mime>;base64,<payload>``. We require base64
#: encoding (the common case) and surface anything else as 400.
_DATA_URL_RE = re.compile(
    r"^data:(?P<mime>[\w.+/-]+);base64,(?P<payload>[A-Za-z0-9+/=\s]+)$"
)


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------


def _store() -> MediaStore:
    """Resolve the process-wide :class:`MediaStore`.

    Pulled out as a tiny wrapper so tests can monkeypatch a different
    accessor if they want isolation from the singleton.
    """
    return get_media_store()


def _require_entity_id(x_entity_id: Optional[str]) -> str:
    """Return the entity ID or raise 401 if missing.

    The existing service has no centralised auth middleware; we enforce
    presence here so producers know to wire the header. Treat empty or
    whitespace-only values the same as missing.
    """
    if not x_entity_id or not x_entity_id.strip():
        raise HTTPException(
            status_code=401,
            detail="X-Entity-Id header is required",
        )
    return x_entity_id.strip()


def _private_session(session_id: Optional[str], turn_context: Optional[str]) -> Optional[str]:
    """The private session an upload belongs to: the one it names, or the one
    the signed turn sending it runs in (TASK-4167)."""
    from ...sessions.persistence import is_private_session
    from ...sessions.private_media import private_session_of

    session_id = (session_id or "").strip()
    if is_private_session(session_id):
        return session_id
    if not turn_context:
        return None
    try:
        context = open_task_turn_context(turn_context)
    except TaskTurnContextError as e:
        # It can't be told whether that turn is private, so nothing is stored.
        raise HTTPException(status_code=401, detail=str(e)) from e
    return private_session_of(context)


# ---------------------------------------------------------------------------
# Body parsing
# ---------------------------------------------------------------------------


def decode_data_url(data_url: str) -> tuple[bytes, str]:
    """Return ``(raw_bytes, declared_mime)`` from a ``data:<mime>;base64,<...>`` URL.

    Raises 400 on malformed input. We trust the declared MIME only enough
    to gate it through the 415 check — the store re-derives the real
    format from the bytes via Pillow.
    """
    match = _DATA_URL_RE.match(data_url.strip())
    if not match:
        raise HTTPException(
            status_code=400,
            detail="data_url must be of form 'data:<mime>;base64,<payload>'",
        )
    declared_mime = match.group("mime").lower()
    payload = re.sub(r"\s+", "", match.group("payload"))
    try:
        raw = base64.b64decode(payload, validate=True)
    except ValueError as e:  # binascii.Error subclasses ValueError; describes the caller's input
        raise HTTPException(status_code=400, detail=f"data_url base64 decode failed: {e}") from e
    return raw, declared_mime


def _sanitize_filename(name: object) -> Optional[str]:
    """Reduce a caller-supplied filename to a safe display name, or ``None``.

    Basename only (both separators), control characters stripped, whitespace
    collapsed, capped at :data:`MAX_FILENAME_CHARS` while keeping the
    extension. Never used to build a storage path — keys are sha-derived —
    so this is about ``Content-Disposition`` hygiene and UI display.
    """
    if not isinstance(name, str):
        return None
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    base = "".join(ch for ch in base if ch.isprintable() and ch not in '"\x7f')
    base = re.sub(r"\s+", " ", base).strip().strip(".")
    if not base:
        return None
    if len(base) > MAX_FILENAME_CHARS:
        stem, dot, ext = base.rpartition(".")
        if dot and 0 < len(ext) <= 16 and stem:
            keep = MAX_FILENAME_CHARS - len(ext) - 1
            base = f"{stem[:keep]}.{ext}"
        else:
            base = base[:MAX_FILENAME_CHARS]
    return base


def _resolve_mime(declared_mime: Optional[str], filename: Optional[str]) -> str:
    """Pick the MIME we trust for kind routing + storage.

    The declared type wins when it is specific. ``curl -F file=@x.pdf`` and
    hand-rolled clients frequently send ``application/octet-stream`` (or
    nothing), so in that case fall back to the filename extension. Unknown
    → ``application/octet-stream``.
    """
    mime = normalize_mime(declared_mime)
    if (not mime or mime == OCTET_STREAM) and filename:
        guessed, _ = mimetypes.guess_type(filename, strict=False)
        if guessed:
            mime = guessed.lower()
    return mime or OCTET_STREAM


def _check_size(raw: bytes, kind: AssetKind) -> None:
    """Reject uploads over the per-kind cap (413)."""
    limit = MAX_RAW_UPLOAD_BYTES if kind is IMAGE_KIND else max_file_upload_bytes()
    if len(raw) > limit:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Upload too large: {len(raw)} bytes > {limit} byte limit "
                f"for kind={kind.name}"
            ),
        )


def _content_disposition(disposition: str, filename: str) -> str:
    """RFC 6266 header value with an ASCII fallback + UTF-8 ``filename*``."""
    ascii_name = filename.encode("ascii", "ignore").decode("ascii").replace('"', "") or "download"
    value = f'{disposition}; filename="{ascii_name}"'
    if ascii_name != filename:
        value += f"; filename*=UTF-8''{quote(filename)}"
    return value


def _display_filename(asset, mime: str, variant: str) -> str:
    """Filename for Content-Disposition: stored name, else ``<id><ext>``."""
    stored = getattr(asset, "filename", None) if asset is not None else None
    asset_id = getattr(asset, "id", None) or "asset"
    if getattr(asset, "kind", "image") == "image":
        # The stored filename (if any) describes the *source*, so swap in the
        # extension of what is served and tag the smaller variants.
        stem = stored.rsplit(".", 1)[0] if stored else asset_id
        if variant == "full":
            subtype = mime.rsplit("/", 1)[-1]
            return f"{stem}.{'jpg' if subtype == 'jpeg' else subtype}"
        suffix = "" if variant == "original" else f"-{variant}"
        return f"{stem}{suffix}.webp"
    if stored:
        return stored
    ext = mimetypes.guess_extension(mime, strict=False) or ""
    return f"{asset_id}{ext}"


# ---------------------------------------------------------------------------
# POST /v1/uploads
# ---------------------------------------------------------------------------


@router.post("/v1/uploads")
async def upload_asset(
    request: Request,
    source: str = Query(
        default="chat_upload",
        description="Provenance tag; one of chat_upload | tool_generated | agent_attachment",
    ),
    target_bot: Optional[str] = Query(
        default=None,
        description="Chat destination; a private (or unreadable) bot refuses storage (TASK-3360)",
    ),
    library: bool = Query(
        default=False,
        description="Add to the media library: full resolution, kept until its owner deletes it",
    ),
    made_by: Optional[str] = Query(
        default=None,
        description="The bot that made this picture; a private bot's stays out of the library and other bots' reach",
    ),
    session_id: Optional[str] = Query(
        default=None,
        description="Conversation the upload belongs to; a private one's files are deleted when it ends",
    ),
    local_picture_copy: Annotated[bool, Query(description="Save a local picture opened by a signed bot turn")] = False,
    x_entity_id: Optional[str] = Header(default=None, alias="X-Entity-Id"),
    turn_context: Optional[str] = Header(default=None, alias=TASK_TURN_CONTEXT_HEADER),
    file: Optional[UploadFile] = File(default=None),
    model_copy: Optional[UploadFile] = File(default=None),
):
    """Accept an image upload via multipart or JSON-with-data-URL.

    Two body shapes are supported (we sniff the content-type):

    - ``multipart/form-data`` with a ``file`` part. Standard browser form
      upload path.
    - ``application/json`` with ``{"data_url": "data:image/png;base64,...",
      "filename": "<optional>"}``. Used by paste/clipboard flows that
      already have a data URL in hand and don't want to round-trip
      through multipart.

    Returns the canonical upload-response dict — see
    :func:`asset_to_upload_response_dict` for the exact shape.
    """
    entity_id = _require_entity_id(x_entity_id)
    from ...sessions.private_attachments import bot_is_private

    copy_creator = None
    if local_picture_copy:
        if source != "agent_attachment" or library:
            raise HTTPException(status_code=400, detail="Expected an agent picture copy")
        if not turn_context:
            raise HTTPException(status_code=401, detail="Signed turn required")
        try:
            turn = open_task_turn_context(turn_context)
        except TaskTurnContextError as e:
            raise HTTPException(status_code=401, detail="Invalid signed turn") from e
        entity_id = turn.user_id
        copy_creator = turn.bot_id
    maker = copy_creator or (made_by or "").strip().lower()
    private_bot_id = maker if maker and await asyncio.to_thread(bot_is_private, maker) else None
    if library and private_bot_id:
        # The library lists everything in it, so a private bot's picture can't go there.
        raise HTTPException(status_code=409, detail="private_maker")
    if target_bot:
        # TASK-3360: the destination's current tags, read now, decide. A
        # stale client roster can't put a private bot's file in storage.
        if await asyncio.to_thread(bot_is_private, target_bot):
            raise HTTPException(status_code=409, detail="private_target")
    private_session = await asyncio.to_thread(_private_session, session_id, turn_context)

    content_type = (request.headers.get("content-type") or "").lower()

    raw: bytes
    declared_mime: str

    if "application/json" in content_type:
        try:
            body = await request.json()
        except HTTPException:  # too large
            raise
        except ValueError as e:  # JSON/Unicode decode errors describe the caller's input
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {e}") from e
        except Exception as e:
            raise internal_error(
                e, "Upload JSON body read failed", status_code=400, public="Invalid JSON body",
            ) from e
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")
        data_url = body.get("data_url")
        if not isinstance(data_url, str) or not data_url:
            raise HTTPException(
                status_code=400,
                detail="JSON body must include 'data_url' (string)",
            )
        raw, declared_mime = decode_data_url(data_url)
        filename = _sanitize_filename(body.get("filename"))
    elif file is not None:
        # FastAPI parses multipart for us; ``file.content_type`` may be
        # missing on hand-crafted requests — ``_resolve_mime`` then falls
        # back to the filename extension.
        raw = await file.read()
        declared_mime = (file.content_type or OCTET_STREAM).lower()
        filename = _sanitize_filename(file.filename)
    else:
        raise HTTPException(
            status_code=400,
            detail=(
                "Provide either a multipart 'file' field or a JSON body with 'data_url'"
            ),
        )

    mime = _resolve_mime(declared_mime, filename)
    kind = kind_for_mime(mime)
    _check_size(raw, kind)

    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload body")

    small = await model_copy.read() if model_copy is not None and kind is IMAGE_KIND else None
    if small:
        _check_size(small, kind)

    store = _store()
    if store.db is None:
        # Without the metadata DB the asset ID could never be read back.
        raise HTTPException(
            status_code=503,
            detail="Media metadata database unavailable; try again shortly",
        )
    try:
        # Image processing, blob writes and the metadata insert are all
        # blocking; run them off the event loop (TASK-2552).
        if library:
            asset = await asyncio.to_thread(
                store.add_to_library, raw, mime, entity_id, filename=filename)
        else:
            asset = await asyncio.to_thread(
                store.upload,
                raw_bytes=raw,
                original_mime=mime,
                source=source,
                owner_user_id=entity_id,
                filename=filename,
                kind=kind,
                private_bot_id=private_bot_id,
                for_bot=target_bot or maker or None,
                private_session=private_session,
                model_copy=small,
                **({"copy_creator": copy_creator} if copy_creator else {}),
            )
    except ValueError as e:
        # ``source`` not in ALLOWED_SOURCES surfaces here.
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise internal_error(e, "MediaStore.upload failed", public="upload failed") from e

    if getattr(asset, "caption_status", None) == "pending":
        from ...media.captioner import wake

        wake()  # TASK-3611: caption it in the background
    return JSONResponse(asset_to_upload_response_dict(asset))


# ---------------------------------------------------------------------------
# GET /v1/uploads/{asset_id}[/variant]
# ---------------------------------------------------------------------------


def _etag_matches(if_none_match: Optional[str], etag: str) -> bool:
    """Return True if any tag in an ``If-None-Match`` header matches ``etag``.

    Per RFC 7232 the header is a comma-separated list of entity-tags or the
    literal ``*``. We compare strong-only (we never emit a weak ETag) and
    tolerate optional surrounding whitespace.
    """
    if not if_none_match:
        return False
    candidates = [c.strip() for c in if_none_match.split(",")]
    if "*" in candidates:
        return True
    return etag in candidates


def _serve_variant(
    asset_id: str,
    variant: str,
    if_none_match: Optional[str] = None,
    *,
    download: bool = False,
) -> Response:
    """Read a variant from the store and wrap it in a cacheable response.

    Common helper for the three GET endpoints; consolidates the headers so
    the original / thumb / preview routes can't drift on caching policy.
    Honours ``If-None-Match`` by returning 304 *before* reading the blob —
    the DB-only ``stat`` call is enough to compute the ETag.

    Sync on purpose (TASK-3005): the GET routes are plain ``def`` so FastAPI
    runs this DB lookup and blob read in its threadpool, not on the event loop.

    TASK-847: every response carries ``Content-Disposition`` built from the
    stored filename. ``download=True`` (``?download=1``) or a MIME outside
    :data:`INLINE_MIME_TYPES` switches it from ``inline`` to ``attachment``.
    """
    store = _store()

    # Compute ETag from the asset row first so a conditional request never
    # has to read disk. ``stat`` is a single SELECT; if the asset is gone
    # we fall through to ``read_variant`` for a consistent 404 path.
    asset = store.stat(asset_id)
    etag = f'"{asset.sha256}"' if asset is not None else None
    if etag and variant == "full":
        etag = f'"{asset.sha256}-full"'

    # A private session's file must not outlive it in the browser's cache.
    uncached = asset is not None and (is_mutable(asset.storage_key) or is_private(asset.storage_key))
    cache_control = "no-store" if uncached else CACHE_CONTROL
    if not uncached and etag and _etag_matches(if_none_match, etag):
        if variant == "full":
            # Its type is only known from its bytes; the browser's copy has the headers.
            return Response(status_code=304, headers={"ETag": etag, "Cache-Control": CACHE_CONTROL})
        mime = _response_mime(asset.mime_type if variant == "original" else RESPONSE_MIME)
        disposition = "attachment" if download or normalize_mime(mime) not in INLINE_MIME_TYPES else "inline"
        return Response(
            status_code=304,
            headers={
                "ETag": etag, "Cache-Control": CACHE_CONTROL, **_safety_headers(mime),
                "Content-Disposition": _content_disposition(
                    disposition, _display_filename(asset, mime, variant)
                ),
            },
        )

    try:
        if variant == "full":
            data, mime, is_full = store.read_full(asset_id)
            if not is_full:
                # Sending the same picture again can add its full copy, so the
                # stand-in must not be cached under this address.
                variant, uncached, cache_control = "original", True, "no-store"
        else:
            data, mime = store.read_variant(asset_id, variant)  # type: ignore[arg-type]
    except MediaAssetNotFound:
        raise HTTPException(status_code=404, detail=f"Asset {asset_id!r} not found")
    except FileNotFoundError:
        # Row exists but blob is gone — treat as 404 from the client's
        # perspective; the actionable detail is logged for ops.
        logger.error("Asset %s has DB row but missing blob (variant=%s)", asset_id, variant)
        raise HTTPException(status_code=404, detail=f"Asset {asset_id!r} blob missing")
    except UnsupportedVariant as e:
        # The asset exists but this rendition doesn't (thumb of a PDF).
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    mime = _response_mime(mime)
    disposition = "attachment" if download or normalize_mime(mime) not in INLINE_MIME_TYPES else "inline"
    headers = {
        "Cache-Control": cache_control,
        **_safety_headers(mime),
        "Content-Disposition": _content_disposition(
            disposition, _display_filename(asset, mime, variant)
        ),
    }
    if etag and not uncached:
        headers["ETag"] = etag

    return Response(content=data, media_type=mime, headers=headers)


@router.get("/v1/uploads")
def list_assets(
    q: str = Query(default="", max_length=200),
    kind: Optional[Literal["image", "file"]] = None,
    source: Optional[Literal["chat_upload", "tool_generated", "agent_attachment"]] = None,
    limit: int = Query(default=48, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    since: Optional[datetime] = Query(default=None, description="Created at or after (ISO 8601)"),
    until: Optional[datetime] = Query(default=None, description="Created before (ISO 8601)"),
    signed_in: Annotated[str | None, Depends(web_user)] = None,
    admin: Annotated[str | None, Depends(media_admin)] = None,
):
    """The media library. Only signed-in admins also manage bot files.
    No S3 credentials or raw blob listing are exposed.
    """
    from ...media.serializers import asset_row_to_library_item

    store = _store()
    if store.db is None or getattr(store.db, "engine", None) is None:
        raise HTTPException(status_code=503, detail="Media registry unavailable")
    # A time without a zone is UTC, so it compares cleanly with timestamptz.
    since, until = (d.replace(tzinfo=timezone.utc) if d and d.tzinfo is None else d for d in (since, until))
    if since and until and since >= until:
        raise HTTPException(status_code=422, detail="'since' must be before 'until'")
    include_bots = bool(admin and admin == signed_in)
    page = store.db.browse(q=q, kind=kind, source=source, limit=limit, offset=offset,
                           since=since, until=until, owner=signed_in, include_bots=include_bots)
    page["items"] = [asset_row_to_library_item(row) for row in page["items"]]
    if include_bots:
        for item in page["items"]:
            item["can_delete"] = True
    return page


def _signed_playback(request: Request) -> None:
    """A URL carrying a playback signature is only ever as good as that signature.

    BawtHub's web server forwards signed speaker URLs without a sign-in
    (TASK-3818), so a bad one is refused in every API auth mode.
    """
    from ...api_auth import playback

    if "sig" in request.query_params and not playback.admits(request.scope):
        raise HTTPException(status_code=403, detail="This playback link is invalid or has expired")


@router.get("/v1/uploads/{asset_id}", dependencies=[Depends(_signed_playback)])
def get_original(
    asset_id: str,
    if_none_match: Optional[str] = Header(default=None, alias="If-None-Match"),
    download: bool = Query(
        default=False,
        description="Force Content-Disposition: attachment (save-as instead of inline view)",
    ),
) -> Response:
    """Return the original: 1568px-cap WebP for images, verbatim bytes for files."""
    return _serve_variant(asset_id, "original", if_none_match, download=download)


@router.get("/v1/uploads/{asset_id}/full")
def get_full(
    asset_id: str,
    if_none_match: Optional[str] = Header(default=None, alias="If-None-Match"),
    download: bool = Query(default=False, description="Save it instead of opening it"),
) -> Response:
    """Return the picture as it was sent; the original when no full copy was kept."""
    return _serve_variant(asset_id, "full", if_none_match, download=download)


@router.get("/v1/uploads/{asset_id}/thumb")
def get_thumb(
    asset_id: str,
    if_none_match: Optional[str] = Header(default=None, alias="If-None-Match"),
) -> Response:
    """Return the 256px thumb variant (Q80). Images only — 404 for files."""
    return _serve_variant(asset_id, "thumb", if_none_match)


@router.get("/v1/uploads/{asset_id}/preview")
def get_preview(
    asset_id: str,
    if_none_match: Optional[str] = Header(default=None, alias="If-None-Match"),
) -> Response:
    """Return the 1024px preview variant (Q82). Images only — 404 for files."""
    return _serve_variant(asset_id, "preview", if_none_match)


# ---------------------------------------------------------------------------
# DELETE /v1/uploads/{asset_id}
# ---------------------------------------------------------------------------


@router.delete("/v1/uploads/{asset_id}", status_code=204)
def delete_asset(
    asset_id: str,
    x_entity_id: Optional[str] = Header(default=None, alias="X-Entity-Id"),
    admin: Annotated[str | None, Depends(media_admin)] = None,
    turn_context: Annotated[str | None, Header(alias=TASK_TURN_CONTEXT_HEADER)] = None,
) -> Response:
    """Remove an owned file, a listed bot file for a verified admin, or a bot's own saved copy."""
    turn = None
    if turn_context is not None:
        try:
            turn = open_task_turn_context(turn_context)
        except TaskTurnContextError as e:
            raise HTTPException(status_code=401, detail="Invalid signed turn") from e
    entity_id = turn.user_id if turn is not None else _require_entity_id(x_entity_id)
    store = _store()

    asset = store.stat(asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail=f"Asset {asset_id!r} not found")

    if turn is not None:
        if asset.owner_user_id != turn.user_id or not is_agent_copy_by(asset, turn.bot_id):
            raise HTTPException(status_code=403, detail="Bots can only delete their own saved picture copies")
    # Ownerless files keep the existing cleanup rule for non-bot callers.
    elif asset.owner_user_id not in (None, entity_id) and not (
        admin == entity_id and is_listed(asset.model_dump())
        and bot_owner(store.db.engine, asset.owner_user_id)
    ):
        raise HTTPException(
            status_code=403,
            detail="X-Entity-Id does not match asset owner",
        )

    try:
        store.delete(asset_id)
    except Exception as e:
        raise internal_error(e, f"MediaStore.delete failed for {asset_id}", public="Delete failed") from e

    return Response(status_code=204)
