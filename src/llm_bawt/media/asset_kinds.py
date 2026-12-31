"""Asset-kind strategies for :class:`llm_bawt.media.store.MediaStore` (TASK-847).

MediaStore was image-only through TASK-266: every upload went through the
Pillow → WebP pipeline and produced three variants. TASK-847 opens the store
to arbitrary file types so agents can hand the user a link to *any* artifact
(PDF, log, zip, csv, …) they produce.

Rather than sprinkling ``if kind == "file"`` through ``upload`` /
``read_variant`` / ``delete``, everything that differs per kind lives on a
strategy object:

``ImageAssetKind`` (``kind='image'``)
    Strip metadata, cap at 1568px (a long picture keeps its size, TASK-4662),
    encode WebP Q85, derive ``thumb`` (256) + ``preview`` (1024). sha256 is
    computed on the *normalised* original so identical screenshots dedup, and
    on the ``full`` copy as well where one is kept.
    "original" is therefore the size models read. A picture a person sent, or
    a bot made, also keeps a ``full`` copy: its own pixels, minus the metadata
    (TASK-5127).

``FileAssetKind`` (``kind='file'``)
    Opaque bytes stored verbatim under ``files/<aa>/<bb>/<sha>`` with the
    declared MIME preserved. One ``original`` variant only; asking for
    ``thumb`` / ``preview`` raises :class:`UnsupportedVariant`, which the
    HTTP layer maps to 404.

MediaStore stays kind-agnostic: it asks the strategy to *prepare* raw bytes
into ``(sha256, mime, size, dims, blobs)``, writes the blobs, and records the
row. On read / delete it resolves the strategy from the row's ``kind`` column
and asks it for the backend keys. Adding a third kind (say, ``video`` with a
poster frame) is a new subclass + one registry entry — no store changes.

Selecting a kind for an upload
------------------------------
:func:`kind_for_mime` routes the four image MIMEs Pillow handles reliably
(jpeg/png/gif/webp) to ``image`` and everything else — including exotic image
types like SVG/HEIC that would either fail or lose meaning in the WebP
pipeline — to ``file``. Callers can force a kind explicitly.
"""

from __future__ import annotations

import hashlib
import io
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import ClassVar

from PIL import Image, ImageOps

from .strip_metadata import strip_metadata

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Image tuning constants — kept here (not in store.py) so the strategy that
# uses them is self-contained. ``store`` re-exports them for back-compat.
# ---------------------------------------------------------------------------

#: Longest-edge cap. Stays under Anthropic's ~1.15 MP recommendation for
#: any aspect ratio you'll see in practice.
MAX_LONG_EDGE = 1568

#: Longest edge WebP can hold: the only cap on a picture kept at full size.
WEBP_MAX_EDGE = 16383

#: Most bytes a tall picture may take at the size models read; a heavier one is
#: shrunk until it fits, as the browser did before upload (``tallPicture.ts``).
TALL_MAX_BYTES = 10 * 1024 * 1024

#: Largest picture decoded, in pixels: about 200 MB of memory at 4 bytes each.
MAX_DECODED_PIXELS = 50_000_000

#: Pillow decoders an uploaded or linked picture may reach.
READABLE_FORMATS = ("JPEG", "PNG", "GIF", "WEBP", "BMP", "ICO")

#: Quality settings for the WebP encoder. Q85 is the screenshot/photo sweet
#: spot; Q80/Q82 for derived variants where we want a smaller payload.
ORIGINAL_WEBP_QUALITY = 85
THUMB_WEBP_QUALITY = 80
PREVIEW_WEBP_QUALITY = 82
FULL_SIZE_WEBP_QUALITY = 92

#: WebP encode effort. ``method=6`` is the maximum — slow on encode (we
#: only do this once per asset thanks to dedup) but produces materially
#: smaller files vs the default ``method=4``.
WEBP_METHOD = 6

#: A full-size picture has up to 20 times the pixels, so it takes less effort.
FULL_SIZE_WEBP_METHOD = 4

THUMB_MAX = (256, 256)
PREVIEW_MAX = (1024, 1024)

#: Three on-disk subdirectories, one per image variant.
VARIANT_DIRS: dict[str, str] = {
    "original": "originals",
    "thumb": "thumb_256",
    "preview": "preview_1024",
}

VARIANT_MIME = "image/webp"

#: Subdirectory for full-size copies. They keep their own format, so their keys
#: have no extension and their type is read from the bytes.
FULL_DIR = "full"

#: Subdirectory for opaque (non-image) files.
FILES_DIR = "files"

#: MIME types routed through the image pipeline. Anything else is a file.
IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})

OCTET_STREAM = "application/octet-stream"


def image_format(raw: bytes) -> str | None:
    """'png', 'jpeg', 'webp' or 'gif' from the first bytes; None for anything else."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    return None


class UnsupportedVariant(ValueError):
    """The requested variant does not exist for this asset kind.

    Subclasses ``ValueError`` so pre-TASK-847 callers that caught the old
    "variant must be one of …" ``ValueError`` keep working; the uploads route
    maps it to 404 (the asset exists, that rendition of it does not).
    """


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreparedBlob:
    """One backend object to write for an asset."""

    variant: str
    key: str
    data: bytes
    mime: str


@dataclass(frozen=True)
class PreparedAsset:
    """Everything MediaStore needs to persist an upload, kind-independent."""

    sha256: str
    mime_type: str
    size_bytes: int
    width: int | None
    height: int | None
    blobs: tuple[PreparedBlob, ...]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def normalize_mime(mime: str | None) -> str:
    """``'Image/PNG; charset=x'`` → ``'image/png'``; empty/None → ``''``."""
    if not mime:
        return ""
    return mime.split(";")[0].strip().lower()


def shard_key(subdir: str, sha256_hex: str, suffix: str = "") -> str:
    """Return ``<subdir>/<aa>/<bb>/<sha><suffix>``.

    Backend-agnostic relative key. For the FS backend this joins under
    ``MediaStore.root``; for S3 the factory prepends ``blobs/`` so MediaStore
    + MediaStorage can share one bucket without colliding. The two-level
    shard mirrors :class:`llm_bawt.media.storage.MediaStorage` so anyone
    walking the tree sees the same fan-out everywhere.
    """
    return f"{subdir}/{sha256_hex[:2]}/{sha256_hex[2:4]}/{sha256_hex}{suffix}"


def picture_shape(raw_bytes: bytes) -> tuple[int, int, str]:
    """``(width, height, MIME)`` as shown, read from the header without decoding a pixel."""
    with Image.open(io.BytesIO(raw_bytes), formats=READABLE_FORMATS) as src:
        width, height = src.size
        if src.getexif().get(0x0112, 1) >= 5:  # stored on its side
            width, height = height, width
        return width, height, Image.MIME.get(src.format or "", "")


def is_tall(width: int | None, height: int | None, mime: str | None) -> bool:
    """Whether shrinking this picture to a model's size would make its text unreadable.

    Either far taller than any phone screen, or a big page. A photo may have as
    many pixels as a page and lose nothing, so a JPEG counts only by its shape.
    The browser applies the same rule before upload (``tallPicture.ts``).
    """
    if not width or not height:
        return False
    if height > MAX_LONG_EDGE and height >= width * 2.7:
        return True
    if normalize_mime(mime) == "image/jpeg" or height <= 2400 or height < width * 1.65:
        return False
    phone_screen = height <= 3200 and width * 2.1 <= height <= width * 2.5
    return not phone_screen


class PictureTooLarge(ValueError):
    """Decoding this picture would take too much memory."""


def _decode_picture(raw_bytes: bytes, max_edge: int = MAX_LONG_EDGE) -> Image.Image:
    """Decode, turn upright, shrink to ``max_edge`` and drop all metadata.

    The pixel limit is checked before any pixel is decoded, and every copy is
    made after the shrink where that gives the same picture.
    """
    try:
        src = Image.open(io.BytesIO(raw_bytes), formats=READABLE_FORMATS)
    except Image.DecompressionBombError as error:
        raise PictureTooLarge("picture has too many pixels") from error
    # A JPEG can be decoded at a fraction of its size, so a phone's largest
    # photos stay under the limit. No effect on other formats.
    src.draft(None, (max_edge, max_edge))
    if src.width * src.height > MAX_DECODED_PIXELS:
        raise PictureTooLarge(
            f"picture is too large: {src.width}x{src.height}, over {MAX_DECODED_PIXELS // 1_000_000} megapixels")
    src.load()

    # Apply EXIF orientation to the pixels before the metadata is dropped,
    # so phone photos keep displaying upright.
    ImageOps.exif_transpose(src, in_place=True)

    # Collapse exotic color modes. Preserve alpha, including palette (P) and
    # colour-key ("transparency" info) transparency.
    alpha = src.mode in ("RGBA", "LA", "PA") or "transparency" in src.info
    mode = "RGBA" if alpha else "RGB"
    if src.mode != mode:
        src = src.convert(mode)
    if max(src.size) > max_edge:
        src.thumbnail((max_edge, max_edge), Image.LANCZOS)

    # Rebuilding from just the pixel buffer IS the EXIF / ICC / XMP strip.
    return Image.frombytes(mode, src.size, src.tobytes())


def _webp(image: Image.Image, quality: int, method: int = WEBP_METHOD) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="WEBP", quality=quality, method=method, exif=b"", icc_profile=None)
    return buf.getvalue()


def _tall_within_limit(image: Image.Image) -> Image.Image:
    """``image``, or a smaller copy of it that takes at most ``TALL_MAX_BYTES``."""
    fitted, scale = image, 1.0
    while scale > 0.25 and len(_webp(fitted, ORIGINAL_WEBP_QUALITY, FULL_SIZE_WEBP_METHOD)) > TALL_MAX_BYTES:
        scale *= 0.75
        fitted = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                              Image.Resampling.LANCZOS)
    return fitted


def _normalize_to_original(raw_bytes: bytes, *, full_size: bool = False) -> tuple[bytes, Image.Image, int, int]:
    """Run the full image normalization pipeline on raw bytes.

    ``full_size`` keeps the picture's own resolution instead of the chat cap.

    Returns ``(stored_original_webp_bytes, normalized_image, width, height)``
    where ``normalized_image`` is a Pillow Image kept in memory so the
    caller can derive the thumb / preview variants without decoding the
    WebP we just produced.
    """
    try:
        normalized = _decode_picture(raw_bytes, WEBP_MAX_EDGE if full_size else MAX_LONG_EDGE)
    except PictureTooLarge:
        raise
    except Exception as error:  # Pillow raises many types on a damaged file
        raise ValueError(f"unreadable picture: {type(error).__name__}") from error

    # Encode WebP. Single frame — animated GIFs collapse to their
    # first frame (intentional).
    original_bytes = (_webp(normalized, FULL_SIZE_WEBP_QUALITY, FULL_SIZE_WEBP_METHOD) if full_size
                      else _webp(normalized, ORIGINAL_WEBP_QUALITY))
    return original_bytes, normalized, normalized.size[0], normalized.size[1]


def model_image(raw_bytes: bytes) -> bytes:
    """Any stored picture as a WebP a vision model takes: upright, at most
    ``MAX_LONG_EDGE`` on its long side, first frame only. ValueError when it
    isn't one of the formats read here."""
    return _normalize_to_original(raw_bytes)[0]


def full_picture(raw_bytes: bytes) -> bytes:
    """The picture at its own size with its metadata removed (TASK-5127).

    The pixels are left as they were sent, except in a file that can't be
    rebuilt that way: that one becomes a PNG, which loses nothing either.
    """
    width, height, mime = picture_shape(raw_bytes)
    try:
        with Image.open(io.BytesIO(raw_bytes), formats=READABLE_FORMATS) as src:
            orientation = src.getexif().get(0x0112, 1)
        if orientation not in range(1, 9):
            orientation = 1
        full = strip_metadata(raw_bytes, image_format(raw_bytes), orientation)
        if picture_shape(full) == (width, height, mime):
            return full
        logger.warning("full-size %s changed shape without its metadata; re-encoding", mime)
    except ValueError as error:
        logger.info("full-size %s is re-encoded: %s", mime, error)
    buf = io.BytesIO()
    _decode_picture(raw_bytes, max(width, height)).save(buf, format="PNG")
    return buf.getvalue()


def _encode_variant(normalized: Image.Image, max_size: tuple[int, int], quality: int) -> bytes:
    """Derive a fit-inside WebP variant from the already-normalized image."""
    img = normalized.copy()
    img.thumbnail(max_size, Image.LANCZOS)
    return _webp(img, quality)


# ---------------------------------------------------------------------------
# Strategy ABC
# ---------------------------------------------------------------------------


class AssetKind(ABC):
    """Per-kind policy: how bytes are prepared and where they live."""

    #: Value stored in ``media_assets.kind``.
    name: ClassVar[str]
    #: Servable variant names, ``original`` first.
    variants: ClassVar[tuple[str, ...]]

    @abstractmethod
    def prepare(self, raw: bytes, declared_mime: str) -> PreparedAsset:
        """Turn raw upload bytes into the blobs + metadata to persist."""

    @abstractmethod
    def blob_key(self, variant: str, sha256_hex: str) -> str:
        """Backend key for ``variant`` of the asset with this sha.

        :raises UnsupportedVariant: if this kind has no such variant.
        """

    def with_full(self, prepared: PreparedAsset, raw: bytes) -> PreparedAsset:
        """The same asset, also keeping ``raw`` at full size where ``prepare`` shrank it."""
        return prepared

    def owned_by(self, prepared: PreparedAsset, bot_id: str) -> PreparedAsset:
        """The same picture as this private bot's own copy.

        Assets with one sha share a row and its blobs, so a private copy is
        keyed by the bot as well: it never joins, or lends its privacy to, the
        same bytes stored by anyone else, and deleting one leaves the other.
        """
        return self._keyed(prepared, f"private:{bot_id}:{prepared.sha256}")

    def _keyed(self, prepared: PreparedAsset, identity: str) -> PreparedAsset:
        """The same asset under a sha made from ``identity``."""
        sha = hashlib.sha256(identity.encode()).hexdigest()
        blobs = tuple(replace(blob, key=self.blob_key(blob.variant, sha)) for blob in prepared.blobs)
        return replace(prepared, sha256=sha, blobs=blobs)

    def require_variant(self, variant: str) -> None:
        if variant not in self.variants:
            raise UnsupportedVariant(
                f"variant {variant!r} not available for kind={self.name!r}; "
                f"expected one of {list(self.variants)!r}"
            )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<AssetKind {self.name}>"


class ImageAssetKind(AssetKind):
    """Normalised WebP + thumb/preview — the original MediaStore contract."""

    name = "image"
    variants = ("original", "thumb", "preview", "full")

    def __init__(self, *, full_size: bool = False) -> None:
        self.full_size = full_size

    @staticmethod
    def _keeps_size(raw: bytes) -> bool:
        """A long picture stays readable only at full size (TASK-4662)."""
        try:
            return is_tall(*picture_shape(raw))
        except Exception:  # unreadable: normalizing says why
            return False

    def blob_key(self, variant: str, sha256_hex: str) -> str:
        self.require_variant(variant)
        if variant == "full":
            return shard_key(FULL_DIR, sha256_hex)
        return shard_key(VARIANT_DIRS[variant], sha256_hex, ".webp")

    def with_full(self, prepared: PreparedAsset, raw: bytes) -> PreparedAsset:
        try:
            data = full_picture(raw)
        except Exception as error:  # the model-size copy is already made, so the upload still works
            logger.warning("no full-size copy kept: %s: %s", type(error).__name__, error)
            return prepared
        mime = f"image/{image_format(data)}"
        blob = PreparedBlob("full", self.blob_key("full", prepared.sha256), data, mime)
        # Two pictures can shrink to one small copy (GIFs that start alike), so
        # the full one is part of what makes them the same asset.
        return self._keyed(replace(prepared, blobs=(*prepared.blobs, blob)),
                           f"full:{prepared.sha256}:{hashlib.sha256(data).hexdigest()}")

    def prepare(self, raw: bytes, declared_mime: str) -> PreparedAsset:
        tall = not self.full_size and self._keeps_size(raw)
        original_bytes, normalized, width, height = _normalize_to_original(raw, full_size=self.full_size or tall)
        if tall and len(raw) > TALL_MAX_BYTES:
            fitted = _tall_within_limit(normalized)
            if fitted is not normalized:
                normalized, (width, height) = fitted, fitted.size
                original_bytes = _webp(fitted, FULL_SIZE_WEBP_QUALITY, FULL_SIZE_WEBP_METHOD)
        sha256_hex = hashlib.sha256(original_bytes).hexdigest()
        # Variants derive from the same normalized buffer (NOT re-decoding
        # the WebP we just produced — that would stack lossy compression).
        thumb_bytes = _encode_variant(normalized, THUMB_MAX, THUMB_WEBP_QUALITY)
        preview_bytes = _encode_variant(normalized, PREVIEW_MAX, PREVIEW_WEBP_QUALITY)
        blobs = (
            PreparedBlob("original", self.blob_key("original", sha256_hex), original_bytes, VARIANT_MIME),
            PreparedBlob("thumb", self.blob_key("thumb", sha256_hex), thumb_bytes, VARIANT_MIME),
            PreparedBlob("preview", self.blob_key("preview", sha256_hex), preview_bytes, VARIANT_MIME),
        )
        return PreparedAsset(
            sha256=sha256_hex,
            mime_type=VARIANT_MIME,
            size_bytes=len(original_bytes),
            width=width,
            height=height,
            blobs=blobs,
        )


class FileAssetKind(AssetKind):
    """Opaque bytes, stored verbatim. One variant, MIME preserved."""

    name = "file"
    variants = ("original",)

    def blob_key(self, variant: str, sha256_hex: str) -> str:
        self.require_variant(variant)
        # No extension on the key: it must be reconstructible from the sha
        # alone (dedup means two different filenames can share one blob).
        return shard_key(FILES_DIR, sha256_hex)

    def prepare(self, raw: bytes, declared_mime: str) -> PreparedAsset:
        mime = normalize_mime(declared_mime) or OCTET_STREAM
        sha256_hex = hashlib.sha256(raw).hexdigest()
        return PreparedAsset(
            sha256=sha256_hex,
            mime_type=mime,
            size_bytes=len(raw),
            width=None,
            height=None,
            blobs=(PreparedBlob("original", self.blob_key("original", sha256_hex), raw, mime),),
        )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

IMAGE_KIND = ImageAssetKind()
FILE_KIND = FileAssetKind()

#: How a library picture is prepared; stored and read back as ``image``.
FULL_SIZE_IMAGE_KIND = ImageAssetKind(full_size=True)

KINDS: dict[str, AssetKind] = {k.name: k for k in (IMAGE_KIND, FILE_KIND)}

#: Allowed values for ``media_assets.kind``.
ALLOWED_KINDS: tuple[str, ...] = tuple(KINDS)


def kind_by_name(name: str | None) -> AssetKind:
    """Resolve a ``media_assets.kind`` value. ``None``/'' → image (legacy rows).

    :raises ValueError: for an unknown kind name.
    """
    if not name:
        return IMAGE_KIND
    try:
        return KINDS[name]
    except KeyError:
        raise ValueError(f"unknown asset kind {name!r}; expected one of {ALLOWED_KINDS!r}") from None


def kind_for_row(row: dict) -> AssetKind:
    """Strategy for a ``media_assets`` row dict (pre-TASK-847 rows have no ``kind``)."""
    return kind_by_name(row.get("kind"))


def kind_for_mime(mime: str | None) -> AssetKind:
    """Pick the upload strategy for a declared MIME type."""
    return IMAGE_KIND if normalize_mime(mime) in IMAGE_MIME_TYPES else FILE_KIND
