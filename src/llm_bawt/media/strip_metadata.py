"""Remove what a picture says about its owner without re-encoding its pixels (TASK-5127).

Each format is rebuilt from the parts that draw the picture: pixels, colours,
transparency, animation. The colour profile is rebuilt too, without its text
(:mod:`.color_profile`). Everything else is left out (EXIF with its
location, XMP, comments, embedded thumbnails), and so is anything after the
picture's end, where phones put motion clips and extra copies that carry their
own metadata. A list of what stays, not of what goes, so an unknown part is
dropped.

:func:`strip_metadata` raises ``ValueError`` for a picture it can't rebuild.
"""

from __future__ import annotations

import re
import struct
import zlib
from collections.abc import Iterator

from .color_profile import plain_profile

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_KEEP = frozenset({
    b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND",
    b"cHRM", b"gAMA", b"sBIT", b"sRGB", b"cICP", b"mDCV", b"cLLI", b"bKGD", b"hIST", b"pHYs",
    b"acTL", b"fcTL", b"fdAT",  # animation
})

_WEBP_KEEP = frozenset({b"VP8 ", b"VP8L", b"ALPH", b"ANIM"})
_WEBP_ICC_FLAG = 0x20
_WEBP_EXIF_AND_XMP_FLAGS = 0x08 | 0x04

#: Largest colour profile unpacked from a PNG.
_MAX_PROFILE_BYTES = 8 * 1024 * 1024

#: Tables, frame headers and restart intervals: all a JPEG needs to be drawn.
_JPEG_KEEP = frozenset({0xDB, 0xDC, 0xDD, *range(0xC0, 0xD0)} - {0xC8})
_JPEG_FRAMES = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
_JPEG_ICC = b"ICC_PROFILE\x00"
_JPEG_ICC_PART = 65_519

#: The end of a JPEG scan: a marker that is neither a stuffed byte, a restart nor padding.
_JPEG_SCAN_END = re.compile(rb"\xff[^\x00\xd0-\xd7\xff]")

#: GIF application extensions that say how often an animation repeats.
_GIF_LOOPS = (b"NETSCAPE2.0", b"ANIMEXTS1.0")


def _orientation_exif(orientation: int) -> bytes:
    """An EXIF segment holding nothing but which way up the picture goes."""
    tiff = struct.pack(">2sHIHHHIHHI", b"MM", 42, 8, 1, 0x0112, 3, 1, orientation, 0, 0)
    payload = b"Exif\x00\x00" + tiff
    return b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload


def _jpeg_profile(parts: dict[int, bytes]) -> bytes:
    """The segments holding the colour profile that came in ``parts``."""
    profile = plain_profile(b"".join(parts[number] for number in sorted(parts)))
    pieces = [profile[at:at + _JPEG_ICC_PART] for at in range(0, len(profile), _JPEG_ICC_PART)]
    return b"".join(
        b"\xff\xe2" + struct.pack(">H", len(piece) + 16) + _JPEG_ICC + bytes([number, len(pieces)]) + piece
        for number, piece in enumerate(pieces, 1))


def _strip_jpeg(raw: bytes, orientation: int) -> bytes:
    out = [raw[:2]]
    exif = _orientation_exif(orientation) if 2 <= orientation <= 8 else b""
    profile: dict[int, bytes] = {}
    frame_at: int | None = None  # where in ``out`` the first frame header is
    at = 2
    while True:
        if raw[at] != 0xFF:
            raise ValueError("damaged JPEG")
        while raw[at + 1] == 0xFF:  # padding before a marker
            at += 1
        marker = raw[at + 1]
        if marker == 0xD9:
            return b"".join(out) + b"\xff\xd9"
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:  # these have no length
            at += 2
            continue
        end = at + 2 + struct.unpack_from(">H", raw, at + 2)[0]
        payload = raw[at + 4:end]
        if marker == 0xE0:
            if payload.startswith(b"JFIF\x00") and len(payload) >= 14:
                # Rewritten without the thumbnail it may carry.
                out.append(b"\xff\xe0\x00\x10" + payload[:12] + b"\x00\x00")
            at = end
            continue
        if exif:  # after JFIF, which has to come first
            out.append(exif)
            exif = b""
        if marker == 0xE2 and payload.startswith(_JPEG_ICC) and len(payload) > 14:
            profile[payload[12]] = payload[14:]
        elif marker == 0xEE and payload.startswith(b"Adobe") and len(payload) >= 12:
            out.append(b"\xff\xee\x00\x0e" + payload[:12])  # says how the colours are stored
        elif marker == 0xDA:
            if frame_at is None:
                raise ValueError("damaged JPEG")
            if profile:  # complete by now, and read no later than the frame header
                out.insert(frame_at, _jpeg_profile(profile))
                profile = {}
            scan = _JPEG_SCAN_END.search(raw, end)
            if scan is None:
                raise ValueError("JPEG has no end")
            end = scan.start()
            out.append(raw[at:end])
        elif marker in _JPEG_KEEP:
            if frame_at is None and marker in _JPEG_FRAMES:
                frame_at = len(out)
            out.append(raw[at:end])
        at = end


def _png_profile(data: bytes) -> bytes:
    """An iCCP chunk with the same colours and no text."""
    packed = data[data.index(b"\x00") + 2:]  # after its name and the compression method
    try:
        profile = plain_profile(zlib.decompressobj().decompress(packed, _MAX_PROFILE_BYTES))
    except zlib.error:
        return b""
    if not profile:
        return b""
    body = b"iCCP" + b"profile\x00\x00" + zlib.compress(profile)
    return struct.pack(">I", len(body) - 4) + body + struct.pack(">I", zlib.crc32(body))


def _strip_png(raw: bytes) -> bytes:
    out = [_PNG_SIGNATURE]
    at = len(_PNG_SIGNATURE)
    while True:
        length, name = struct.unpack_from(">I4s", raw, at)
        end = at + 12 + length
        if end > len(raw):
            raise ValueError("PNG has no end")
        if name in _PNG_KEEP:
            out.append(raw[at:end])
        elif name == b"iCCP":
            out.append(_png_profile(raw[at + 8:end - 4]))
        if name == b"IEND":
            return b"".join(out)
        at = end


def _webp_chunks(data: bytes) -> Iterator[tuple[bytes, bytes]]:
    at = 0
    while at + 8 <= len(data):
        name, length = struct.unpack_from("<4sI", data, at)
        end = at + 8 + length
        if end > len(data):
            raise ValueError("damaged WebP")
        yield name, data[at + 8:end]
        at = end + length % 2


def _webp_chunk(name: bytes, data: bytes) -> bytes:
    return name + struct.pack("<I", len(data)) + data + b"\x00" * (len(data) % 2)


def _strip_webp(raw: bytes) -> bytes:
    stop = 8 + struct.unpack_from("<I", raw, 4)[0]
    if stop > len(raw):
        raise ValueError("WebP has no end")
    chunks = list(_webp_chunks(raw[12:stop]))
    profile = next((plain_profile(data) for name, data in chunks if name == b"ICCP"), b"")
    body = b"WEBP"
    for name, data in chunks:
        if name == b"VP8X":
            flags = data[0] & ~(_WEBP_EXIF_AND_XMP_FLAGS | (0 if profile else _WEBP_ICC_FLAG))
            body += _webp_chunk(name, bytes([flags]) + data[1:10])
            if profile:
                body += _webp_chunk(b"ICCP", profile)
        elif name == b"ANMF":  # a frame, with chunks of its own after 16 bytes of placing and timing
            body += _webp_chunk(name, data[:16] + b"".join(
                _webp_chunk(*part) for part in _webp_chunks(data[16:]) if part[0] in _WEBP_KEEP))
        elif name in _WEBP_KEEP:
            body += _webp_chunk(name, data)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _strip_gif(raw: bytes) -> bytes:
    def colour_table(flags: int) -> int:
        return 3 << ((flags & 7) + 1) if flags & 0x80 else 0

    def after_blocks(at: int) -> int:
        while raw[at]:
            at += raw[at] + 1
        return at + 1

    at = 13 + colour_table(raw[10])
    out = [raw[:at]]
    while raw[at] != 0x3B:
        if raw[at] == 0x2C:
            end = after_blocks(at + 10 + colour_table(raw[at + 9]) + 1)
            out.append(raw[at:end])
        elif raw[at] == 0x21:
            end = after_blocks(at + 2)
            label = raw[at + 1]
            if label == 0xF9 and raw[at + 2] == 4:  # timing and transparency
                out.append(raw[at:at + 7] + b"\x00")
            elif label == 0xFF and raw[at + 3:at + 14] in _GIF_LOOPS and raw[at + 14:at + 16] == b"\x03\x01":
                out.append(raw[at:at + 18] + b"\x00")
        else:
            raise ValueError("damaged GIF")
        at = end
    return b"".join(out) + b"\x3b"


def strip_metadata(raw: bytes, fmt: str | None, orientation: int = 1) -> bytes:
    """``raw`` with the same pixels and no metadata.

    ``fmt`` is what :func:`~llm_bawt.media.asset_kinds.image_format` calls it.
    A JPEG keeps ``orientation`` (EXIF 1-8), the one hidden value that changes
    how it looks; other formats must be turned upright by re-encoding.
    """
    try:
        if fmt == "jpeg":
            return _strip_jpeg(raw, orientation)
        if orientation == 1 and fmt == "png":
            return _strip_png(raw)
        if orientation == 1 and fmt == "webp":
            return _strip_webp(raw)
        if orientation == 1 and fmt == "gif":
            return _strip_gif(raw)
    except (IndexError, struct.error) as error:
        raise ValueError(f"damaged {fmt}") from error
    raise ValueError(f"can't strip {fmt} with orientation {orientation}")
