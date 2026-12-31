"""Remove what a picture says about its owner without re-encoding its pixels (TASK-5127).

Each format is rebuilt from the parts that draw the picture: pixels, colour
profile, transparency, animation. Everything else is left out (EXIF with its
location, XMP, comments, embedded thumbnails), and so is anything after the
picture's end, where phones put motion clips and extra copies that carry their
own metadata. A list of what stays, not of what goes, so an unknown part is
dropped.

:func:`strip_metadata` raises ``ValueError`` for a picture it can't rebuild.
"""

from __future__ import annotations

import re
import struct

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_KEEP = frozenset({
    b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND",
    b"cHRM", b"gAMA", b"iCCP", b"sBIT", b"sRGB", b"cICP", b"mDCV", b"cLLI", b"bKGD", b"hIST", b"pHYs",
    b"acTL", b"fcTL", b"fdAT",  # animation
})

_WEBP_KEEP = frozenset({b"VP8X", b"VP8 ", b"VP8L", b"ALPH", b"ICCP", b"ANIM", b"ANMF"})
_WEBP_EXIF_AND_XMP_FLAGS = 0x08 | 0x04

#: The end of a JPEG scan: a marker that is neither a stuffed byte, a restart nor padding.
_JPEG_SCAN_END = re.compile(rb"\xff[^\x00\xd0-\xd7\xff]")

#: GIF application extensions that say how often an animation repeats.
_GIF_LOOPS = (b"NETSCAPE2.0", b"ANIMEXTS1.0")


def _orientation_exif(orientation: int) -> bytes:
    """An EXIF segment holding nothing but which way up the picture goes."""
    tiff = struct.pack(">2sHIHHHIHHI", b"MM", 42, 8, 1, 0x0112, 3, 1, orientation, 0, 0)
    payload = b"Exif\x00\x00" + tiff
    return b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload


def _strip_jpeg(raw: bytes, orientation: int) -> bytes:
    out = [raw[:2]]
    exif = _orientation_exif(orientation) if 2 <= orientation <= 8 else b""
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
        colour = (marker == 0xE2 and payload.startswith(b"ICC_PROFILE\x00")
                  or marker == 0xEE and payload.startswith(b"Adobe"))
        if marker == 0xDA:
            scan = _JPEG_SCAN_END.search(raw, end)
            if scan is None:
                raise ValueError("JPEG has no end")
            end = scan.start()
            out.append(raw[at:end])
        elif colour or not (0xE0 <= marker <= 0xEF or marker == 0xFE):
            out.append(raw[at:end])
        at = end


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
        if name == b"IEND":
            return b"".join(out)
        at = end


def _strip_webp(raw: bytes) -> bytes:
    out = []
    at, stop = 12, 8 + struct.unpack_from("<I", raw, 4)[0]
    if stop > len(raw):
        raise ValueError("WebP has no end")
    while at + 8 <= stop:
        name, length = struct.unpack_from("<4sI", raw, at)
        end = at + 8 + length
        if end > stop:
            raise ValueError("damaged WebP")
        if name in _WEBP_KEEP:
            data = raw[at + 8:end]
            if name == b"VP8X":
                data = bytes([data[0] & ~_WEBP_EXIF_AND_XMP_FLAGS]) + data[1:]
            out.append(raw[at:at + 8] + data + b"\x00" * (length % 2))
        at = end + length % 2
    body = b"WEBP" + b"".join(out)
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
            keep = True
        elif raw[at] == 0x21:
            end = after_blocks(at + 2)
            label = raw[at + 1]
            # 0xF9 is timing and transparency, 0x01 is text drawn on the picture.
            keep = label in (0xF9, 0x01) or label == 0xFF and raw[at + 3:at + 14] in _GIF_LOOPS
        else:
            raise ValueError("damaged GIF")
        if keep:
            out.append(raw[at:end])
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
