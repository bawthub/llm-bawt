"""Rebuild a picture's ICC colour profile without the text it carries (TASK-5127).

A profile made for one screen or scanner can name its owner, computer or serial
number. The numbers that set the colours are copied; the names, dates and any
tag not listed here are left out. The two texts the format requires are replaced
with fixed ones.
"""

from __future__ import annotations

import math
import struct

_HEADER = 128
_MAX_TAGS = 100

#: Tags that turn the stored numbers into colours.
_COLOUR_TAGS = frozenset({
    b"rXYZ", b"gXYZ", b"bXYZ", b"rTRC", b"gTRC", b"bTRC", b"kTRC", b"wtpt", b"bkpt", b"chad", b"cicp",
    b"A2B0", b"A2B1", b"A2B2", b"B2A0", b"B2A1", b"B2A2", b"gamt",
})
_PARA_VALUES = (1, 3, 4, 5, 7)


def _numbers(data: bytes) -> bytes | None:
    """A tag's numbers, cut to the length its type needs; None for text and unknown types."""
    kind = data[:4]
    if kind == b"XYZ ":
        length = 20
    elif kind == b"curv":
        length = 12 + 2 * struct.unpack_from(">I", data, 8)[0]
    elif kind == b"para":
        length = 12 + 4 * _PARA_VALUES[struct.unpack_from(">H", data, 8)[0]]
        data = data[:10] + b"\x00\x00" + data[12:]
    elif kind == b"sf32":
        length = 8 + 9 * 4
    elif kind == b"cicp":
        length = 12
    elif kind in (b"mft1", b"mft2"):
        inputs, outputs, grid = data[8:11]
        if kind == b"mft1":
            length = 48 + 256 * inputs + grid ** inputs * outputs + 256 * outputs
        else:
            entries_in, entries_out = struct.unpack_from(">HH", data, 48)
            length = 52 + 2 * (entries_in * inputs + grid ** inputs * outputs + entries_out * outputs)
        data = data[:11] + b"\x00" + data[12:]
    elif kind in (b"mAB ", b"mBA "):
        return _stages(data)
    else:
        return None
    if len(data) < length:
        return None
    return kind + b"\x00" * 4 + data[8:length]


def _stages(data: bytes) -> bytes | None:
    """A lookup table made of stages (``mAB``, ``mBA``), put together again from each stage's numbers."""
    inputs, outputs = data[8:10]
    b_at, matrix_at, m_at, grid_at, a_at = struct.unpack_from(">5I", data, 12)
    b_curves, a_curves = (outputs, inputs) if data[:4] == b"mAB " else (inputs, outputs)

    def curves(at: int, count: int) -> bytes | None:
        out = b""
        for _ in range(count):
            curve = _numbers(data[at:]) if data[at:at + 4] in (b"curv", b"para") else None
            if curve is None:
                return None
            curve += b"\x00" * (-len(curve) % 4)
            out += curve
            at += len(curve)
        return out

    def grid(at: int) -> bytes | None:
        width = data[at + 16]
        size = math.prod(data[at:at + inputs]) * outputs * width
        table = data[at + 20:at + 20 + size]
        if not 1 <= inputs <= 16 or width not in (1, 2) or len(table) < size:
            return None
        return data[at:at + inputs] + b"\x00" * (16 - inputs) + bytes([width, 0, 0, 0]) + table

    def matrix(at: int) -> bytes | None:
        return data[at:at + 48] if len(data) >= at + 48 else None

    body, offsets = b"", []
    for at, stage in ((b_at, lambda at: curves(at, b_curves)), (matrix_at, matrix),
                      (m_at, lambda at: curves(at, b_curves)), (grid_at, grid),
                      (a_at, lambda at: curves(at, a_curves))):
        if not at:  # this table has no such stage
            offsets.append(0)
            continue
        part = stage(at)
        if part is None:
            return None
        offsets.append(32 + len(body))
        body += part + b"\x00" * (-len(part) % 4)
    return data[:4] + b"\x00" * 4 + bytes([inputs, outputs, 0, 0]) + struct.pack(">5I", *offsets) + body


def _fixed_texts(version: int) -> dict[bytes, bytes]:
    if version >= 4:
        def text(value: str) -> bytes:
            encoded = value.encode("utf-16-be")
            return b"mluc" + struct.pack(">III4sII", 0, 1, 12, b"enUS", len(encoded), 28) + encoded
        return {b"desc": text("Color profile"), b"cprt": text("None")}
    name = b"Color profile\x00"
    return {
        b"desc": b"desc" + struct.pack(">II", 0, len(name)) + name + b"\x00" * (4 + 4 + 2 + 1 + 67),
        b"cprt": b"text\x00\x00\x00\x00None\x00",
    }


def plain_profile(profile: bytes) -> bytes:
    """``profile`` with its colours and no identifying text; empty when it can't be read."""
    try:
        if profile[36:40] != b"acsp":
            return b""
        tags = _fixed_texts(profile[8])
        count = struct.unpack_from(">I", profile, _HEADER)[0]
        if count > _MAX_TAGS:
            return b""
        for index in range(count):
            name, offset, size = struct.unpack_from(">4sII", profile, _HEADER + 4 + 12 * index)
            if name in _COLOUR_TAGS and offset + size <= len(profile):
                numbers = _numbers(profile[offset:offset + size])
                if numbers is not None:
                    tags[name] = numbers
    except (IndexError, struct.error):
        return b""

    body = b""
    placed: dict[bytes, int] = {}  # the three curves are often one
    table = struct.pack(">I", len(tags))
    start = _HEADER + 4 + 12 * len(tags)
    for name, data in tags.items():
        if data not in placed:
            placed[data] = start + len(body)
            body += data + b"\x00" * (-len(data) % 4)
        table += struct.pack(">4sII", name, placed[data], len(data))

    # Kept from the header: version, class, colour spaces, intent, illuminant.
    # Not kept: maker, model, creator, flags, profile ID and the date, which gets a fixed one.
    header = (struct.pack(">I", start + len(body)) + b"\x00" * 4 + profile[8:24]
              + struct.pack(">6H", 2000, 1, 1, 0, 0, 0) + b"acsp" + b"\x00" * 24 + profile[64:80] + b"\x00" * 48)
    return header + table + body
