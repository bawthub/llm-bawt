"""Tell a line Claude says between tool calls from its private thinking (TASK-4102).

Newer Claude models return such a line as a ``thinking`` block holding a summary
of it. The only documented marker, ``display: "updates"``, blanks the real
thinking we also show, so the kind is read from the block's signature. Anthropic
calls the signature opaque: this module is the only place that looks inside it,
and anything unexpected counts as thinking.
"""

from __future__ import annotations

import base64
import binascii

_LENGTH_DELIMITED = 2
_FIXED_WIDTHS = {1: 8, 5: 4}
# Protobuf field numbers from the envelope down to the block kind.
_KIND_PATH = (2, 1, 8)


def _varint(data: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, at
        shift += 7


def _bytes_field(data: bytes, wanted: int) -> bytes | None:
    """The first length-delimited field ``wanted`` of one protobuf message."""
    at = 0
    while at < len(data):
        key, at = _varint(data, at)
        field, wire = key >> 3, key & 7
        if wire == 0:
            _, at = _varint(data, at)
        elif wire == _LENGTH_DELIMITED:
            size, at = _varint(data, at)
            if at + size > len(data):
                return None
            if field == wanted:
                return data[at:at + size]
            at += size
        elif wire in _FIXED_WIDTHS:
            at += _FIXED_WIDTHS[wire]
        else:
            return None
    return None


def is_narration(signature: str) -> bool:
    """True when a thinking block's signature marks it as a line said to the user."""
    try:
        data: bytes | None = base64.b64decode(signature, validate=True)
        for field in _KIND_PATH:
            data = _bytes_field(data or b"", field)
    except (binascii.Error, ValueError, IndexError):
        return False
    return data == b"narration"
