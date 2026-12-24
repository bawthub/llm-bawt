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
import re

_LENGTH_DELIMITED = 2
_FIXED_WIDTHS = {1: 8, 5: 4}
# Protobuf field numbers from the envelope down to the block kind.
_KIND_PATH = (2, 1, 8)

# ``claude-opus-5-6``, ``claude-sonnet-5``, ``claude-3-5-haiku-20241022``.
_VERSION = re.compile(r"claude-(?:[a-z]+-)?(\d{1,2})(?!\d)(?:-(\d{1,2})(?!\d))?")
# The oldest version seen narrating: Fable 5.2, with Opus and Sonnet 5.5 and 5.6.
# Sonnet 5 never did in 362 blocks (session transcripts, November-December 2026).
_FIRST_NARRATING = (5, 2)


def may_narrate(model: object) -> bool:
    """Whether ``model`` can send narration, so its thinking must wait for the signature.

    A Claude name with no readable version counts: late thinking costs less
    than a line the user never sees.
    """
    if not isinstance(model, str) or not model.startswith("claude-"):
        return False
    version = _VERSION.match(model)
    return version is None or (int(version[1]), int(version[2] or 0)) >= _FIRST_NARRATING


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
