"""Best-effort parse of a JSON object the model is still writing (TASK-3670).

Tool-use input streams in as ``input_json_delta`` fragments. To show the
command growing in the tool box before the block ends, the bridge closes
whatever is open (string, arrays, objects) and parses the result. Display
only: the finished TOOL_START arguments always replace this.
"""

from __future__ import annotations

import json
import time

_MAX_TRIMS = 8

# TASK-3670: how often the tool box gets the args the model is still writing,
# and the input size past which the preview stops (the box already shows a
# screenful; TOOL_START still carries everything).
PARTIAL_ARGS_INTERVAL_S = 0.1
PARTIAL_ARGS_MAX_CHARS = 32_000


def _close(text: str) -> tuple[str, str] | None:
    """Split *text* into a closed-off body and the closers it needs."""
    stack: list[str] = []
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack:
                return None
            stack.pop()
    out = text
    if in_string:
        if escaped:
            out = out[:-1]
        # A cut \uXXXX escape can't be closed; drop the incomplete part.
        tail = out.rfind("\\u")
        if tail >= 0 and len(out) - tail < 6 and not _escaped_backslash(out, tail):
            out = out[:tail]
        out += '"'
    else:
        out = out.rstrip()
        if out.endswith(","):
            out = out[:-1]
        elif out.endswith(":"):
            out += "null"
    return out, "".join(reversed(stack))


def _escaped_backslash(text: str, index: int) -> bool:
    """True when the backslash at *index* is itself escaped."""
    count = 0
    i = index - 1
    while i >= 0 and text[i] == "\\":
        count += 1
        i -= 1
    return count % 2 == 1


def parse_partial_object(text: str) -> dict | None:
    """Parse a possibly truncated JSON object; None when nothing usable."""
    text = text.strip()
    if not text.startswith("{"):
        return None
    candidate = text
    for _ in range(_MAX_TRIMS):
        closed = _close(candidate)
        if closed is not None:
            body, closers = closed
            # A key the model hasn't given a value yet parses with ":null".
            for attempt in (body + closers, body + ":null" + closers):
                try:
                    value = json.loads(attempt)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    return {k: v for k, v in value.items() if v is not None}
        candidate = candidate[:-1]
        if len(candidate) <= 1:
            break
    return None


class PartialArgs:
    """One call's input as it is written, parsed at most ten times a second."""

    def __init__(self) -> None:
        self.latest: dict | None = None
        self._text = ""
        self._at = 0.0

    def add(self, text: str) -> dict | None:
        """The arguments so far when there is something new to show, else None."""
        if len(self._text) > PARTIAL_ARGS_MAX_CHARS:
            return None
        self._text += text
        if len(self._text) > PARTIAL_ARGS_MAX_CHARS:
            return None
        now = time.monotonic()
        if self.latest is not None and now - self._at < PARTIAL_ARGS_INTERVAL_S:
            return None
        try:
            partial = parse_partial_object(self._text)
            if not partial or partial == self.latest:
                return None
        except RecursionError:  # nested past what Python can parse or compare
            return None
        self._at = now
        self.latest = partial
        return partial
