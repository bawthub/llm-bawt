"""The last lines of a reply, for turn lists and the busy card."""

from __future__ import annotations


_TAIL_MAX = 1500
_TAIL_MIN = 200


def response_tail(response_text: str) -> str | None:
    """Extract the bot's final output from a (potentially long) response.

    Strategy (in priority order):
    1. If the response is short enough, return it whole.
    2. Find the last markdown heading (## or #) — the final summary section.
       If the section is too short (< _TAIL_MIN), include the preceding heading
       section too so the reader gets enough context.
    3. Fallback: last _TAIL_MAX chars trimmed to the nearest paragraph break.
    """
    if not response_text:
        return None
    text = response_text.rstrip()
    if len(text) <= _TAIL_MAX:
        return text

    # Strategy 2: find the last markdown heading
    # Search from the end for lines starting with # or ##
    lines = text.split("\n")
    last_heading_idx = -1
    prev_heading_idx = -1
    for i in range(len(lines) - 1, -1, -1):
        stripped = lines[i].lstrip()
        if stripped.startswith("#"):
            if last_heading_idx == -1:
                last_heading_idx = i
            elif prev_heading_idx == -1:
                prev_heading_idx = i
                break

    if last_heading_idx >= 0:
        section = "\n".join(lines[last_heading_idx:]).strip()
        # If too short, pull in the previous heading section
        if len(section) < _TAIL_MIN and prev_heading_idx >= 0:
            section = "\n".join(lines[prev_heading_idx:]).strip()
        if section and len(section) <= _TAIL_MAX:
            return section

    # Strategy 3: fallback — last _TAIL_MAX chars, trimmed to paragraph break
    tail = text[-_TAIL_MAX:]
    pp = tail.find("\n\n")
    if 0 < pp < len(tail) - _TAIL_MIN:
        tail = tail[pp + 2:]
    return tail
