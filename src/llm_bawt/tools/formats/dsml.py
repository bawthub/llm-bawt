"""DeepSeek DSML tool calls that arrive as reply text (TASK-3471).

DeepSeek models write tool calls in their own markup::

    <｜DSML｜function_calls>
    <｜DSML｜invoke name="web_search">
    <｜DSML｜parameter name="query" string="true">some text</｜DSML｜parameter>
    <｜DSML｜parameter name="max_results" string="false">10</｜DSML｜parameter>
    </｜DSML｜invoke>
    </｜DSML｜function_calls>

A chat-completions provider normally turns that into ``tool_calls``, but on
some rounds (a malformed opener, a tool the request didn't declare) it passes
the markup through as content, and the user sees it as the reply. This module
finds the markup in streamed text, holds it back from the user and turns it
into OpenAI-shaped tool calls. Matching is tolerant: ASCII or full-width
bars, stray spaces, and a missing ``function_`` in the opener all occur.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

_BAR = r"\s*[|｜]\s*"
_TAG = rf"<{_BAR}DSML{_BAR}"
_CLOSE = rf"</{_BAR}DSML{_BAR}"

START_RE = re.compile(_TAG, re.IGNORECASE)
_INVOKE_RE = re.compile(
    rf"{_TAG}invoke\s+name\s*=\s*\"([^\"]+)\"\s*>(.*?)(?:{_CLOSE}invoke\s*>|(?={_TAG}invoke)|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_PARAM_RE = re.compile(
    rf"{_TAG}parameter\s+name\s*=\s*\"([^\"]+)\"(?:\s+string\s*=\s*\"(true|false)\")?\s*>"
    rf"(.*?){_CLOSE}parameter\s*>",
    re.IGNORECASE | re.DOTALL,
)
_ANY_TAG_RE = re.compile(rf"</?{_BAR}DSML{_BAR}[^>]*>", re.IGNORECASE)
_MARKER = "<|DSML|"


def held_suffix_start(text: str) -> int:
    """Index from which ``text`` must be held back because it may begin a
    DSML tag that the next chunk completes. ``len(text)`` when nothing is held."""
    pos = text.rfind("<")
    if pos == -1 or len(text) - pos > 16:
        return len(text)
    tail = re.sub(r"\s+", "", text[pos:]).replace("｜", "|").upper()
    return pos if _MARKER.startswith(tail) else len(text)


def _param_value(raw: str, is_string: str | None) -> Any:
    if is_string and is_string.lower() == "true":
        return raw
    text = raw.strip()
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return raw


def parse_dsml_tool_calls(text: str) -> tuple[list[dict[str, Any]], str]:
    """Return (OpenAI-shaped tool calls, text with the DSML markup removed).

    No calls means the text was not a parseable DSML block; callers keep the
    original text then.
    """
    calls: list[dict[str, Any]] = []
    for match in _INVOKE_RE.finditer(text):
        name = match.group(1).strip()
        if not name:
            continue
        args = {
            p.group(1): _param_value(p.group(3), p.group(2))
            for p in _PARAM_RE.finditer(match.group(2))
        }
        calls.append({
            "id": f"call_dsml_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        })
    if not calls:
        return [], text
    start = START_RE.search(text)
    before = text[: start.start()] if start else ""
    last_tag = None
    for last_tag in _ANY_TAG_RE.finditer(text):
        pass
    after = text[last_tag.end():] if last_tag else ""
    remaining = (before.rstrip() + ("\n\n" + after.strip() if after.strip() else "")).strip()
    return calls, remaining
