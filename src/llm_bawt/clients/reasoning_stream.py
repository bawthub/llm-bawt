"""Reasoning carried by OpenAI-compatible stream deltas (TASK-3483).

Providers put a model's thinking beside ``content`` under different names:
DeepSeek's own API uses ``reasoning_content``; OpenRouter sends ``reasoning``
(plain text) and ``reasoning_details`` (structured parts, some signed or
encrypted). The text is shown to the user as reasoning, and the fields the
provider sent go back unchanged on the assistant tool-call message of the next
round: DeepSeek thinking mode rejects a tool continuation without them, and
OpenRouter uses ``reasoning_details`` to keep reasoning across tool calls.
"""
from __future__ import annotations

from typing import Any

# Text keys a streamed reasoning_details part grows by; the rest are replaced.
_DETAIL_TEXT_KEYS = ("text", "summary", "data")


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    return value


class StreamedReasoning:
    """Collects one model call's reasoning from its stream deltas."""

    def __init__(self) -> None:
        self._content: list[str] = []  # reasoning_content
        self._text: list[str] = []  # reasoning
        self._details: dict[Any, dict] = {}

    def add(self, delta: Any) -> str:
        """Record a delta's reasoning; return the text to show, if any."""
        shown = ""
        content = getattr(delta, "reasoning_content", None)
        if isinstance(content, str) and content:
            self._content.append(content)
            shown = content
        text = getattr(delta, "reasoning", None)
        if isinstance(text, str) and text:
            self._text.append(text)
            shown = shown or text
        details = getattr(delta, "reasoning_details", None)
        if isinstance(details, list):
            for position, raw in enumerate(details):
                part = _plain(raw)
                if not isinstance(part, dict):
                    continue
                key = part.get("index", position)
                merged = self._details.setdefault(key, {})
                for name, value in part.items():
                    if name in _DETAIL_TEXT_KEYS and isinstance(value, str):
                        merged[name] = merged.get(name, "") + value
                    else:
                        merged[name] = value
        return shown

    def fields(self) -> dict[str, Any]:
        """The fields to send back on this call's assistant message."""
        fields: dict[str, Any] = {}
        if self._content:
            fields["reasoning_content"] = "".join(self._content)
        if self._details:
            fields["reasoning_details"] = [self._details[k] for k in self._details]
        elif self._text:
            fields["reasoning"] = "".join(self._text)
        return fields
