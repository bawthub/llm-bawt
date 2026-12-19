"""TASK-3532: stop a model re-issuing the same tool call within one turn.

A GPT model on the proxy called ``tasks_board`` twenty times in one turn with
the same filters, varying only ``limit``; each answer was fine, it just never
matched what the user asked, and nothing told the model to stop. The CLI runs
every call it is given, so the proxy is the one place that sees the whole turn.

When the latest call repeats an earlier call of this turn (same tool, same
arguments once numeric values are ignored) ``REPEAT_LIMIT`` times or more, a
note is appended for this sampling step. The tool stays available, so the
cached tool list is unchanged, and different calls are never counted together.
"""
from __future__ import annotations

import json
from typing import Any

REPEAT_LIMIT = 3


def _shape(value: Any) -> Any:
    """Arguments with numbers dropped: a different limit is the same call."""
    if isinstance(value, dict):
        return {k: _shape(v) for k, v in value.items()
                if isinstance(v, bool) or not isinstance(v, (int, float))}
    if isinstance(value, list):
        return [_shape(v) for v in value]
    return value


def _is_user_text(message: dict) -> bool:
    content = message.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if not isinstance(content, list):
        return False
    if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
        return False  # tool output, with any CLI reminder text beside it
    return any(
        isinstance(b, dict) and b.get("type") == "text" and str(b.get("text") or "").strip()
        for b in content
    )


def repeat_call_note(messages: list[dict] | None) -> str | None:
    """A stop note when this turn's latest tool call is a repeat, else None."""
    calls: list[tuple[str, str]] = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "user" and _is_user_text(message):
            calls = []  # a new user message starts a new turn
            continue
        if message.get("role") != "assistant" or not isinstance(message.get("content"), list):
            continue
        for block in message["content"]:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                name = str(block.get("name") or "")
                args = json.dumps(_shape(block.get("input") or {}), sort_keys=True)
                calls.append((name, args))
    if not calls:
        return None
    latest = calls[-1]
    count = calls.count(latest)
    if count < REPEAT_LIMIT:
        return None
    return (
        f"You have called {latest[0]} {count} times this turn with the same arguments "
        "(only numbers changed). Its answer will not change. Do not call it again "
        "with these arguments: reply with what you have, or change the arguments "
        "that caused the unwanted result."
    )
