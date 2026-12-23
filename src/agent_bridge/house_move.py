"""The house move that ends a turn on purpose (TASK-3935).

The bridge stops the turn on it; the app records that turn as finished, not
timed out, although it has no reply text.
"""
from __future__ import annotations

import json

HOUSE_TOOL = "mcp__bawthub__self_house"


def ends_turn(value: object) -> bool:
    """Whether a tool response, in any shape the CLI hands a hook, says ``end_turn: true``.

    MCP results arrive as text blocks, bare text or ``{"result": "<json>"}``.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return False
        return isinstance(value, dict) and ends_turn(value)
    if isinstance(value, list):
        return any(ends_turn(block) for block in value)
    if isinstance(value, dict):
        return value.get("end_turn") is True or any(
            ends_turn(value[key]) for key in ("text", "result", "content", "structuredContent") if key in value)
    return False


def moved_into_house(tool_calls: list[dict] | None) -> bool:
    """Whether one of a turn's recorded tool calls was a move that ended it."""
    return any(call.get("tool") == HOUSE_TOOL and not call.get("is_error") and ends_turn(call.get("result"))
               for call in tool_calls or ())
