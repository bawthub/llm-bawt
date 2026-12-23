"""The Claude bridge ends a turn whose house move queued the next one (TASK-3935)."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from claude_code_bridge.event_ops import HOUSE_TOOL, ClaudeEventMixin

MOVED = json.dumps({"bot": "fixture", "house": "h1", "changed": True, "end_turn": True})
STAYED = json.dumps({"bot": "fixture", "house": "h1", "changed": False})


def _run(tool, response):
    hook = ClaudeEventMixin._make_post_tool_use_hook(
        SimpleNamespace(), session_key="fixture", screenshot_artifacts_by_tool_use_id={})
    return asyncio.run(hook({"tool_name": tool, "tool_response": response}, "toolu_1", None))


@pytest.mark.parametrize("response", [
    MOVED,
    [{"type": "text", "text": MOVED}],
    json.dumps({"result": MOVED}),
    {"content": [{"type": "text", "text": MOVED}], "structuredContent": {"result": MOVED}},
], ids=["text", "blocks", "wrapped", "full"])
def test_a_queued_move_ends_the_turn(response):
    assert _run(HOUSE_TOOL, response)["continue_"] is False


@pytest.mark.parametrize("tool,response", [
    (HOUSE_TOOL, [{"type": "text", "text": STAYED}]),
    (HOUSE_TOOL, "Error: h1 is occupied"),
    (HOUSE_TOOL, None),
    ("Bash", MOVED),
    ("mcp__other__self_house", [{"type": "text", "text": MOVED}]),
], ids=["unchanged", "refused", "empty", "other-tool", "other-server"])
def test_everything_else_keeps_the_turn_going(tool, response):
    assert "continue_" not in _run(tool, response)
