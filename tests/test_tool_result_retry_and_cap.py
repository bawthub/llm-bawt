"""TASK-3482: failed tools invite a retry, results are capped, loaded tools persist."""
from __future__ import annotations

import json

from llm_bawt.integrations.bawthub_mcp.client import McpToolDefinition
from llm_bawt.models.message import Message
from llm_bawt.tools.executor import ToolExecutor
from llm_bawt.tools.parser import (
    TOOL_RESULT_MAX_CHARS, cap_tool_text, format_tool_result, strip_tool_result_tags,
    tool_result_is_error,
)


def test_error_result_does_not_tell_the_model_to_give_up():
    text = format_tool_result("lookup", None, error="bad id")
    assert tool_result_is_error(text)
    assert "IMPORTANT" not in text and "Report this error" not in text
    assert strip_tool_result_tags(text) == "bad id"


def test_large_results_are_capped_with_a_marker_once():
    body = format_tool_result("board", "x" * (TOOL_RESULT_MAX_CHARS + 1234))
    inner = strip_tool_result_tags(body)
    assert inner.startswith("x" * TOOL_RESULT_MAX_CHARS)
    assert "1234 more characters not shown" in inner
    assert body.endswith("</tool_result>")
    # Re-wrapping an already capped text (provenance labels) keeps it whole.
    assert cap_tool_text(inner + "y" * 10) == inner + "y" * 10
    small = "short"
    assert cap_tool_text(small) == small


class _Mcp:
    def __init__(self, tools):
        self.tools = tools

    def catalog(self, capability):
        return list(self.tools)

    def cached_catalog(self):
        return list(self.tools)


def _tool(name):
    return McpToolDefinition(name=name, description=name, input_schema={"type": "object", "properties": {}})


def test_tools_loaded_by_an_earlier_turn_stay_loaded():
    executor = ToolExecutor(user_id="u", bot_id="b", bawthub_mcp=_Mcp([_tool("tasks_board"), _tool("media_add")]),
                            turn_capability="cap")
    refs = json.dumps([{"type": "tool_reference", "tool_name": n} for n in ("tasks_board", "gone_tool")])
    restored = executor.restore_loaded_tools([
        Message(role="user", content="hi"),
        Message(role="tool", content=refs + "\n\nLoaded tools, now callable:\n...", tool_call_id="c1"),
        Message(role="tool", content='{"not": "refs"}', tool_call_id="c2"),
    ])
    assert restored == ["tasks_board"]
    assert list(executor.mcp_loaded) == ["tasks_board"]


def test_restores_from_recorded_results_wrapped_in_tool_result_tags():
    executor = ToolExecutor(user_id="u", bot_id="b", bawthub_mcp=_Mcp([_tool("tasks_board")]),
                            turn_capability="cap")
    wrapped = ('<tool_result name="tool_search" status="success">\n'
               '[{"type": "tool_reference", "tool_name": "tasks_board"}]\n</tool_result>')
    assert executor.restore_loaded_tools([Message(role="tool", content=wrapped, tool_call_id="c")]) == ["tasks_board"]


def test_no_mcp_client_restores_nothing():
    executor = ToolExecutor(user_id="u", bot_id="b")
    assert executor.restore_loaded_tools([Message(role="tool", content="[]", tool_call_id="c")]) == []
