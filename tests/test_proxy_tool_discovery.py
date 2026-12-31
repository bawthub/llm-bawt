"""Regression: a deferred-search miss must not imply loaded MCP tools are absent."""
from copy import deepcopy

import pytest

from claude_code_bridge.proxy.tool_discovery import EMPTY_REPLY_NUDGE, explain_tool_loading, model_tool_description
from llm_bawt.clients.responses_client import ResponsesClient
from llm_bawt.prompts.synced_defaults import shipped_body

TOOL_SEARCH_GUIDANCE = shipped_body("bridge.tool_search_guidance")
from claude_code_bridge.proxy.translate import _tools_to_responses, anthropic_to_responses
from claude_code_bridge.proxy.translate_cc import _tools_to_cc, anthropic_to_chat_completions


@pytest.mark.parametrize("convert,nested", [(_tools_to_responses, False), (_tools_to_cc, True)])
def test_search_guidance_and_loaded_ops_schema_are_both_preserved(convert, nested):
    tools = [
        {"name": "ToolSearch", "description": "Fetch deferred tool definitions.",
         "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
        {"name": "mcp__bawthub__ops_list_operations", "description": "Read operation catalog.",
         "input_schema": {"type": "object", "properties": {"include_disabled": {"type": "boolean"}}}},
    ]
    original = deepcopy(tools)
    result = convert(tools)
    functions = [item["function"] if nested else item for item in result]
    by_name = {item["name"]: item for item in functions}
    search = by_name["ToolSearch"]
    assert search["description"].startswith(tools[0]["description"])
    assert TOOL_SEARCH_GUIDANCE in search["description"]
    assert "does NOT mean" in search["description"]
    assert "select:mcp__bawthub__ops_list_operations" in search["description"]
    for tool in tools:
        assert by_name[tool["name"]]["parameters"] == tool["input_schema"]
    assert by_name[tools[1]["name"]]["description"] == tools[1]["description"]
    assert tools == original
    assert convert(tools) == result  # stable cache prefix


def test_every_responses_function_says_it_is_not_strict():
    """TASK-5016: Responses reads a missing ``strict`` as strict; calls then run away."""
    chat = {"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}
    functions = [
        *_tools_to_responses([{"name": "bare"}, {"name": "Read", "input_schema": {"type": "object"}}]),
        *_tools_to_responses([{"name": "Edit", "input_schema": {"type": "object"}}], patch_mode="function"),
        *ResponsesClient._convert_tools_schema([chat]),
    ]
    assert len(functions) == 4
    assert all(item["type"] == "function" and item["strict"] is False for item in functions)
    chat["function"]["strict"] = True  # a caller that asks for it still gets it
    assert ResponsesClient._convert_tools_schema([chat])[0]["strict"] is True


def test_description_guidance_is_idempotent_and_handles_missing_description():
    rendered = model_tool_description({"name": "ToolSearch"})
    assert rendered == TOOL_SEARCH_GUIDANCE
    assert model_tool_description({"name": "ToolSearch", "description": rendered}) == rendered
    assert model_tool_description({"name": "other"}) is None
    assert model_tool_description({"name": "other", "description": "unchanged"}) == "unchanged"


@pytest.mark.parametrize("convert", [_tools_to_responses, _tools_to_cc])
def test_no_search_tool_is_invented_and_server_tool_filter_is_unchanged(convert):
    assert convert([]) is None
    assert convert([{"name": "web_search", "type": "web_search_20260209"}]) is None
    output = convert([{"name": "Read", "input_schema": {"type": "object"}}])
    assert "ToolSearch" not in str(output)
    assert "description" not in (output[0].get("function") or output[0])


SEND = "mcp__bawthub__playground_send"
NUDGE = f"[{EMPTY_REPLY_NUDGE} Please continue and produce a user-visible response.]"
HINT = shipped_body("bridge.empty_reply_tool_hint")


def _searched(nudge=NUDGE, tools=("ToolSearch",)):
    """A bot loaded a tool, then ended a reply with thinking only."""
    return {
        "model": "x/y", "max_tokens": 32,
        "tools": [{"name": name, "input_schema": {"type": "object"}} for name in tools],
        "messages": [
            {"role": "user", "content": "send the page"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "ToolSearch", "input": {"query": f"select:{SEND}"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
                {"type": "tool_reference", "tool_name": SEND},
                {"type": "tool_reference", "tool_name": "Monitor", "cache_control": {"type": "ephemeral"}}]}]},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "Let me call it.", "signature": ""}]},
            {"role": "user", "content": nudge},
        ],
    }


def test_loaded_tools_are_named_in_text_and_the_request_is_not_changed():
    body = _searched()
    original = deepcopy(body)
    result = explain_tool_loading(body)["messages"][2]["content"][0]
    assert result["tool_use_id"] == "t1"
    (block,) = result["content"]
    assert block["type"] == "text" and f"{SEND}, Monitor" in block["text"]
    assert block["cache_control"] == {"type": "ephemeral"}
    assert body == original


@pytest.mark.parametrize("convert", [anthropic_to_responses, anthropic_to_chat_completions])
def test_translated_requests_name_the_loaded_tools_and_explain_an_empty_reply(convert):
    sent = convert(_searched(), "m")
    outputs = [m.get("output") or m.get("content") for m in sent.get("input") or sent["messages"]
               if m.get("type") == "function_call_output" or m.get("role") == "tool"]
    assert len(outputs) == 1 and SEND in outputs[0]
    assert HINT in str(sent.get("input") or sent["messages"]).replace("\\'", "'")


@pytest.mark.parametrize("nudge", [NUDGE, [{"type": "text", "text": NUDGE}]], ids=["text", "blocks"])
def test_the_nudge_after_an_empty_reply_says_how_to_load_a_tool(nudge):
    said = explain_tool_loading(_searched(nudge))["messages"][-1]["content"]
    text = said if isinstance(said, str) else said[0]["text"]
    assert text == f"{NUDGE}\n\n{HINT}"


def test_the_hint_needs_toolsearch_and_the_nudge():
    assert explain_tool_loading(_searched(tools=("Read",)))["messages"][-1]["content"] == NUDGE
    assert explain_tool_loading(_searched("thanks"))["messages"][-1]["content"] == "thanks"


def test_the_bundled_cli_still_sends_this_nudge():
    """A CLI update that rewords it would switch the hint off without a sound."""
    import mmap
    from pathlib import Path

    sdk = pytest.importorskip("claude_agent_sdk")
    cli = Path(sdk.__file__).parent / "_bundled" / "claude"
    if not cli.is_file():
        pytest.skip("this SDK install has no bundled CLI")
    with cli.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        assert data.find(EMPTY_REPLY_NUDGE.encode()) != -1
