"""Clarify deferred-only discovery at the model-facing tool boundary.

An empty ToolSearch result is not a connection check or an inventory of already
loaded tools. Preserve the SDK schema and description; add stable guidance only
for its client-side ToolSearch tool. Never change execution or approval policy.
"""
from __future__ import annotations

from typing import Any

from agent_bridge.bridge_prompts import bridge_prompt

#: What the CLI sends, once, after a reply with no text and no tool call.
EMPTY_REPLY_NUDGE = "Your previous response had no visible output."


def model_tool_description(tool: dict[str, Any]) -> Any:
    """Keep ordinary descriptions identical and ToolSearch guidance idempotent."""
    description = tool.get("description")
    if tool.get("name") != "ToolSearch":
        return description
    if not isinstance(description, str):
        description = ""
    guidance = bridge_prompt("bridge.tool_search_guidance")
    if guidance not in description:
        description = f"{description}\n\n{guidance}".lstrip()
    return description


def _named_tools(content: list) -> list:
    """A tool result's content with its ``tool_reference`` blocks as one text block."""
    found = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_reference"]
    if not found:
        return content
    names = ", ".join(str(b.get("tool_name") or "") for b in found)
    text = {"type": "text", "text": bridge_prompt("bridge.tools_loaded", tools=names)}
    for block in found:
        if "cache_control" in block:
            text["cache_control"] = block["cache_control"]
    return [text, *(b for b in content if not any(b is ref for ref in found))]


def _with_hint(text: Any) -> Any:
    if not isinstance(text, str) or EMPTY_REPLY_NUDGE not in text:
        return text
    return f"{text}\n\n{bridge_prompt('bridge.empty_reply_tool_hint')}"


def _explained(block: Any, can_search: bool) -> Any:
    if not isinstance(block, dict):
        return block
    if block.get("type") == "tool_result" and isinstance(block.get("content"), list):
        content = _named_tools(block["content"])
        return block if content is block["content"] else {**block, "content": content}
    if can_search and block.get("type") == "text":
        text = _with_hint(block.get("text"))
        return block if text is block.get("text") else {**block, "text": text}
    return block


def explain_tool_loading(body: dict[str, Any]) -> dict[str, Any]:
    """The request for an upstream without Anthropic's deferred tools (TASK-5090).

    Only Anthropic reads ToolSearch's ``tool_reference`` blocks; every other
    upstream shows the model an empty result, so it stops searching. It then
    calls a tool that isn't loaded, and some hosts drop such a call: the reply
    ends with thinking only. So name the loaded tools in text, and have the
    CLI's nudge after an empty reply say how to load one. The input is not changed.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body
    can_search = any(isinstance(t, dict) and t.get("name") == "ToolSearch" for t in body.get("tools") or [])
    result = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(message, dict) and message.get("role") != "assistant":
            if isinstance(content, list):
                message = {**message, "content": [_explained(block, can_search) for block in content]}
            elif can_search:
                message = {**message, "content": _with_hint(content)}
        result.append(message)
    return {**body, "messages": result}
