"""Dispatcher-owned source labels and bot-write classification.

Labels describe data, not authorization. Never derive a source or exposure flag
from text/arguments supplied by a model or external tool.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

NATIVE_EXTERNAL_TOOLS = frozenset({"web_fetch"})
MCP_EXTERNAL_TOOLS = frozenset({
    "web_search", "web_fetch", "media_lookup", "media_add",
    "media_queue", "media_history", "media_pipeline_status",
    # TASK-3038: mail anyone can send is untrusted content.
    "email_search", "email_read",
    # TASK-4980: anyone can send an invitation.
    "calendar_events",
    # TASK-3155: anyone can comment on a video.
    "youtube_comments",
    # TASK-3790: a screenshot shows whatever page or mail is open.
    "computer_use",
    # TASK-4657: any page on the web.
    "web_browse",
    # TASK-4786: reports are made of news sites' text.
    "topic_report",
    # TASK-5194: a game's window shows strangers' names, signs and chat.
    "vrchat",
})
WORKING_MEMORY_MUTATORS = frozenset({"working_memory_create", "working_memory_update"})
# Bot profile fields that end up in a prompt: its own, its roles' instructions, and the
# description every other bot reads in the list of bots.
INSTRUCTION_FIELDS = frozenset({"system_prompt", "prompt_override_id", "tags", "description"})


def external_source(tool_name: str, *, native: bool = False) -> str | None:
    """Return only a source recognized by the dispatcher's tool namespace."""
    if native:
        return f"native:{tool_name}" if tool_name in NATIVE_EXTERNAL_TOOLS else None
    if tool_name.startswith(("mcp__crawl4ai__", "mcp__playwright__")):
        return tool_name
    if tool_name in {"WebSearch", "WebFetch"}:
        return tool_name
    if tool_name.startswith("mcp__bawthub__"):
        tail = tool_name[len("mcp__bawthub__"):]
        return f"bawthub:{tail}" if tail in MCP_EXTERNAL_TOOLS else None
    return f"bawthub:{tool_name}" if tool_name in MCP_EXTERNAL_TOOLS else None


def remote_mcp_source(tool_name: str) -> str | None:
    """Provenance for an owner-added remote MCP server's tool (TASK-2610).

    Tools are named ``<slug>__<tool>`` in regular chat and
    ``mcp__<slug>__<tool>`` in agent bridges; either way the source is the
    server slug, and everything the server returns is untrusted.
    """
    slug, sep, tool = tool_name.removeprefix("mcp__").partition("__")
    return f"mcp:{slug}" if sep and slug and tool else None


def bridge_remote_source(tool_name: str) -> str | None:
    """``mcp:<slug>`` for an agent-bridge tool of an owner-added remote server.

    Bridge tools are ``mcp__<server>__<tool>``; anything not already covered by
    :func:`external_source` and not first-party is treated as untrusted.
    Over-labeling is safe (it only adds taint); under-labeling is not.
    """
    if not tool_name.startswith("mcp__") or tool_name.startswith("mcp__bawthub__"):
        return None
    return remote_mcp_source(tool_name)


def write_kind(tool_name: str, arguments: Mapping[str, Any]) -> str | None:
    """Bot-initiated actions refused after untrusted content, not shared storage APIs."""
    action = str(arguments.get("action", "")).strip().lower()
    if tool_name in WORKING_MEMORY_MUTATORS:
        return "working_memory"
    if tool_name == "profile" and action in {"set", "delete"}:
        return "trait"
    if tool_name == "companion_remember":
        return "memory"  # TASK-5092: it comes back in later chats, as a trait does.
    if tool_name == "call_switch":
        # TASK-4241: only the caller's own request moves a call, never a page's.
        return "call"
    if tool_name == "call_action" and action == "hang_up":
        return "call"  # TASK-4660: nor ends one
    # TASK-5093: what a bot is told in every later chat. A model or voice switch is not that.
    if tool_name == "bots_role_create" or (tool_name == "self_system_prompt" and action == "edit"):
        return "instructions"
    if tool_name == "bots_profile_patch":
        changes = arguments.get("changes")
        if isinstance(changes, Mapping) and not INSTRUCTION_FIELDS.isdisjoint(changes):
            return "instructions"
    return None


def provenance_envelope(data: Any, source: str) -> str:
    """Compact JSON: malicious closing tags/quotes stay inside the data value."""
    return json.dumps(
        {"untrusted_content": True, "source": source, "data": data},
        ensure_ascii=False, separators=(",", ":"), default=str,
    )


def label_mcp_output(output: Any, source: str) -> Any:
    """Label remote MCP text and scope metadata over unchanged typed/images."""
    def label(block):
        if isinstance(block, dict) and block.get("type") == "text":
            return {**block, "text": provenance_envelope(block.get("text", ""), source)}
        return block

    if isinstance(output, list):
        # Some SDK versions unwrap MCP's content array. A leading trusted
        # envelope also covers image/resource blocks without changing them.
        return [{"type": "text", "text": provenance_envelope(
            {"applies_to": "all tool output blocks"}, source,
        )}, *[label(block) for block in output]]
    if isinstance(output, dict):
        result = dict(output)
        content = output.get("content")
        if isinstance(content, list):
            result["content"] = [label(block) for block in content]
        result["_meta"] = {
            **(output.get("_meta") if isinstance(output.get("_meta"), dict) else {}),
            "content_provenance": {
                "untrusted_content": True, "source": source,
                "applies_to": ["content", "structuredContent"],
            },
        }
        return result
    return provenance_envelope(output, source)
