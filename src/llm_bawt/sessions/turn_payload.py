"""One turn as JSON: its messages and tool calls, and the optional debug file of the latest turn."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from ..utils.paths import resolve_log_dir

log = logging.getLogger(__name__)


def message_to_dict(msg: Any) -> dict[str, Any]:
    """Normalize message objects for JSON logging."""
    if hasattr(msg, "to_dict"):
        value = msg.to_dict()
        if isinstance(value, dict):
            if getattr(msg, "log_as_summary", False) is True:
                value = {**value, "kind": "summary"}
                if msg.summary_start is not None:
                    value["summary_start"] = msg.summary_start
            if not value.get("id") and value.get("db_id"):
                value = dict(value)
                value["id"] = value.get("db_id")
            return value
        return {"value": value}
    if hasattr(msg, "role"):
        return {
            "role": getattr(msg, "role", "unknown"),
            "content": getattr(msg, "content", ""),
            "timestamp": getattr(msg, "timestamp", 0),
            "id": getattr(msg, "db_id", None),
        }
    if isinstance(msg, dict):
        return msg
    return {"value": str(msg)}


def normalize_tool_call_details(tool_calls: list[dict] | None) -> list[dict]:
    """Normalize tool-call details into request/response shape."""
    if not tool_calls:
        return []

    normalized: list[dict] = []
    for idx, item in enumerate(tool_calls, start=1):
        if not isinstance(item, dict):
            normalized.append({"index": idx, "name": "unknown", "arguments": {}, "result": str(item)})
            continue
        name = item.get("tool") or item.get("name") or "unknown"
        args = item.get("parameters") or item.get("arguments") or {}
        result = item.get("result") or item.get("response") or ""
        entry = {
                "index": idx,
                "iteration": item.get("iteration", 1),
                "name": name,
                "arguments": args if isinstance(args, dict) else {"raw": args},
                "result": result,
            }
        if item.get("call_id"):
            entry["call_id"] = item["call_id"]
        # SDK tool_use id + parent id. Without these on the persisted blob,
        # sub-agent nesting (child tool card under its Agent card) works live
        # via SSE but COLLAPSES on reload: the frontend's cardTuids set is built
        # from toolUseId, so an empty id makes every child render flat in the
        # timeline instead of inside its Agent card (TASK-344).
        if item.get("tool_use_id"):
            entry["tool_use_id"] = item["tool_use_id"]
        if item.get("parent_tool_use_id"):
            entry["parent_tool_use_id"] = item["parent_tool_use_id"]
        # TASK-2110: LLM-response membership (fallback blob for the read model).
        if item.get("response_id"):
            entry["response_id"] = item["response_id"]
        # Tool failure flag (SDK ToolResultBlock.is_error), threaded so a
        # recalled turn re-tints failed tool cards red without re-deriving
        # failure from result text. Only persist when true to keep the blob lean.
        if item.get("is_error"):
            entry["is_error"] = True
        # Interleave reconstruction: chars of assistant text before this tool.
        if item.get("text_offset") is not None:
            entry["text_offset"] = item["text_offset"]
        # Backend that produced this tool call ("codex", "claude-code",
        # "local"). Persisted so /v1/tool-calls recall can re-route to
        # the frontend's provider-aware renderer registry
        # (FileChangeBody / BashBody / …). Without this, codex turns
        # rehydrate from the DB without provider and the registry never
        # matches, falling back to GenericClaudeBody.
        if item.get("provider"):
            entry["provider"] = item["provider"]
        normalized.append(entry)
    return normalized


def write_debug_turn_log(
    prepared_messages: list,
    response: str,
    model: str,
    bot_id: str,
    user_id: str,
    tool_calls: list[dict] | None = None,
) -> None:
    """Write the current turn's request/response data to a debug log file.

    Called when debug logging is enabled. Overwrites the file on each turn
    to show the most recent request/response for review.
    """
    try:
        logs_dir = resolve_log_dir()
        logs_dir.mkdir(parents=True, exist_ok=True)

        log_file = logs_dir / "debug_turn.txt"

        # Build the log content
        lines = []
        lines.append("=" * 80)
        lines.append(f"DEBUG TURN LOG - {datetime.now().isoformat()}")
        lines.append(f"Model: {model}")
        lines.append(f"Bot: {bot_id}")
        lines.append(f"User: {user_id}")
        lines.append("=" * 80)
        lines.append("")

        # Request data - all context messages
        lines.append("─" * 40)
        lines.append("REQUEST MESSAGES")
        lines.append("─" * 40)
        for i, msg in enumerate(prepared_messages):
            msg = message_to_dict(msg)
            role, content, timestamp = msg.get("role", "unknown"), msg.get("content", ""), msg.get("timestamp", 0)
            lines.append(f"\n[{i}] Role: {role}")
            lines.append(f"    Timestamp: {timestamp}")
            lines.append(f"    Content ({len(content)} chars):")
            lines.append("    " + "─" * 36)
            # Indent content for readability
            for content_line in str(content).split("\n"):
                lines.append(f"    {content_line}")
            lines.append("")

        # Tool calls section (between request and response)
        if tool_calls:
            total_calls = len(tool_calls)
            iterations = max((tc.get("iteration", 1) for tc in tool_calls), default=1)
            lines.append("─" * 40)
            lines.append(f"TOOL CALLS ({total_calls} call{'s' if total_calls != 1 else ''} across {iterations} iteration{'s' if iterations != 1 else ''})")
            lines.append("─" * 40)
            for idx, tc in enumerate(tool_calls, 1):
                lines.append("")
                lines.append(f"[{idx}] Tool: {tc.get('tool', 'unknown')}")
                params = tc.get('parameters', {})
                if isinstance(params, dict):
                    for pk, pv in params.items():
                        lines.append(f"    {pk}: {pv}")
                else:
                    lines.append(f"    Parameters: {params}")
                result = tc.get('result', '')
                lines.append(f"    Result ({len(result)} chars):")
                lines.append("    " + "─" * 36)
                for result_line in str(result)[:2000].split("\n"):
                    lines.append(f"    {result_line}")
            lines.append("")

        # Response data
        lines.append("─" * 40)
        lines.append("RESPONSE")
        lines.append("─" * 40)
        lines.append(f"Length: {len(response)} chars")
        lines.append("")
        lines.append(response)
        lines.append("")

        # Also dump as JSON for machine parsing
        lines.append("─" * 40)
        lines.append("JSON FORMAT (for parsing)")
        lines.append("─" * 40)

        json_data = {
            "timestamp": datetime.now().isoformat(),
            "model": model,
            "bot_id": bot_id,
            "user_id": user_id,
            "request": [message_to_dict(msg) for msg in prepared_messages],
            "tool_calls": normalize_tool_call_details(tool_calls),
            "response": response,
        }
        lines.append(json.dumps(json_data, indent=2, ensure_ascii=False, default=str))

        # Write to file (overwrite)
        log_file.write_text("\n".join(lines), encoding="utf-8")
        log.debug(f"Debug turn log written to: {log_file}")

    except Exception as e:
        log.warning(f"Failed to write debug turn log: {e}")
