"""Shared tool-call records and result formatting."""

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .taint import escape_tool_body


@dataclass
class ToolCall:
    """A normalized tool call ready for execution."""

    name: str
    arguments: dict[str, Any]
    raw_text: str
    # Provider-assigned call id, when the model API gives one (native tools).
    tool_use_id: str = ""
    # Pictures the result carried, as data URLs (tools/result_images.py). Kept
    # off the text result, which is logged and stored.
    images: list[str] = field(default_factory=list, repr=False, compare=False)

    def __str__(self) -> str:
        return f"ToolCall({self.name}, {self.arguments})"


def parse_tool_arguments(raw: Any, *, truncated: bool = False) -> tuple[dict[str, Any], str | None]:
    """Parse a model's tool-call arguments, or say why they can't be used.

    Returns ``(args, None)`` on success and ``({}, error)`` when the call must
    not run: arguments that are not valid JSON, not a JSON object, or that the
    provider cut off at its output limit. The error goes back to the model as
    the tool's result so it can retry with corrected arguments.
    """
    if truncated:
        return {}, (
            "Not executed: your reply hit the output token limit while writing this "
            "call, so its arguments are incomplete. Retry with shorter arguments."
        )
    if isinstance(raw, dict):
        return raw, None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, None
    if not isinstance(raw, str):
        return {}, f"Not executed: arguments must be a JSON object, got {type(raw).__name__}."
    try:
        args = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, (
            f"Not executed: the arguments are not valid JSON ({exc.msg} at character {exc.pos}). "
            "Retry with a valid JSON object."
        )
    if not isinstance(args, dict):
        return {}, f"Not executed: arguments must be a JSON object, got {type(args).__name__}."
    return args, None


# Parameters the executor fills in itself when a call omits them: chat bots
# aren't told their own slug, and "my profile" defaults to this bot or user.
EXECUTOR_FILLED_PARAMETERS = frozenset({"bot_id", "entity_id"})


def missing_required_arguments(name: str, args: dict[str, Any], tools_schema: list[dict] | None) -> str | None:
    """Error naming required parameters the call left out, per its schema.

    Parameters the executor defaults (``EXECUTOR_FILLED_PARAMETERS``) never count.
    """
    for tool in tools_schema or ():
        spec = tool.get("function", tool) if isinstance(tool, dict) else {}
        if spec.get("name") != name:
            continue
        params = spec.get("parameters") or spec.get("input_schema") or {}
        missing = [key for key in params.get("required") or ()
                   if key not in args and key not in EXECUTOR_FILLED_PARAMETERS]
        if missing:
            return (
                "Not executed: missing required parameter"
                f"{'s' if len(missing) > 1 else ''}: {', '.join(missing)}."
            )
        return None
    return None


_TOOL_RESULT_RE = re.compile(
    r'^<tool_result\b[^>]*>\n?(.*?)\n?</tool_result>',
    re.DOTALL,
)


_TOOL_RESULT_ERROR_RE = re.compile(r'^<tool_result\b[^>]*\bstatus="error"')


def tool_result_is_error(text: Any) -> bool:
    """Whether an executor result is a ``format_tool_result`` error envelope.

    The status lives only in the wrapper tag, so check before any caller
    strips it with :func:`strip_tool_result_tags`.
    """
    return isinstance(text, str) and _TOOL_RESULT_ERROR_RE.match(text) is not None


def strip_tool_result_tags(text: str) -> str:
    """Remove ``<tool_result>`` wrapper tags, returning the inner content.

    Used by the native tool-calling path where results go into structured
    ``function_call_output`` items and the XML wrapper is wasted tokens.
    Also strips the ``[IMPORTANT: ...]`` error suffix injected for text-based formats.
    """
    m = _TOOL_RESULT_RE.match(text)
    if m:
        inner = m.group(1)
        # Drop the text-format error instruction suffix if present
        remainder = text[m.end():]
        if remainder.startswith("\n"):
            remainder = remainder[1:]
        if remainder.startswith("[IMPORTANT:"):
            remainder = ""
        return (inner + remainder).strip()
    return text


# TASK-3482: one cap for every tool result, like Claude Code's 50k-char
# system limit, so one large board/history read can't fill a small model.
TOOL_RESULT_MAX_CHARS = 50_000
_TRUNCATED_MARK = "[... truncated:"


def cap_tool_text(text: str, limit: int = TOOL_RESULT_MAX_CHARS) -> str:
    """Cut ``text`` to ``limit`` chars with a marker naming what was dropped.

    Text already carrying the marker passes through, so re-wrapping a capped
    result (provenance labels) never cuts its envelope.
    """
    if len(text) <= limit or _TRUNCATED_MARK in text:
        return text
    omitted = len(text) - limit
    return (text[:limit] + f"\n{_TRUNCATED_MARK} {omitted} more characters not shown. "
            "Narrow the request (filters, a smaller limit, paging) to see the rest.]")


def format_tool_result(tool_name: str, result: Any, error: str | None = None) -> str:
    """Format a tool result for injection back into the conversation.
    
    Args:
        tool_name: Name of the tool that was called.
        result: The result from the tool execution.
        error: Optional error message if tool failed.
        
    Returns:
        Formatted string to inject as a message.
    """
    if error:
        return (
            f"<tool_result name=\"{tool_name}\" status=\"error\">\n"
            f"{escape_tool_body(cap_tool_text(str(error)))}\n"
            f"</tool_result>"
        )
    
    # Format result nicely
    if isinstance(result, (dict, list)):
        result_str = json.dumps(result, indent=2, default=str)
    else:
        result_str = str(result)
    result_str = cap_tool_text(result_str)
    # Content must not be able to close its own envelope.
    result_str = escape_tool_body(result_str)

    return (
        f"<tool_result name=\"{tool_name}\" status=\"success\">\n"
        f"{result_str}\n"
        f"</tool_result>"
    )
