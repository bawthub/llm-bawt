"""The Anthropic Messages stream events the proxy writes, one function each.

Every frame the proxy builds itself goes through here, so the translators, the
retry splice and error reporting cannot disagree about the wire shape. Frames
relayed from an Anthropic-compatible upstream are passed through untouched.
"""

from __future__ import annotations

import json
from typing import Any


def sse(payload: dict[str, Any]) -> bytes:
    """One frame; Anthropic names the event in both ``event:`` and ``type``."""
    data = json.dumps(payload, separators=(",", ":"))
    return f"event: {payload['type']}\ndata: {data}\n\n".encode()


def ping() -> bytes:
    return sse({"type": "ping"})


def message_start(message_id: str, model: str) -> bytes:
    """Opens the message. Real usage is only known at the end (message_delta)."""
    return sse({
        "type": "message_start",
        "message": {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": model,
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
        },
    })


def _block_start(index: int, block: dict[str, Any]) -> bytes:
    return sse({"type": "content_block_start", "index": index, "content_block": block})


def text_start(index: int) -> bytes:
    return _block_start(index, {"type": "text", "text": ""})


def thinking_start(index: int) -> bytes:
    return _block_start(index, {"type": "thinking", "thinking": "", "signature": ""})


def tool_start(index: int, call_id: str, name: str) -> bytes:
    return _block_start(index, {"type": "tool_use", "id": call_id, "name": name, "input": {}})


def _block_delta(index: int, delta: dict[str, Any]) -> bytes:
    return sse({"type": "content_block_delta", "index": index, "delta": delta})


def text_delta(index: int, text: str) -> bytes:
    return _block_delta(index, {"type": "text_delta", "text": text})


def thinking_delta(index: int, thinking: str) -> bytes:
    return _block_delta(index, {"type": "thinking_delta", "thinking": thinking})


def signature_delta(index: int, signature: str) -> bytes:
    return _block_delta(index, {"type": "signature_delta", "signature": signature})


def tool_input_delta(index: int, partial_json: str) -> bytes:
    return _block_delta(index, {"type": "input_json_delta", "partial_json": partial_json})


def block_stop(index: int) -> bytes:
    return sse({"type": "content_block_stop", "index": index})


def message_delta(stop_reason: str, usage: dict[str, Any]) -> bytes:
    return sse({
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": usage,
    })


def message_stop() -> bytes:
    return sse({"type": "message_stop"})


def error(error_type: str, message: str, **extra: Any) -> bytes:
    """``error_type`` must be one of Anthropic's own: the Claude CLI decides
    whether to retry by matching it, and an unknown type ends the turn."""
    return sse({"type": "error", "error": {"type": error_type, "message": message, **extra}})
