"""OpenAI Chat Completions SSE → Anthropic Messages SSE.

Kimi For Coding exposes only ``/chat/completions``. Its stream carries visible
text in ``choices[].delta.content``, reasoning in ``reasoning_content``, and
fragmented function calls in ``tool_calls``. This module converts that dialect
to the strict Anthropic block lifecycle expected by the Claude Agent SDK.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

from .repetition_breaker import RepetitionBreaker, RepetitionLoopError
from . import sse_frames as frames
from .tool_sanitizers import ToolArgumentCleaner

logger = logging.getLogger(__name__)

_STOP_REASON_MAP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "max_tokens": "max_tokens",
    "max_output_tokens": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "refusal",
}


def _usage(payload: dict[str, Any]) -> tuple[int, int, int]:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return 0, 0, 0
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    details = usage.get("prompt_tokens_details")
    cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
    # Kimi also exposes cached_tokens at the usage top level on some responses.
    cached = max(cached, int(usage.get("cached_tokens") or 0))
    return prompt, completion, cached


async def chat_completions_to_anthropic_sse(
    lines: AsyncIterator[str],
    *,
    anthropic_model: str,
    tool_schemas: list[dict] | None = None,
    allowed_skill_names: tuple[str, ...] = (),
) -> AsyncIterator[bytes]:
    """Translate one Chat Completions SSE stream into Anthropic SSE bytes."""
    message_id = f"msg_{uuid.uuid4().hex[:24]}"
    yield frames.message_start(message_id, anthropic_model)

    next_index = 0
    open_block: tuple[str, int] | None = None
    tool_calls: dict[int, dict[str, str]] = {}
    loop_breaker = RepetitionBreaker()
    cleaner = ToolArgumentCleaner(tool_schemas, allowed_skill_names=allowed_skill_names)
    finish_reason: str | None = None
    prompt_tokens = completion_tokens = cached_tokens = 0

    async def close_open(*, sign_thinking: bool = True) -> AsyncIterator[bytes]:
        nonlocal open_block
        if open_block is None:
            return
        kind, index = open_block
        if kind == "thinking" and sign_thinking:
            yield frames.signature_delta(index, f"reasoning:{message_id}")
        yield frames.block_stop(index)
        open_block = None

    try:
        async for line in lines:
            line = line.strip()
            if not line or line.startswith(("event:", ":")):
                continue
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                break
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                logger.debug("Skipping malformed Chat Completions SSE data line")
                continue

            error = payload.get("error")
            if isinstance(error, dict):
                async for frame in close_open():
                    yield frame
                yield frames.error(
                    error.get("type") or "upstream_error",
                    error.get("message") or "Kimi upstream error",
                )
                return

            p_prompt, p_completion, p_cached = _usage(payload)
            if p_prompt or p_completion or p_cached:
                prompt_tokens = p_prompt
                completion_tokens = p_completion
                cached_tokens = p_cached

            choices = payload.get("choices") or []
            if not choices:
                continue
            choice = choices[0] if isinstance(choices[0], dict) else {}
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                continue

            reasoning = delta.get("reasoning_content") or ""
            if reasoning:
                if open_block is None or open_block[0] != "thinking":
                    async for frame in close_open():
                        yield frame
                    open_block = ("thinking", next_index)
                    next_index += 1
                    yield frames.thinking_start(open_block[1])
                yield frames.thinking_delta(open_block[1], reasoning)

            content = delta.get("content") or ""
            if content:
                if open_block is None or open_block[0] != "text":
                    async for frame in close_open():
                        yield frame
                    open_block = ("text", next_index)
                    next_index += 1
                    yield frames.text_start(open_block[1])
                yield frames.text_delta(open_block[1], content)

            for part in delta.get("tool_calls") or []:
                if not isinstance(part, dict):
                    continue
                try:
                    tool_index = int(part.get("index", 0) or 0)
                except (TypeError, ValueError):
                    tool_index = 0
                call = tool_calls.setdefault(
                    tool_index, {"id": "", "name": "", "arguments": ""}
                )
                if part.get("id"):
                    call["id"] = str(part["id"])
                function = part.get("function") or {}
                if isinstance(function, dict):
                    if function.get("name"):
                        call["name"] = str(function["name"])
                    if function.get("arguments"):
                        piece = str(function["arguments"])
                        # Arguments are buffered until finish; watch them so a
                        # loop stops mid-stream rather than at max_tokens.
                        loop_breaker.observe(tool_index, piece, kind="tool_use")
                        call["arguments"] += piece

        if finish_reason not in _STOP_REASON_MAP:
            raise RuntimeError("Chat Completions stream ended without a valid finish_reason")

        async for frame in close_open():
            yield frame

        for tool_index in sorted(tool_calls):
            call = tool_calls[tool_index]
            call_id = call["id"] or f"tool_{uuid.uuid4().hex[:20]}"
            index = next_index
            next_index += 1
            yield frames.tool_start(index, call_id, call["name"])
            yield frames.tool_input_delta(index, cleaner.clean(call["arguments"], call["name"]))
            yield frames.block_stop(index)

        mapped_stop = _STOP_REASON_MAP.get(finish_reason or "", "end_turn")
        # Length outranks tool presence: otherwise the shared route guard
        # cannot distinguish truncated calls from a valid complete batch.
        stop_reason = "max_tokens" if mapped_stop == "max_tokens" else (
            "tool_use" if tool_calls else mapped_stop
        )
        uncached = max(prompt_tokens - cached_tokens, 0)
        logger.info(
            "Chat Completions usage: input=%d cached=%d uncached=%d output=%d cache_hit=%.1f%%",
            prompt_tokens,
            cached_tokens,
            uncached,
            completion_tokens,
            (100.0 * cached_tokens / prompt_tokens) if prompt_tokens else 0.0,
        )
        yield frames.message_delta(stop_reason, {
            "input_tokens": uncached,
            "output_tokens": completion_tokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": cached_tokens,
        })
        yield frames.message_stop()
    except RepetitionLoopError:
        raise  # a model failure, not a translator bug; the route reports it
    except Exception as exc:  # noqa: BLE001
        logger.exception("Chat Completions stream translation failed")
        async for frame in close_open():
            yield frame
        yield frames.error(
            "proxy_stream_error", f"Chat Completions stream translation failed: {exc}",
        )
