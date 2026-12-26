"""Format a started turn as an OpenAI ``chat.completion.chunk`` event stream.

Formatting only: nothing here may affect the turn, because a turn whose client
left, or that never had one, is not rendered at all.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator

from ..utils.speech_text import StreamingEmoteFilter
from .http_errors import client_error_text, safe_error_text
from .logging import get_service_logger
from .model_failure import shown_error
from .turn_handle import TurnHandle
from .turn_stream_finalize import turn_failure_suffix

log = get_service_logger(__name__)

KEEPALIVE_SECONDS = 15.0
DONE = "data: [DONE]\n\n"

_MAX_HOLD_CHARS = 120
_HARD_BOUNDARY = frozenset(".!?…\n")  # sentence / hard stops
_SOFT_BOUNDARY = frozenset(",;:)]}\"'’”")  # clause / closing punctuation


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


class ChunkFormat:
    """Builds the chunks of one response, all under its id and start time."""

    def __init__(self, model: str):
        self.id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        self.created = int(time.time())
        self.model = model

    def chunk(self, delta: dict, *, finish: str | None = None, model: str | None = None) -> str:
        return sse({
            "id": self.id, "object": "chat.completion.chunk", "created": self.created,
            "model": model or self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })

    def text(self, text: str) -> str:
        return self.chunk({"content": text})

    def tool_call(self, index: int, call_id: str, name: str, arguments: str, **extra: Any) -> str:
        return self.chunk({"tool_calls": [{
            "index": index, "id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments}, **extra,
        }]})

    def warning(self, *warnings: str) -> str:
        return sse({"object": "service.warning", "model": self.model, "warnings": list(warnings)})

    def stop(self, *, model: str | None = None, finish: str = "stop") -> list[str]:
        """The trailer: an empty chunk with the finish reason, then [DONE]."""
        return [self.chunk({}, finish=finish, model=model), DONE]

    def failed(self, error: Exception) -> list[str]:
        """In-band failure for a stream whose 200 headers were already sent."""
        return [
            self.warning(f"request_failed: {client_error_text(error, 'Streaming request failed')}"),
            *self.stop(),
        ]


class TextHold:
    """Holds text until a sentence or clause ends (TASK-367).

    A tool card then lands after its complete lead-in instead of mid-word.
    """

    def __init__(self):
        self._held = ""

    def add(self, text: str) -> str:
        """Add ``text``; return what can be sent now."""
        self._held += text
        return self.release(self._cut())

    def release(self, cut: int | None = None) -> str:
        """Everything held, or its first ``cut`` characters."""
        cut = len(self._held) if cut is None else cut
        ready, self._held = self._held[:cut], self._held[cut:]
        return ready

    def _cut(self) -> int:
        for boundary in (_HARD_BOUNDARY, _SOFT_BOUNDARY):
            for i in range(len(self._held) - 1, -1, -1):
                if self._held[i] in boundary:
                    return i + 1
        # A long run without punctuation (code, URLs) would stall: release it
        # up to the last space so no word is split.
        if len(self._held) >= _MAX_HOLD_CHARS:
            return self._held.rfind(" ") + 1 or len(self._held)
        return 0


async def openai_stream(turn: TurnHandle) -> AsyncIterator[str]:
    """Yield ``turn`` as server-sent events, ending with [DONE]."""
    fmt = ChunkFormat(turn.model)
    if turn.refusal is not None:
        # Headers are already sent; report it in-band, never a truncated stream.
        for event in fmt.failed(turn.refusal):
            yield event
        return
    if turn.receipt is not None:
        yield sse(turn.receipt)
        yield DONE
        return
    if turn.resumed is not None:
        yield sse({**turn.resumed, "object": "chat.completion.session_resumed"})
    if turn.warnings:
        yield fmt.warning(*turn.warnings)

    ctx = turn.context
    # Emote filtering changes the displayed text, so it is only for
    # voice-optimized chat bots. An agent's asterisks are markdown, and its
    # tool offsets count the unfiltered text (TASK-799).
    emotes = (
        StreamingEmoteFilter()
        if getattr(ctx.llm_bawt.bot, "voice_optimized", False) and not ctx.is_agent_backend else None
    )
    hold = TextHold()
    open_tool_calls = 0

    def held_text() -> list[str]:
        parts = (hold.release(), emotes.flush() if emotes else "")
        return [fmt.text(part) for part in parts if part]

    while True:
        try:
            item = await asyncio.wait_for(turn.next(), timeout=KEEPALIVE_SECONDS)
        except asyncio.TimeoutError:
            yield ": keepalive\n\n"
            continue

        if item is None:
            for event in held_text():
                yield event
            if ctx.progress.terminal_error_text:
                # The turn failed with no reply; finalize saved this note as it.
                yield fmt.text(ctx.progress.text)
            if ctx.progress.animation:
                yield sse({"object": "service.animation", "animation": ctx.progress.animation})
            for event in fmt.stop(model=ctx.progress.upstream_model,
                                  finish="cancelled" if ctx.replaced else "stop"):
                yield event
            return

        if isinstance(item, Exception):
            log.error("Streaming backend failed: %s", item)
            for event in held_text():
                yield event
            yield fmt.warning(
                f"stream_interrupted: {shown_error(client_error_text(item, 'Streaming backend failed', 'Stream interrupted'))}")
            # The same marker finalize saves; the UI drops the warning whenever
            # partial text exists.
            yield fmt.text(turn_failure_suffix(
                ctx.progress.text, safe_error_text(item, "Stream interrupted"), ctx.progress.model_failure,
                llm_bawt=ctx.llm_bawt))
            for event in fmt.stop():
                yield event
            return

        if isinstance(item, str):
            if emotes:
                item = emotes.process(item)
            if ctx.is_agent_backend:
                item = hold.add(item)
            if item:
                yield fmt.text(item)
            continue

        # An event: send the text before it first, so order is kept.
        if text := hold.release():
            yield fmt.text(text)
        kind = item.get("_type") or item.get("event")
        if kind == "tool_call_delta":
            yield fmt.tool_call(item["index"], item["id"], item["name"], item["arguments"])
        elif kind == "tool_call":
            arguments = item.get("arguments", {})
            yield fmt.tool_call(
                open_tool_calls,
                # The id the live events use for this call.
                item.get("_call_id") or f"call_{uuid.uuid4().hex[:8]}",
                item.get("name", "unknown"),
                json.dumps(arguments, ensure_ascii=False) if isinstance(arguments, dict) else str(arguments),
                # Characters of reply text before this call, as saved, so the
                # client puts it where a reload will (TASK-367).
                text_offset=item.get("_text_offset"),
            )
            open_tool_calls += 1
        elif kind == "tool_result":
            if open_tool_calls:
                yield fmt.chunk({}, finish="tool_calls")
                open_tool_calls = 0
        elif kind == "tool_calls_finish":
            yield fmt.chunk({}, finish="tool_calls")
        elif kind == "reasoning_delta":
            # Its own channel, never part of the reply text (TASK-301).
            yield fmt.chunk({"reasoning_content": item.get("delta", "")})
        elif kind == "turn_usage":
            yield sse({"id": fmt.id, "created": fmt.created,
                       **{key: value for key, value in item.items() if key != "_type"}})
        elif kind == "await_tool_result":
            # Already saved and published by the worker; this lets the asking
            # client show the question without a reload (TASK-370).
            yield sse({
                "object": "tool.await_result",
                "tool_use_id": item.get("tool_use_id") or "",
                "tool_name": item.get("tool_name", ""),
                "arguments": item.get("arguments") or {},
                "session_key": item.get("session_key", ""),
                "provider": item.get("provider", ""),
                "live_deadline": item.get("live_deadline"),
                "trigger_message_id": item.get("trigger_message_id"),
                "bot_id": ctx.bot_id,
                "turn_id": ctx.turn_log_id,
            })
        # Approvals and finished tool events reach clients on the live stream.
