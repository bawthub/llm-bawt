"""What the bot is doing, on the reply stream of a caller with no event stream (TASK-4938).

An agent's reply stream is silent until the turn ends; its tools and phases go
only to the unified Redis stream that browser windows read. A terminal has just
its one request, so with ``X-LLM-Bawt-Turn-Events: comment`` that request also
carries those events, as ``: llm-bawt-event`` comments an OpenAI client ignores.
They are for a status line only: losing them never changes the reply.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import suppress
from typing import Any, AsyncIterator

from agent_bridge.subscriber import RedisSubscriber

from ..chat_response_adapter import EXTENSION_COMMENT
from ..logging import get_service_logger

log = get_service_logger(__name__)

TURN_EVENTS_HEADER = "X-LLM-Bawt-Turn-Events"
CLAIM_TIMEOUT_S = 3.0

_TYPES = frozenset({
    "tool_event", "upstream_status", "text_delta", "reasoning_delta", "turn_complete",
    "tool_approval_required", "approval_resolved",
    "tool_await_result", "tool_await_resolved", "question_answered",
})
# One of these per turn is enough: it says that writing or thinking has begun.
_ONCE = frozenset({"text_delta", "reasoning_delta"})
_FIELDS = (
    "_type", "event", "turn_id", "trigger_message_id", "tool_name", "call_id", "tool_use_id",
    "parent_tool_use_id", "iteration", "exec_tracked", "pending", "args_seq", "is_error",
    "request_id", "question_id", "phase", "state", "since", "self_hosted", "ts",
)
_ARGUMENT_WORDS = frozenset({"description", "purpose"})
_WORDS_MAX = 300
_RESULT_MAX = 1000


def slim_event(event: dict[str, Any]) -> dict[str, Any] | None:
    """``event`` with only what a status line needs, or None when it needs none of it."""
    kind = event.get("_type")
    if kind not in _TYPES or not event.get("bot_id"):
        return None
    out = {key: event[key] for key in _FIELDS if event.get(key) is not None}
    if kind == "upstream_status" and event.get("text"):
        out["text"] = str(event["text"])[:_WORDS_MAX]
    arguments = event.get("arguments")
    if kind == "tool_event" and isinstance(arguments, dict):
        # Every key stays: the last one of a call still being written may be cut off.
        out["arguments"] = {
            key: value[:_WORDS_MAX] if key in _ARGUMENT_WORDS and isinstance(value, str) else None
            for key, value in arguments.items()
        }
    if event.get("event") == "tool_end" and event.get("result") is not None:
        result = event["result"]
        text = result if isinstance(result, str) else json.dumps(result, default=str)
        if len(text) <= _RESULT_MAX:
            out["result"] = text
    return out


class TurnEvents:
    """One request's own read of its bot's events, from before the turn is admitted."""

    def __init__(self, subscriber: Any, reader: Any) -> None:
        self._subscriber = subscriber
        self._reader = reader

    @classmethod
    async def open(cls, redis_url: str, bot_id: str, user_id: str) -> TurnEvents | None:
        """None when the events can't be read; the reply goes on without them."""
        # Its own connection, as for a browser window: a cancelled blocking read
        # strands the connection it was using.
        subscriber = RedisSubscriber(redis_url)
        try:
            async with asyncio.timeout(CLAIM_TIMEOUT_S):
                await subscriber.connect()
                reader = subscriber.ui_stream(bot_id, user_id, f"turn-events-{uuid.uuid4().hex}")
                await reader.claim()
            return cls(subscriber, reader)
        except BaseException as exc:
            with suppress(Exception):
                await subscriber.close()
            if not isinstance(exc, Exception):
                raise
            log.warning("Turn events unavailable for this reply: %s", exc)
            return None

    async def close(self) -> None:
        with suppress(Exception):
            await self._subscriber.close()

    async def comments(self) -> AsyncIterator[str]:
        begun: set[tuple[str, str]] = set()
        async for event in self._reader.events():
            slim = slim_event(event) if event else None
            if slim is None:
                continue
            if slim["_type"] in _ONCE:
                mark = (slim["_type"], str(slim.get("turn_id")))
                if mark in begun:
                    continue
                begun.add(mark)
            yield f"{EXTENSION_COMMENT}{json.dumps({'object': 'service.turn_event', 'event': slim})}\n\n"

    async def beside(self, frames: AsyncIterator[str]) -> AsyncIterator[str]:
        """``frames`` unchanged and in order, with the events between them as they happen."""
        sources = {"frame": frames.__aiter__(), "event": self.comments()}
        waiting: dict[str, asyncio.Future] = {}
        try:
            while "frame" in sources:
                for name, source in sources.items():
                    if name not in waiting:
                        waiting[name] = asyncio.ensure_future(anext(source))
                await asyncio.wait(waiting.values(), return_when=asyncio.FIRST_COMPLETED)
                for name in ("event", "frame"):
                    if name not in waiting or not waiting[name].done():
                        continue
                    step = waiting.pop(name)
                    try:
                        item = step.result()
                    except StopAsyncIteration:
                        del sources[name]
                        continue
                    except Exception as exc:
                        if name == "frame":
                            raise
                        log.warning("Turn events stopped for this reply: %s", exc)
                        del sources[name]
                        continue
                    yield item
        finally:
            for step in waiting.values():
                step.cancel()
            await asyncio.gather(*waiting.values(), return_exceptions=True)
            for source in sources.values():
                aclose = getattr(source, "aclose", None)
                if aclose is not None:
                    with suppress(Exception):
                        await aclose()
            await self.close()
