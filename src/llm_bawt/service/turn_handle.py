"""What ``start_turn`` returns: one admitted chat turn, read as typed items.

The turn runs on its own worker and finishes whether or not anyone reads it.
Callers that need the outcome read the turn row once ``wait`` returns; HTTP
routes format the items with :mod:`openai_stream`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from .turn_stream_context import TurnStreamContext


@dataclass
class TurnHandle:
    """A started turn, or why none was started (``refusal`` or ``receipt``)."""

    model: str
    #: Refused before launch, with the reason to show the caller.
    refusal: Exception | None = None
    #: Queued instead of started: the durable admission receipt.
    receipt: dict | None = None
    #: Service warnings for this turn, such as a fallback model.
    warnings: list[str] = field(default_factory=list)
    #: The session-resumed event, when this turn reopened a session.
    resumed: dict | None = None
    context: TurnStreamContext | None = None

    async def next(self) -> Any:
        """The next item: text, an event dict, an Exception, or None at the end.

        Nothing but the end follows an Exception. Safe to cancel, so callers
        may time out.
        """
        return None if self.context is None else await self.context.chunk_queue.get()

    async def items(self) -> AsyncIterator[Any]:
        """Every item of the turn, ending with the Exception if it failed."""
        while (item := await self.next()) is not None:
            yield item
            if isinstance(item, Exception):
                return

    async def wait(self) -> Exception | None:
        """Return once the turn has ended and its row says how; its failure, if any.

        Unlike :meth:`items`, this reads past a failure to the end marker, which
        the worker queues only after it has recorded the outcome.
        """
        failure = None
        while (item := await self.next()) is not None:
            if isinstance(item, Exception):
                failure = item
        return failure


def is_execution_item(item: Any) -> bool:
    """TASK-2480: does this item prove the turn's run reached the model?

    Output does (text, reasoning, a tool call), and so does the run failing.
    Tool results, usage and turn bookkeeping follow output or prove nothing.
    Text counts from its first fragment, even while the reader-facing stream
    still holds it back to finish a sentence.
    """
    if isinstance(item, dict):
        return (item.get("_type") in ("tool_call_delta", "reasoning_delta")
                or item.get("event") == "tool_call")
    return isinstance(item, Exception) or bool(item)
