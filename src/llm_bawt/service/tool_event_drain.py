"""Save the tool events that arrive over Redis."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from ..sessions.persistence import persistence_for_turn

if TYPE_CHECKING:
    from .background_service import BackgroundService


class ToolEventDrain:
    """Receives each drained event: notes the turn's live phase, then saves tool calls.

    Active chat turns save their tool calls through ToolEventCoordinator before
    publishing them and mark the event ``_tool_persisted``; this covers producers
    that don't. Text is saved by the turn itself (``TerminalFollower``), never here.
    """

    def __init__(self, service: BackgroundService):
        self._phases = service._live_turn_phases
        self._store = service._turn_log_store

    async def receive(self, event: dict) -> None:
        """Observe on the loop, then save off it: the Postgres writes block.

        The drain awaits each event before reading the next, which keeps tool
        writes in stream order.
        """
        self._phases.observe(event)
        if event.get("event") in ("tool_start", "tool_end"):
            await asyncio.to_thread(self._save, event)

    def _save(self, event: dict) -> None:
        persistence_for_turn(event.get("turn_id")).record(self.write, event)

    def write(self, event: dict) -> None:
        if event.get("_tool_persisted"):
            return
        if event.get("event") == "tool_start" and not event.get("pending"):
            self._store.save_tool_call(
                **self._call_fields(event),
                call_id=event.get("call_id"),
                arguments=event.get("arguments"),
                started_at=event.get("ts"),
                text_offset=event.get("text_offset"),
                reasoning_offset=event.get("reasoning_offset"),
                response_id=event.get("response_id"),
            )
        elif event.get("event") == "tool_end":
            ending = {
                "result": event.get("result", ""), "ended_at": event.get("ts"), "is_error": event.get("is_error"),
            }
            if event.get("call_id"):
                self._store.update_tool_call_result(call_id=event["call_id"], **ending)
            else:  # nothing to match it to: a complete record of its own
                self._store.save_tool_call(**self._call_fields(event), call_id=None, **ending)

    @staticmethod
    def _call_fields(event: dict) -> dict:
        return {
            "turn_id": event.get("turn_id"),
            "bot_id": event.get("bot_id"),
            "user_id": event.get("user_id"),
            "tool_name": event.get("tool_name", "unknown"),
            "iteration": event.get("iteration", 1),
            "tool_use_id": event.get("tool_use_id"),
            "parent_tool_use_id": event.get("parent_tool_use_id"),
        }
