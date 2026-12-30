"""The error a retained run ended in, worded as the live turn would have (TASK-4877).

When the app restarts mid-turn, nothing is left to tell the person their model
failed: recovery reads the run's end back, and this is what it says about it.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from agent_bridge.events import AgentEvent, AgentEventKind as Kind

from ...agent_backends.bridge_run_events import AgentTurnError
from ...agent_backends.upstream_status import TurnCompactions, upstream_status_queue_item
from ..model_failure import ModelFailure, explain_recovered
from ..pending_tool_calls import PendingToolCallCorrelator
from ..turn_stream_finalize import turn_failure_suffix
from ..turn_terminal_fold import reply_finished


@dataclass(frozen=True)
class RunFailure:
    error_text: str
    error_code: str | None
    failure: ModelFailure | None
    #: The whole reply was out before the run failed, so it needs no note.
    answered: bool

    def ending(self, saved: str) -> str:
        """The saved reply as the person should find it."""
        if self.answered and saved.strip():
            return saved
        return saved.rstrip() + turn_failure_suffix(saved, self.error_text, self.failure)


def read_run_failure(config: Any, row: Any, events: Sequence[AgentEvent]) -> RunFailure | None:
    """How an ended run failed, or None when it reported no error.

    May ask the user's model server whether it is there, so call it off the API loop.
    """
    error = None
    tools, compactions = PendingToolCallCorrelator(), TurnCompactions()
    for event in events:
        if event.kind is Kind.ERROR:
            error = AgentTurnError.from_event(row.agent_backend, event)
        elif event.kind is Kind.TOOL_START:
            tools.start(call_id=event.event_id, tool_name=event.tool_name or "", tool_use_id=event.tool_use_id)
        elif event.kind is Kind.TOOL_END:
            tools.finish(tool_name=event.tool_name or "", tool_use_id=event.tool_use_id)
        elif event.kind is Kind.UPSTREAM_STATUS:
            compactions.observe(upstream_status_queue_item(event), 0)
    if error is None:
        return None
    return RunFailure(
        str(error), error.error_code,
        explain_recovered(config, row.bot_id, row.model, str(error),
                          tool_running=tools.running, compacting=compactions.running),
        reply_finished(events),
    )
