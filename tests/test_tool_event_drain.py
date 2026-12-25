"""Tool events that arrive over Redis are saved once, by what they carry."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt.service.tool_event_drain import ToolEventDrain

pytestmark = pytest.mark.asyncio


@pytest.fixture
def drain():
    return ToolEventDrain(SimpleNamespace(_turn_log_store=Mock(), _live_turn_phases=Mock()))


async def test_a_start_is_observed_and_saved(drain):
    event = {"event": "tool_start", "turn_id": "t", "bot_id": "b", "call_id": "c", "tool_name": "look", "ts": 5}
    await drain.receive(event)
    drain._phases.observe.assert_called_once_with(event)
    saved = drain._store.save_tool_call.call_args.kwargs
    assert (saved["turn_id"], saved["call_id"], saved["tool_name"], saved["started_at"]) == ("t", "c", "look", 5)


async def test_an_end_completes_its_call_or_becomes_a_record_of_its_own(drain):
    await drain.receive({"event": "tool_end", "call_id": "c", "result": "ok", "ts": 9, "is_error": False})
    drain._store.update_tool_call_result.assert_called_once_with(
        call_id="c", result="ok", ended_at=9, is_error=False)
    drain._store.save_tool_call.assert_not_called()
    await drain.receive({"event": "tool_end", "result": "ok", "ts": 9})
    assert drain._store.save_tool_call.call_args.kwargs["ended_at"] == 9


@pytest.mark.parametrize("event", [
    {"event": "tool_start", "_tool_persisted": True},
    {"event": "tool_start", "pending": True},
    {"event": "text"},
])
async def test_events_saved_elsewhere_are_only_observed(drain, event):
    await drain.receive(event)
    drain._phases.observe.assert_called_once()
    assert not drain._store.mock_calls
