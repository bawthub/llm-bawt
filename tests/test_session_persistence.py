"""TASK-3002 step 1: the durable sink forwards every write unchanged."""

from unittest.mock import MagicMock

from llm_bawt.sessions.persistence import DURABLE, DurableSink, persistence_for_session


def test_sessions_resolve_to_durable_sink():
    assert persistence_for_session(None) is DURABLE
    assert persistence_for_session("s-1") is DURABLE
    assert DURABLE.private is False


def test_durable_sink_forwards_history_and_memory_writes():
    history, memory = MagicMock(), MagicMock()
    sink = DurableSink()
    sink.add_history_message(history, "user", "hi", message_id="m1", session_id="s")
    history.add_message.assert_called_once_with("user", "hi", message_id="m1", session_id="s")
    sink.add_memory_message(memory, "user", "hi", "s", None, "m2")
    memory.add_message.assert_called_once_with("user", "hi", "s", None, "m2")


def test_durable_sink_keeps_turn_log_fields_and_writes_debug_file():
    fields = {"turn_id": "t", "user_prompt": "secret", "response_text": "reply"}
    assert DURABLE.turn_log_fields(fields) is fields
    writer = MagicMock()
    DURABLE.write_debug_turn(writer, 1, a=2)
    writer.assert_called_once_with(1, a=2)


def test_durable_sink_runs_side_records_and_returns_their_result():
    writer = MagicMock(return_value=7)
    assert DURABLE.record(writer, "s", k=1) == 7
    writer.assert_called_once_with("s", k=1)


class _KeepNothing(DurableSink):
    private = True

    def record(self, writer, *args, **kwargs):
        return None


def test_turn_sink_binding_routes_turn_keyed_writers_until_released():
    from llm_bawt.service.tool_event_coordinator import ToolEventCoordinator
    from llm_bawt.sessions.persistence import bind_turn, persistence_for_turn, release_turn

    assert persistence_for_turn("t-1") is DURABLE
    sink = _KeepNothing()
    bind_turn("t-1", sink)
    try:
        assert persistence_for_turn("t-1") is sink
        coordinator = ToolEventCoordinator.__new__(ToolEventCoordinator)
        coordinator.store = MagicMock()
        public = coordinator.start({"turn_id": "t-1", "call_id": "c"})
        end = coordinator.end({"turn_id": "t-1", "call_id": "c", "result": "x"})
        coordinator.store.save_start.assert_not_called()
        coordinator.store.save_result.assert_not_called()
        assert public["_tool_persisted"] is True and "record_id" not in public
        assert end["result_meta"]["available"] is False
    finally:
        release_turn("t-1")
    assert persistence_for_turn("t-1") is DURABLE
