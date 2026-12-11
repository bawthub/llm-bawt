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
