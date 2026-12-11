"""TASK-3002 step 1: the durable sink forwards every write unchanged."""

from unittest.mock import MagicMock

import pytest

from llm_bawt.sessions import persistence as sp
from llm_bawt.sessions.persistence import DURABLE, DurableSink, persistence_for_session

_REAL_IS_PRIVATE = sp.is_private_session


@pytest.fixture(autouse=True)
def _no_db(monkeypatch):
    monkeypatch.setattr(sp, "_lookup_private", lambda sid: sid.startswith("priv"))
    monkeypatch.setattr(sp, "is_private_session",
                        lambda sid, lookup=None: bool(sid) and sid.startswith("priv"))
    sp._private_cache.clear()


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


class FakeRedis:
    def __init__(self):
        self.lists, self.ttl = {}, {}

    def rpush(self, key, value):
        self.lists.setdefault(key, []).append(value)

    def expire(self, key, seconds):
        self.ttl[key] = seconds

    def lrange(self, key, start, end):
        return list(self.lists.get(key, []))


def test_private_session_resolves_ephemeral_sink_and_binds_turn():
    sink = sp.bind_turn_for_session("turn-p", "priv-1")
    assert isinstance(sink, sp.EphemeralSink) and sink.private
    assert sp.persistence_for_turn("turn-p") is sink
    assert sp.bind_turn_for_session("turn-d", "s-2") is DURABLE
    assert sp.persistence_for_turn("turn-d") is DURABLE


def test_ephemeral_sink_round_trips_history_through_redis_only():
    redis = FakeRedis()
    sink = sp.EphemeralSink("priv-1", redis_factory=lambda: redis)
    history = MagicMock()
    history.messages = []
    sink.add_history_message(history, "user", "secret", message_id="m1", session_id="priv-1")
    sink.add_memory_message(MagicMock(), "user", "steer", "priv-1", None, "m2")
    history.add_message.assert_not_called()
    assert redis.ttl["private:priv-1:history"] == sp.PRIVATE_HISTORY_TTL_SECONDS
    loaded = MagicMock()
    sink.load_history(loaded, "priv-1")
    assert [(m.role, m.content, m.db_id) for m in loaded.messages] == [
        ("user", "secret", "m1"), ("user", "steer", "m2")]


def test_ephemeral_sink_strips_turn_log_content_and_skips_records():
    sink = sp.EphemeralSink("priv-1", redis_factory=FakeRedis)
    fields = sink.turn_log_fields({
        "turn_id": "t", "user_prompt": "secret", "response_text": "reply", "error_text": "boom",
        "request_payload": {"messages": [{"content": "secret"}]},
        "tool_calls": [{"name": "search", "arguments": {"q": "secret"}}],
    })
    assert fields == {"turn_id": "t", "user_prompt": "", "response_text": "", "error_text": "",
                      "request_payload": {"messages": []}, "tool_calls": [{"name": "search"}]}
    writer = MagicMock()
    assert sink.record(writer, 1) is None
    sink.write_debug_turn(writer)
    writer.assert_not_called()


def test_privacy_lookup_caches_known_sessions_only():
    calls = []

    def lookup(sid):
        calls.append(sid)
        return {"a": True}.get(sid)

    assert _REAL_IS_PRIVATE("a", lookup) is True
    assert _REAL_IS_PRIVATE("a", lookup) is True
    assert _REAL_IS_PRIVATE("missing", lookup) is False
    assert _REAL_IS_PRIVATE("missing", lookup) is False
    assert _REAL_IS_PRIVATE(None, lookup) is False
    assert calls == ["a", "missing", "missing"]
