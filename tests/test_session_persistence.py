"""TASK-3002 step 1: the durable sink forwards every write unchanged."""

from unittest.mock import MagicMock

import pytest

from agent_bridge.houses import commands_stream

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

    def tool_engine(self, turn_id, durable):
        return None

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


def test_private_session_resolves_ephemeral_sink_and_binds_turn():
    sink = sp.bind_turn_for_session("turn-p", "priv-1")
    assert isinstance(sink, sp.EphemeralSink) and sink.private
    assert sp.persistence_for_turn("turn-p") is sink
    assert sp.bind_turn_for_session("turn-d", "s-2") is DURABLE
    assert sp.persistence_for_turn("turn-d") is DURABLE


def test_ephemeral_sink_round_trips_history_in_memory_only():
    store = sp.PrivateHistoryStore()
    store.claim("priv-1", "bot", "u")
    sink = sp.EphemeralSink("priv-1", store=store)
    history = MagicMock()
    history.messages = []
    sink.add_history_message(history, "user", "secret", message_id="m1", session_id="priv-1")
    sink.add_memory_message(MagicMock(), "user", "steer", "priv-1", None, "m2")
    history.add_message.assert_not_called()
    loaded = MagicMock()
    sink.load_history(loaded, "priv-1")
    assert [(m.role, m.content, m.db_id) for m in loaded.messages] == [
        ("user", "secret", "m1"), ("user", "steer", "m2")]


@pytest.mark.parametrize("completion, author", [
    ({"bot_id": "bot"}, ("bot", "bot")),
    ({"bot_id": "bot", "assistant_author": {"entity_type": "system", "entity_id": "bawthub"}},
     ("system", "bawthub")),
])
def test_a_private_chats_ended_reply_keeps_who_wrote_it(completion, author):
    store = sp.PrivateHistoryStore()
    store.claim("priv-1", "bot", "u", "t1")
    sink = sp.EphemeralSink("priv-1", store=store)
    sink.add_terminal_reply({
        "turn_id": "t1", "assistant_message_id": "a1", "response_text": "line", "completion": completion})
    loaded = MagicMock()
    sink.load_history(loaded, "priv-1")
    [line] = loaded.messages
    assert (line.author_entity_type, line.author_entity_id) == author


def test_private_history_is_dropped_when_the_session_ends():
    now = [0.0]
    store = sp.PrivateHistoryStore(idle_seconds=100, clock=lambda: now[0])
    msg = MagicMock()
    # Leaving: a turn by the same bot/user in another session ends it.
    store.claim("priv-a", "bot", "u")
    store.append("priv-a", msg)
    store.enter("priv-a", "bot", "other-user")
    store.enter("priv-a", "other-bot", "u")
    assert store.messages("priv-a") == [msg]
    store.enter("s-normal", "bot", "u")
    assert store.messages("priv-a") == [] and "priv-a" not in store
    # Explicit end (delete).
    store.claim("priv-b", "bot", "u")
    store.append("priv-b", msg)
    sp.PrivateHistoryStore.end(store, "priv-b")
    assert "priv-b" not in store
    # Idle expiry.
    store.claim("priv-c", "bot", "u")
    store.append("priv-c", msg)
    now[0] = 101
    assert store.messages("priv-c") == []


def test_a_late_write_never_brings_an_ended_private_session_back():
    store = sp.PrivateHistoryStore()
    store.claim("priv-1", "bot", "u", "old")
    store.keep_turn("priv-1", "old", response_text="so far")
    store.end("priv-1")
    store.append("priv-1", MagicMock())
    store.keep_turn("priv-1", "old", response_text="secret")
    assert "priv-1" not in store
    # Reopened by a new turn: the old turn still has no place in it.
    store.claim("priv-1", "bot", "u", "new")
    store.append("priv-1", MagicMock(), "old")
    store.keep_turn("priv-1", "old", response_text="secret")
    assert store.messages("priv-1") == [] and store.turn("priv-1", "old") == {}
    store.append("priv-1", MagicMock(), "new")
    assert len(store.messages("priv-1")) == 1


def test_bind_turn_for_session_ends_the_owners_other_private_sessions(monkeypatch):
    store = sp.PrivateHistoryStore()
    monkeypatch.setattr(sp, "PRIVATE_HISTORY", store)
    sp.bind_turn_for_session("t1", "priv-x", "bot", "u")
    store.append("priv-x", MagicMock())
    sp.bind_turn_for_session("t2", "s-normal", "bot", "u")
    assert "priv-x" not in store
    sp.release_turn("t1")


def test_ephemeral_sink_strips_turn_log_content_and_skips_records():
    sink = sp.EphemeralSink("priv-1", store=sp.PrivateHistoryStore())
    fields = sink.turn_log_fields({
        "turn_id": "t", "user_prompt": "secret", "response_text": "reply", "error_text": "boom",
        "request_payload": {"messages": [{"content": "secret"}]},
        "tool_calls": [{"name": "search", "arguments": {"q": "secret"}}],
    })
    assert fields == {"turn_id": "t", "user_prompt": "", "response_text": "", "error_text": "",
                      "request_payload": {"messages": [], "session_id": "priv-1"}, "tool_calls": [{"name": "search"}]}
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


def test_ending_a_private_session_tells_the_bridges_without_content(monkeypatch):
    from types import SimpleNamespace

    from llm_bawt import bots
    from llm_bawt.sessions.persistence import end_private_session

    monkeypatch.setattr(bots, "get_bot", lambda slug: SimpleNamespace(
        house="h1" if slug == "housed" else None))
    sent = []
    publish = lambda fields, stream: sent.append((stream, fields))  # noqa: E731
    end_private_session("priv-9", "dash", publish=publish)
    end_private_session("plain-1", None, publish=publish)
    ended = {"action": "private.end", "bot": "dash", "private_session": "priv-9"}
    assert sent == [("agent:commands", ended)]
    sent.clear()
    end_private_session("priv-9", "housed", publish=publish)
    assert sent == [(stream, {**ended, "bot": "housed"})
                    for stream in ("agent:commands", commands_stream("h1"))]
