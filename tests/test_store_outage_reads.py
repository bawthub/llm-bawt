"""A store that can't be read is reported as down, never as empty (TASK-3997)."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from llm_bawt.media.object_store import BlobBackendUnavailable
from llm_bawt.memory.postgresql_messages import PostgreSQLMessageMixin
from llm_bawt.memory.postgresql_short_term import PostgreSQLShortTermManager
from llm_bawt.service.http_errors import install_error_handlers, internal_error
from llm_bawt.service.routes import turn_logs
from llm_bawt.service.session_lifecycle import bridge_reset
from llm_bawt.service.session_lifecycle.bridge_reset import BridgeSessionResetMixin
from llm_bawt.utils.error_text import StoreUnavailable, client_error_text, note_fallback, store_errors
from llm_bawt.memory.history import HistoryManager


@pytest.mark.parametrize("call", [
    lambda b: b.get_message_by_id("m1"), lambda b: b.ignore_message_by_id("m1"),
    lambda b: b.restore_ignored_messages(), lambda b: b.stats(),
], ids=["look up", "forget", "restore", "stats"])
def test_a_message_call_during_an_outage_is_not_a_missing_message(call) -> None:
    backend = PostgreSQLMessageMixin()
    backend.engine, backend.bot_id = create_engine("sqlite://"), "bot-a"
    backend._messages_table_name, backend._forgotten_table_name = "missing", "missing_too"
    with pytest.raises(StoreUnavailable):
        call(backend)


@pytest.mark.parametrize("read", [
    lambda store: turn_logs._live_tool_call_counts(store, ["t1"]),
    lambda store: turn_logs._turn_responses(store, [SimpleNamespace(id="t1")]),
], ids=["tool counts", "responses"])
def test_a_turn_never_lists_unreadable_work_as_none(read) -> None:
    with pytest.raises(StoreUnavailable):
        read(SimpleNamespace(engine=create_engine("sqlite://")))


@store_errors("read the things")
def _read_missing_table():
    with create_engine("sqlite://").connect() as conn:
        return conn.execute(text("SELECT * FROM missing")).fetchall()


def test_driver_error_becomes_a_message_the_caller_can_show() -> None:
    with pytest.raises(StoreUnavailable) as caught:
        _read_missing_table()
    assert str(caught.value) == "Couldn't read the things. Try again in a moment."
    assert client_error_text(caught.value, "context") == str(caught.value)
    assert internal_error(caught.value, "context").status_code == 503


def test_other_errors_keep_their_type() -> None:
    with pytest.raises(ValueError, match="bad id"), store_errors("read the things"):
        raise ValueError("bad id")


def test_routes_answer_503_not_an_empty_list() -> None:
    app = FastAPI()
    install_error_handlers(app)
    app.get("/things")(_read_missing_table)
    reply = TestClient(app).get("/things")
    assert reply.status_code == 503
    assert reply.json() == {"detail": "Couldn't read the things. Try again in a moment."}


def test_unreachable_media_storage_is_a_503_that_names_nothing() -> None:
    error = BlobBackendUnavailable("FS GET '/mnt/media/x' failed: disk full")

    def route():
        raise error

    app = FastAPI()
    install_error_handlers(app)
    app.get("/file")(route)
    reply = TestClient(app).get("/file")
    assert reply.status_code == 503
    assert reply.json() == {"detail": "Media storage backend unavailable; try again shortly"}
    caught = internal_error(error, "context")
    assert (caught.status_code, caught.detail) == (503, reply.json()["detail"])


def test_a_fallback_logs_once_per_outage(caplog) -> None:
    caplog.set_level(logging.INFO)
    for exc in (OSError("a"), OSError("b"), None, None, OSError("c")):
        note_fallback("the test setting", exc)
    note_fallback("the test setting", None)
    assert [r.levelname for r in caplog.records] == ["WARNING", "INFO", "WARNING", "INFO"]
    assert "OSError: a" in caplog.records[0].getMessage()


def _history(backend) -> HistoryManager:
    return HistoryManager(
        SimpleNamespace(console=SimpleNamespace(print=lambda *a, **k: None)),
        SimpleNamespace(HISTORY_FILE=""), db_backend=backend, bot_id="bot-a", user_id="user-a",
    )


@pytest.mark.parametrize("fork", [None, {"session_id": "parent", "at_message_id": "m"}])
def test_a_failed_thread_read_never_serves_another_conversation(fork) -> None:
    def down(**_kw):
        raise OSError("down")

    history = _history(SimpleNamespace(
        load_session_scoped=down, load_fork_scoped=down,
        get_messages=lambda **_kw: pytest.fail("read the continuous history instead"),
    ))
    with pytest.raises(StoreUnavailable):
        history.load_history(session_id="thread-1", fork_from=fork)
    assert history.messages == []


def test_active_session_lookup_raises_instead_of_not_found() -> None:
    manager = PostgreSQLShortTermManager.__new__(PostgreSQLShortTermManager)
    manager._backend = SimpleNamespace(engine=create_engine("sqlite://"))
    manager.bot_id, manager.user_id = "bot-a", "user-a"
    for read in (manager.get_active_session, lambda: manager.get_session("s")):
        with pytest.raises(StoreUnavailable):
            read()


def _bind(monkeypatch, failures: int):
    monkeypatch.setattr(bridge_reset.time, "sleep", lambda _s: None)
    calls = []

    def resolve(_llm, binding, _backend):
        calls.append(binding)
        if len(calls) <= failures:
            raise StoreUnavailable("down")
        return binding

    service = BridgeSessionResetMixin()
    service.BINDING_RETRY_DELAYS = (0.0, 0.0)
    service._route_task_session = lambda *_a: None
    service._is_card_wakeup = lambda _r: False
    service._resolve_thread_sdk_key = resolve
    llm = SimpleNamespace(bot=SimpleNamespace(agent_backend="claude-code"))
    return calls, lambda: service._bind_agent_thread(llm, SimpleNamespace(session_id="thread-1"))


def test_a_chosen_thread_is_retried(monkeypatch) -> None:
    calls, bind = _bind(monkeypatch, failures=2)
    assert bind() == {"thread_session_id": "thread-1", "explicit_thread": True}
    assert len(calls) == 3


def test_a_chosen_thread_that_stays_unreadable_ends_the_turn(monkeypatch) -> None:
    _, bind = _bind(monkeypatch, failures=99)
    with pytest.raises(StoreUnavailable):
        bind()
