"""TASK-5131: an open private chat's tool steps come back after a reload, from
app memory, to its own signed-in user, until the chat ends."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import inspect
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from llm_bawt.service.routes import turn_logs as routes
from llm_bawt.service.tool_event_coordinator import ToolEventCoordinator
from llm_bawt.sessions import persistence as sp
from llm_bawt.sessions import tool_call_store
from llm_bawt.sessions.private_tools import new_tool_engine
from llm_bawt.sessions.tool_call_store import ToolCallRecord

TURN, PROMPT = "turn-private", "prompt-1"
LONG = "hush " * 2_000


@pytest.fixture
def chat(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(sp, "_lookup_private", lambda sid: sid.startswith("priv"))
    monkeypatch.setattr(sp, "PRIVATE_HISTORY", sp.PrivateHistoryStore(clock=lambda: now[0]))
    monkeypatch.setattr("llm_bawt.sessions.private_streams.app_redis", lambda *_a: None)
    monkeypatch.setattr(tool_call_store, "_get_tool_blob_backend", lambda: pytest.fail("left app memory"))
    sp._private_cache.clear()
    sp._turn_sinks.clear()
    durable = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    source = new_tool_engine()
    SQLModel.metadata.create_all(
        durable, tables=[SQLModel.metadata.tables[name] for name in inspect(source).get_table_names()])
    row = SimpleNamespace(
        id=TURN, created_at=datetime.now(timezone.utc), request_id=None, path="/", stream=True, model=None,
        bot_id="bot", user_id="user", status="streaming", latency_ms=None, user_prompt=None, response_text=None,
        error_text=None, request_json=None, ended_at=None, trigger_message_id=PROMPT)
    store = SimpleNamespace(engine=durable, list_turns=lambda **_: ([row], 1), get_turn=lambda _id: row,
                            request_json_for=lambda _ids: {})
    monkeypatch.setattr(routes, "get_turn_log_store", lambda: store)
    monkeypatch.setattr(routes, "get_service", lambda: SimpleNamespace(config=None, _pending_question_store=None))
    monkeypatch.setattr(routes, "_turn_egress", lambda *_a: [])
    sp.bind_turn_for_session(TURN, "priv-1", "bot", "user")
    yield SimpleNamespace(row=row, durable=durable, now=now, tools=ToolEventCoordinator(durable))
    sp._private_cache.clear()
    sp._turn_sinks.clear()


def event(call, ts, **more):
    return {"turn_id": TURN, "bot_id": "bot", "user_id": "user", "call_id": call, "tool_use_id": f"use-{call}",
            "tool_name": "Bash", "ts": ts, **more}


def run_steps(tools):
    tools.response({"turn_id": TURN, "bot_id": "bot", "user_id": "user", "response_id": "r1", "first_seen_seq": 1})
    published = [tools.start(event("a", 1.0, arguments={"command": "first"}, text_offset=5, response_id="r1"))]
    tools.executing(event("a", 1.5))
    published.append(tools.end(event("a", 2.0, result=LONG)))
    tools.start(event("b", 3.0, tool_name="Task", text_offset=9))
    tools.worker({"_type": "subagent_started", "event": "subagent_started", "turn_id": TURN, "bot_id": "bot",
                  "user_id": "user", "task_id": "w1", "tool_use_id": "use-b", "ts": 3.1})
    tools.start(event("c", 3.5, parent_tool_use_id="use-b"))
    published.append(tools.end(event("c", 4.0, result="child")))
    return published


def listed(signed_in="user", ids=(PROMPT,)):
    return routes.get_tool_call_events(
        bot_id="bot", user_id="user", message_id=None, message_ids=list(ids) or None,
        after=None, before=None, since_hours=168, limit=200, signed_in=signed_in).events


def test_a_reload_gets_the_same_steps_back_in_order(chat):
    published = run_steps(chat.tools)
    [found] = listed()
    assert found.message_id == PROMPT
    assert [(c["call_id"], c["text_offset"], c["status"]) for c in found.tool_calls] == [
        ("a", 5, "completed"), ("b", 9, "pending"), ("c", None, "completed")]
    assert found.tool_calls[2]["parent_tool_use_id"] == "use-b"
    assert [r["response_id"] for r in found.responses] == ["r1"]
    assert len(found.workers) == 1
    # Live and reloaded cards show the same preview, and neither offers more.
    for card in (found.tool_calls[0], published[1]):
        assert card["result"] == LONG[:2_000]
        assert card["result_meta"]["total_chars"] == len(LONG)
        assert (card["result_meta"]["record_id"], card["result_meta"]["available"]) == (None, False)
    assert "record_id" not in published[0]
    running = routes.get_turn_log(TURN, signed_in="user")
    assert (running.tool_calls, running.responses, running.workers) == (
        found.tool_calls, found.responses, found.workers)


def test_nobody_else_gets_them_and_nothing_is_stored(chat):
    run_steps(chat.tools)
    assert listed(signed_in=None) == [] and listed(signed_in="someone-else") == []
    assert listed(ids=()) == []  # a general listing never has them
    assert routes.get_turn_log(TURN).tool_calls == []
    with chat.durable.connect() as conn:
        for name in inspect(chat.durable).get_table_names():
            assert conn.exec_driver_sql(f'SELECT count(*) FROM "{name}"').scalar() == 0, name


@pytest.mark.parametrize("ending", ["ended", "left", "idle"])
def test_they_go_when_the_chat_does(chat, ending):
    run_steps(chat.tools)
    assert listed()
    if ending == "ended":
        sp.PRIVATE_HISTORY.end("priv-1")
    elif ending == "left":
        sp.bind_turn_for_session("turn-2", "ordinary", "bot", "user")
    else:
        chat.now[0] = sp.PRIVATE_IDLE_SECONDS + 1
    assert listed() == [] and routes.get_turn_log(TURN, signed_in="user").tool_calls == []
    # A late step brings nothing back, and doesn't reach the database either.
    chat.tools.end(event("b", 9.0, result="late"))
    assert listed() == []
    with Session(chat.durable) as session:
        assert session.exec(select(ToolCallRecord)).all() == []


def test_an_ordinary_turn_is_untouched(chat):
    public = chat.tools.start({**event("a", 1.0), "turn_id": "ordinary-turn"})
    assert public["record_id"]
    with Session(chat.durable) as session:
        assert len(session.exec(select(ToolCallRecord)).all()) == 1


def test_an_approved_action_updates_the_held_card(chat):
    from llm_bawt.service.approval_continuations import _persist_terminal_ops_tool_result

    chat.tools.start(event("a", 1.0))
    _persist_terminal_ops_tool_result(
        SimpleNamespace(_turn_log_store=SimpleNamespace(engine=chat.durable)),
        SimpleNamespace(id="req-1", turn_id=TURN, tool_use_id="use-a", status="approved"),
        {"state": "succeeded", "terminal": True, "output_tail": "all done"})
    [found] = listed()
    assert found.tool_calls[0]["approval_request_id"] == "req-1"
    assert "all done" in found.tool_calls[0]["result"]


def test_an_open_chats_turn_is_never_forgotten_for_newer_ones(chat, monkeypatch):
    monkeypatch.setattr(sp, "_TURN_SINKS_SIZE", 3)
    chat.tools.start(event("a", 1.0))
    for n in range(10):  # each leaves that user's chat before it
        sp.bind_turn_for_session(f"newer-{n}", f"priv-newer-{n}", "bot", "someone-else")
    assert len(sp._turn_sinks) == 3
    chat.tools.end(event("a", 2.0, result=LONG))
    [found] = listed()
    assert found.tool_calls[0]["status"] == "completed"
    with Session(chat.durable) as session:
        assert session.exec(select(ToolCallRecord)).all() == []
