"""Hermetic AskUserQuestion live-window arbitration tests (TASK-1043)."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import Session as SqlSession, SQLModel, create_engine

from agent_bridge.events import AgentEventKind
from claude_code_bridge.tool_hooks import ClaudeToolHooksMixin
from claude_code_bridge.command_ops import ClaudeCommandMixin
from llm_bawt.prompts.synced_defaults import shipped_body
from llm_bawt.sessions.chat_pending_questions import PendingQuestion, PendingQuestionStore
from llm_bawt.service import steer_turn
from llm_bawt.service.routes import chat
from llm_bawt.service.session_lifecycle import left_questions
from tests.service_stub import ServiceStub
from tests.claude_bridge_parts import tool_approvals
from tests.setting_doubles import settings_reader


@pytest.fixture
def store():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine, tables=[PendingQuestion.__table__])
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE turn_logs (id TEXT PRIMARY KEY, history_session_id TEXT)")
        conn.exec_driver_sql("CREATE TABLE sessions (id TEXT PRIMARY KEY, status TEXT, session_metadata TEXT)")
    obj = PendingQuestionStore.__new__(PendingQuestionStore)
    obj.engine = engine
    return obj


def add(store, *, live=True, question_id="t1"):
    deadline = datetime.now(timezone.utc) + timedelta(seconds=30) if live else None
    store.upsert_awaiting(
        tool_use_id=question_id, bot_id="loopy", user_id="operator", turn_id="turn",
        session_key="loopy:operator", arguments={"questions": []},
        origin_harness="claude-code", live_deadline=deadline,
    )
    return deadline


class FakeBridge(ClaudeToolHooksMixin, ClaudeCommandMixin):
    _backend_name = "claude-code"
    _app_api_url = "http://app"

    def __init__(self, store):
        self.store = store
        self._pending_question_futures = {}
        self.approvals = tool_approvals(publish_event=self._publish_event)
        self.events = []

    def _publish_event(self, request_id, session_key, seq, **kwargs):
        self.events.append(kwargs)
        deadline = kwargs.get("extra_raw", {}).get("live_deadline") if kwargs.get("extra_raw") else None
        self.store.upsert_awaiting(
            tool_use_id=kwargs["tool_use_id"], bot_id="loopy", user_id="operator",
            turn_id="turn", session_key=session_key, arguments=kwargs["tool_arguments"],
            origin_harness="claude-code",
            live_deadline=datetime.fromisoformat(deadline) if deadline else None,
        )


class FakeRedis:
    def __init__(self):
        self.acks = []
        self.events = []

    async def xack(self, *args):
        self.acks.append(args)

    async def xadd(self, *args, **kwargs):
        self.events.append((args, kwargs))


@pytest.fixture
def app(monkeypatch, store):
    from agent_bridge.subscriber import RedisSubscriber
    redis = FakeRedis()
    subscriber = RedisSubscriber.__new__(RedisSubscriber)
    subscriber._redis = redis

    async def send_tool_result(session_key, question_id, result, **kwargs):
        subscriber.sent.append((session_key, question_id, result))
        subscriber.private = kwargs.get("private")
        if subscriber.bridge:
            fields = {"session_key": session_key, "tool_use_id": question_id,
                      "result": result, "backend": "claude-code"}
            if kwargs.get("answers"):
                fields["answers_json"] = json.dumps(kwargs["answers"])
            await subscriber.bridge._handle_tool_result(fields, "cmd", redis)

    subscriber.sent = []
    subscriber.bridge = None
    subscriber.send_tool_result = send_tool_result
    monkeypatch.setattr(chat, "get_service", lambda: ServiceStub(_pending_question_store=store))
    monkeypatch.setattr(
        "llm_bawt.agent_backends.agent_bridge.get_agent_subscriber",
        lambda: subscriber,
    )
    # The store here is SQLite with no turn log to look the session up in.
    monkeypatch.setattr("llm_bawt.sessions.private_prompts.turn_is_private",
                        lambda engine, turn_id: turn_id == "private-turn")
    return subscriber


@pytest.mark.parametrize("private", [True, False])
def test_an_answer_says_whether_its_conversation_is_private(store, app, private):
    add(store)
    with SqlSession(store.engine) as session:
        session.get(PendingQuestion, "t1").turn_id = "private-turn" if private else "turn"
        session.commit()
    asyncio.run(chat.answer_question("t1", chat.QuestionAnswerRequest(
        bot_id="loopy", user_id="operator", result="yes")))
    assert app.sent and app.private is private


def test_question_answered_preserves_exact_payload(store, app, monkeypatch):
    monkeypatch.setattr(chat.time, "time", lambda: 123.5)
    add(store, live=False)
    result = asyncio.run(chat.answer_question("t1", chat.QuestionAnswerRequest(
        bot_id="loopy", user_id="operator", result="café 雪")))
    assert result.ok
    assert app._redis.events == [(
        ("events:loopy:operator", {"payload":
            '{"_type": "question_answered", "bot_id": "loopy", "user_id": "operator", '
            '"question_id": "t1", "turn_id": "turn", "answer": "café 雪", "ts": 123.5}'}),
        {"maxlen": 5000, "approximate": True},
    )]


def test_question_publish_failure_does_not_fail_the_answer(store, app, monkeypatch):
    from unittest.mock import AsyncMock
    add(store, live=False)
    app._redis.xadd = AsyncMock(side_effect=ConnectionError("offline"))
    response = asyncio.run(chat.answer_question("t1", chat.QuestionAnswerRequest(
        bot_id="loopy", user_id="operator", result="Yes")))
    assert response.ok
    assert store.get("t1").status == "answered"


def test_setting_resolves_each_turn_and_zero_survives_payload(monkeypatch):
    from llm_bawt.clients.agent_backend_client import AgentBackendClient
    from llm_bawt.models.message import Message
    from llm_bawt.setting_definitions import SETTING_DEFINITIONS
    from agent_bridge.chat_command import ChatSendCommand
    from agent_bridge.command_publisher import CommandPublisherMixin

    definition = SETTING_DEFINITIONS["question_answer_wait_seconds"]
    assert definition.default == 60 and definition.applies_to == ()
    values = iter((0, 13, 4, 9))
    monkeypatch.setattr(
        "llm_bawt.runtime_settings.RuntimeSettingsResolver.resolve",
        lambda self, key: next(values) if key == "question_answer_wait_seconds" else settings_reader()(key),
    )
    configs = []

    class Backend:
        def stream_raw(self, prompt, config, **kwargs):
            configs.append(dict(config))
            yield "ok"

        async def chat_full(self, prompt, config):
            configs.append(dict(config))
            return SimpleNamespace(text="ok")

    client = AgentBackendClient.__new__(AgentBackendClient)
    client._backend_name = "claude-code"
    client._bot_config = {"bot_id": "loopy"}
    client._backend = Backend()
    client.config = SimpleNamespace()
    for _ in range(2):
        assert list(client.stream_raw([Message(role="user", content="hello")])) == ["ok"]
    assert [c["question_answer_wait_seconds"] for c in configs] == [0, 13]
    for _ in range(2):
        assert asyncio.run(client._chat_full("hello")).text == "ok"
    assert [c["question_answer_wait_seconds"] for c in configs] == [0, 13, 4, 9]
    assert "question_answer_wait_seconds" not in client._bot_config

    class Redis:
        async def xadd(self, stream, fields, **kwargs):
            assert fields["question_answer_wait_seconds"] == "0"
            request = ChatSendCommand.from_fields(fields)
            assert request.question_answer_wait_seconds == 0
            return "id"

    publisher = CommandPublisherMixin()
    publisher._pub_redis = Redis()
    asyncio.run(publisher.send_command("loopy:operator", "hello", "req", question_answer_wait_seconds=0))


def test_wait_zero_is_original_deferral(store):
    bridge = FakeBridge(store)
    cb = bridge._make_can_use_tool(request_id="r", session_key="loopy:operator", seq_holder=[0], question_answer_wait_seconds=0)
    result = asyncio.run(cb("AskUserQuestion", {"questions": []}, SimpleNamespace(tool_use_id="t1")))
    assert result.message == shipped_body("bridge.question_deferred")
    assert bridge.events[0]["kind"] == AgentEventKind.AWAIT_TOOL_RESULT
    assert bridge.events[0]["extra_raw"] is None
    assert store.get("t1").status == "awaiting"
    assert not bridge._pending_question_futures


SHIP_INPUT = {"questions": [
    {"question": "Ship it?", "header": "Ship", "multiSelect": False,
     "options": [{"label": "Yes", "description": ""}, {"label": "No", "description": ""}]},
    {"question": "Which envs?", "header": "Envs", "multiSelect": True,
     "options": [{"label": "dev", "description": ""}, {"label": "prod", "description": ""}]},
]}


def test_live_answer_allows_tool_with_native_answers(store, app):
    """A real answer is a normal tool result (allow + answers), never an error."""
    from claude_agent_sdk.types import PermissionResultAllow
    bridge = app.bridge = FakeBridge(store)

    async def scenario():
        cb = bridge._make_can_use_tool(request_id="r", session_key="loopy:operator", seq_holder=[0], question_answer_wait_seconds=5)
        pending = asyncio.create_task(cb("AskUserQuestion", SHIP_INPUT, SimpleNamespace(tool_use_id="t1")))
        await asyncio.sleep(0)
        response = await chat.answer_question("t1", chat.QuestionAnswerRequest(
            bot_id="loopy",
            user_id="operator",
            responses=[
                chat.QuestionResponseItem(question_id="Ship", selected=["Yes"]),
                chat.QuestionResponseItem(question_id="Envs", selected=["dev", "prod"], other="staging"),
            ],
        ))
        assert response.live is True
        result = await pending
        assert isinstance(result, PermissionResultAllow)
        assert result.updated_input["questions"] == SHIP_INPUT["questions"]
        assert result.updated_input["answers"] == {
            "Ship it?": "Yes", "Which envs?": "dev, prod, staging",
        }
        assert not bridge._pending_question_futures
    asyncio.run(scenario())


def test_tool_answers_mapping_fallbacks(store):
    store.upsert_awaiting(
        tool_use_id="m1", bot_id="loopy", user_id="operator", turn_id="turn",
        session_key="loopy:operator", arguments=SHIP_INPUT, origin_harness="claude-code",
    )
    # Positional fallback when question_id matches neither header nor text.
    assert store.claim_deferred_answer("m1", "x", [
        {"question_id": "?", "selected": ["No"]}, {"question_id": "?", "selected": []},
    ])
    assert store.tool_answers(store.get("m1")) == {"Ship it?": "No"}
    # Pre-formatted answer with no structure maps onto the first question.
    store.upsert_awaiting(
        tool_use_id="m2", bot_id="loopy", user_id="operator", turn_id="turn",
        session_key="loopy:operator", arguments=SHIP_INPUT, origin_harness="claude-code",
    )
    assert store.claim_deferred_answer("m2", "just ship dev", None)
    assert store.tool_answers(store.get("m2")) == {"Ship it?": "just ship dev"}


def test_live_answer_is_same_tool_result(store, app):
    bridge = app.bridge = FakeBridge(store)

    async def scenario():
        cb = bridge._make_can_use_tool(request_id="r", session_key="loopy:operator", seq_holder=[0], question_answer_wait_seconds=5)
        pending = asyncio.create_task(cb("AskUserQuestion", {"questions": []}, SimpleNamespace(tool_use_id="t1")))
        await asyncio.sleep(0)
        assert store.get("t1").status == "awaiting_live"
        assert bridge.events[0]["extra_raw"]["live_deadline"]
        response = await chat.answer_question("t1", chat.QuestionAnswerRequest(bot_id="loopy", user_id="operator", result="Yes"))
        assert response.live is True
        assert response.continuation_prompt == ""
        assert (await pending).message == "Yes"
        assert app.sent == [("loopy:operator", "t1", "Yes")]
        assert store.get("t1").status == "answered"
        duplicate = await chat.answer_question("t1", chat.QuestionAnswerRequest(bot_id="loopy", user_id="operator", result="Yes"))
        assert duplicate.already_answered and not duplicate.continuation_prompt
        assert len(app.sent) == 1
        assert not bridge._pending_question_futures

    asyncio.run(scenario())


def test_timeout_claim_wins_answer_race(store, app, monkeypatch):
    bridge = FakeBridge(store)

    class Response:
        def raise_for_status(self): pass
        def json(self): return {"expired": store.expire_live("t1"), "answer": None}

    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, *args, **kwargs): return Response()

    monkeypatch.setattr("claude_code_bridge.tool_hooks.httpx.AsyncClient", Client)

    async def scenario():
        cb = bridge._make_can_use_tool(request_id="r", session_key="loopy:operator", seq_holder=[0], question_answer_wait_seconds=0.01)
        result = await cb("AskUserQuestion", {"questions": []}, SimpleNamespace(tool_use_id="t1"))
        assert result.message == shipped_body("bridge.question_deferred")
        assert store.get("t1").status == "awaiting"
        response = await chat.answer_question("t1", chat.QuestionAnswerRequest(bot_id="loopy", user_id="operator", result="Too late"))
        assert response.live is False
        assert response.continuation_prompt == "Too late"
        duplicate = await chat.answer_question("t1", chat.QuestionAnswerRequest(bot_id="loopy", user_id="operator", result="Too late"))
        assert duplicate.already_answered and not duplicate.continuation_prompt
        assert not app.sent

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["post", "http_status", "bad_json"])
def test_timeout_arbitration_failure_defers_without_raising(store, monkeypatch, failure):
    bridge = FakeBridge(store)

    class Response:
        def raise_for_status(self):
            if failure == "http_status":
                raise RuntimeError("missing question row (404)")

        def json(self):
            if failure == "bad_json":
                raise ValueError("invalid response")
            return {"expired": True}

    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, *args, **kwargs):
            if failure == "post":
                raise ConnectionError("app restarting")
            return Response()

    monkeypatch.setattr("claude_code_bridge.tool_hooks.httpx.AsyncClient", Client)

    async def scenario():
        cb = bridge._make_can_use_tool(request_id="r", session_key="loopy:operator", seq_holder=[0], question_answer_wait_seconds=0.01)
        result = await cb("AskUserQuestion", {"questions": []}, SimpleNamespace(tool_use_id="t1"))
        assert result.message == shipped_body("bridge.question_deferred")
        assert not bridge._pending_question_futures

    asyncio.run(scenario())


def test_timeout_failure_preserves_answer_already_in_future(store, monkeypatch):
    bridge = FakeBridge(store)

    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, *args, **kwargs):
            bridge._pending_question_futures["t1"][1].set_result("answer already delivered")
            raise ConnectionError("app restarting")

    monkeypatch.setattr("claude_code_bridge.tool_hooks.httpx.AsyncClient", Client)

    async def scenario():
        cb = bridge._make_can_use_tool(request_id="r", session_key="loopy:operator", seq_holder=[0], question_answer_wait_seconds=0.01)
        result = await cb("AskUserQuestion", {"questions": []}, SimpleNamespace(tool_use_id="t1"))
        assert result.message == "answer already delivered"
        assert not bridge._pending_question_futures

    asyncio.run(scenario())


def test_unexpected_timeout_status_does_not_hang(store, monkeypatch):
    bridge = FakeBridge(store)

    class Response:
        def raise_for_status(self): pass
        def json(self): return {"expired": False, "answer": None, "dismissed": False}

    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, *args, **kwargs): return Response()

    monkeypatch.setattr("claude_code_bridge.tool_hooks.httpx.AsyncClient", Client)

    async def scenario():
        cb = bridge._make_can_use_tool(request_id="r", session_key="loopy:operator", seq_holder=[0], question_answer_wait_seconds=0.01)
        result = await asyncio.wait_for(
            cb("AskUserQuestion", {"questions": []}, SimpleNamespace(tool_use_id="t1")),
            timeout=1,
        )
        assert result.message == shipped_body("bridge.question_deferred")
        assert not bridge._pending_question_futures

    asyncio.run(scenario())


def test_answer_claim_wins_bridge_timeout_without_redis_delivery(store, monkeypatch):
    bridge = FakeBridge(store)

    class Response:
        def raise_for_status(self): pass
        def json(self):
            assert not store.expire_live("t1")
            return {"expired": False, "answers": store.tool_answers(store.get("t1"))}

    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, *args, **kwargs): return Response()

    monkeypatch.setattr("claude_code_bridge.tool_hooks.httpx.AsyncClient", Client)

    async def scenario():
        # The bridge's live wait times out only after the answer claim, so the
        # claim never races a wall-clock deadline (a 10ms one lapsed under load).
        waiting, claimed = asyncio.Event(), asyncio.Event()

        async def timeout_after_claim(awaitable, timeout):
            assert timeout == 30
            waiting.set()
            await claimed.wait()
            awaitable.cancel()
            raise asyncio.TimeoutError

        monkeypatch.setattr(
            "claude_code_bridge.tool_hooks.asyncio",
            SimpleNamespace(**{**vars(asyncio), "wait_for": timeout_after_claim}),
        )
        cb = bridge._make_can_use_tool(request_id="r", session_key="loopy:operator", seq_holder=[0], question_answer_wait_seconds=30)
        pending = asyncio.create_task(cb("AskUserQuestion", SHIP_INPUT, SimpleNamespace(tool_use_id="t1")))
        # Failure-only bound: a bridge that never reaches its live wait fails, not hangs.
        await asyncio.wait_for(waiting.wait(), 10)
        assert store.get("t1").status == "awaiting_live"
        assert not bridge._pending_question_futures["t1"][1].done()
        assert store.claim_live_answer("t1", "Ship: Yes", [{"question_id": "Ship", "selected": ["Yes"]}])
        claimed.set()
        assert (await pending).updated_input["answers"] == {"Ship it?": "Yes"}
        assert not bridge._pending_question_futures

    asyncio.run(scenario())


def test_delivery_mode_remains_distinguishable_at_turn_finalize(store):
    add(store, question_id="live")
    assert store.claim_live_answer("live", "yes", None)
    assert store.get("live").live_deadline is not None
    add(store, question_id="deferred")
    assert store.expire_live("deferred")
    assert store.claim_deferred_answer("deferred", "yes", None)
    assert store.get("deferred").live_deadline is None


def test_answer_claim_wins_timeout_race(store):
    add(store)
    assert store.claim_live_answer("t1", "winner", None)
    assert not store.expire_live("t1")
    assert store.get("t1").answer == "winner"


def test_timeout_endpoint_and_hydration_include_deadline(store, app):
    deadline = add(store)
    hydrated = chat.list_pending_questions(bot_id="loopy", user_id="operator")
    assert hydrated.data[0].status == "awaiting_live"
    assert hydrated.data[0].live_deadline == deadline.isoformat()
    first = chat.timeout_question("t1", chat.QuestionTimeoutRequest(session_key="loopy:operator"))
    assert first["expired"] is True
    assert store.get("t1").status == "awaiting"
    second = chat.timeout_question("t1", chat.QuestionTimeoutRequest(session_key="loopy:operator"))
    assert second["expired"] is True
    assert not second["answers"] and not second["message"]


def test_expired_deadline_cannot_claim_live(store, app):
    add(store)
    from sqlmodel import Session
    with Session(store.engine) as session:
        row = session.get(PendingQuestion, "t1")
        row.live_deadline = datetime.now(timezone.utc) - timedelta(seconds=1)
        session.add(row)
        session.commit()
    assert not store.claim_live_answer("t1", "late", None)
    answer = asyncio.run(chat.answer_question("t1", chat.QuestionAnswerRequest(bot_id="loopy", user_id="operator", result="late")))
    assert not answer.live
    assert answer.continuation_prompt == "late"
    assert not app.sent


def test_abort_cancels_future_and_expires_the_question(store, app):
    bridge = FakeBridge(store)

    async def scenario():
        cb = bridge._make_can_use_tool(request_id="r", session_key="loopy:operator", seq_holder=[0], question_answer_wait_seconds=5)
        pending = asyncio.create_task(cb("AskUserQuestion", {"questions": []}, SimpleNamespace(tool_use_id="t1")))
        await asyncio.sleep(0)
        assert store.abandon_for_turn("turn") == ["t1"]
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert not bridge._pending_question_futures
        # TASK-3190: the stopped turn's form is expired, not answerable.
        with pytest.raises(chat.HTTPException) as err:
            await chat.answer_question("t1", chat.QuestionAnswerRequest(bot_id="loopy", user_id="operator", result="Later"))
        assert err.value.status_code == 409
        assert not app.sent

    asyncio.run(scenario())


def test_dismiss_delivery_failure_is_recovered_by_timeout(store, app):
    add(store)

    async def broken_delivery(*args, **kwargs):
        raise ConnectionError("Redis delivery failed")

    app.send_tool_result = broken_delivery
    response = asyncio.run(chat.answer_question(
        "t1", chat.QuestionAnswerRequest(bot_id="loopy", user_id="operator", dismiss=True),
    ))
    assert response.live
    timeout = chat.timeout_question(
        "t1", chat.QuestionTimeoutRequest(session_key="loopy:operator"),
    )
    assert timeout["dismissed"]
    assert timeout["message"] == "[Question dismissed by user.]"
    assert timeout["answers"] is None


def test_live_dismiss_resolves_future(store, app):
    bridge = app.bridge = FakeBridge(store)

    async def scenario():
        cb = bridge._make_can_use_tool(request_id="r", session_key="loopy:operator", seq_holder=[0], question_answer_wait_seconds=5)
        pending = asyncio.create_task(cb("AskUserQuestion", {"questions": []}, SimpleNamespace(tool_use_id="t1")))
        await asyncio.sleep(0)
        response = await chat.answer_question("t1", chat.QuestionAnswerRequest(bot_id="loopy", user_id="operator", dismiss=True))
        assert response.live
        assert (await pending).message == "[Question dismissed by user.]"
        assert store.get("t1").status == "skipped"
        assert not bridge._pending_question_futures

    asyncio.run(scenario())


def _with_turn(monkeypatch, store, turn):
    monkeypatch.setattr(chat, "get_service", lambda: ServiceStub(
        _pending_question_store=store,
        _turn_log_store=SimpleNamespace(get_turn=lambda _tid: turn),
    ))


def test_answer_to_a_dead_turn_says_expired(store, app, monkeypatch):
    """TASK-3190: a restart/Stop ended the asking turn: refuse, don't eat it."""
    add(store, live=True)
    _with_turn(monkeypatch, store, SimpleNamespace(
        ended_at=datetime.now(timezone.utc), status="ok", end_reason="aborted"))
    with pytest.raises(chat.HTTPException) as err:
        asyncio.run(chat.answer_question("t1", chat.QuestionAnswerRequest(
            bot_id="loopy", user_id="operator", result="Yes")))
    assert err.value.status_code == 409
    assert app.sent == []
    assert store.get("t1").status == "abandoned"
    assert chat.list_pending_questions(bot_id="loopy", user_id="operator").data == []


def test_parked_question_stays_answerable_after_its_turn(store, app, monkeypatch):
    add(store, live=False)
    _with_turn(monkeypatch, store, SimpleNamespace(
        ended_at=datetime.now(timezone.utc), status="ok", end_reason="question"))
    response = asyncio.run(chat.answer_question("t1", chat.QuestionAnswerRequest(
        bot_id="loopy", user_id="operator", result="Yes")))
    assert response.continuation_prompt == "Yes"


def test_hydration_hides_questions_of_dead_turns(store, monkeypatch):
    add(store, live=False)
    _with_turn(monkeypatch, store, SimpleNamespace(ended_at=None, status="error", end_reason="error"))
    assert chat.list_pending_questions(bot_id="loopy", user_id="operator").data == []
    assert store.get("t1").status == "abandoned"


def test_resolved_hydration_returns_dead_live_question_as_abandoned(store, monkeypatch):
    """Review cmxm96on: the chat mounts with include_resolved=true."""
    add(store, live=True)
    _with_turn(monkeypatch, store, SimpleNamespace(
        ended_at=datetime.now(timezone.utc), status="ok", end_reason="aborted"))
    rows = chat.list_pending_questions(bot_id="loopy", user_id="operator", include_resolved=True).data
    assert [(r.tool_use_id, r.status) for r in rows] == [("t1", "abandoned")]


def test_reask_supersedes_older_open_question_for_bot(store):
    """TASK-3190: a re-ask after a cut-off turn leaves only one open form."""
    add(store, live=False, question_id="old")
    store.upsert_awaiting(
        tool_use_id="new", bot_id="loopy", user_id="operator", turn_id="turn2",
        arguments={"questions": []},
    )
    assert store.supersede_awaiting_for_scope("loopy", "operator", keep="new") == ["old"]
    assert store.get("old").status == "superseded"
    assert [r.tool_use_id for r in store.list_awaiting(bot_id="loopy", user_id="operator")] == ["new"]


def test_supersede_never_overwrites_a_committed_answer(store):
    """Review cmxm8ulj: the status predicate rides the UPDATE."""
    add(store, live=False, question_id="old")
    assert store.claim_deferred_answer("old", "Yes", None)
    assert store.supersede_awaiting_for_scope("loopy", "operator", keep="new") == []
    assert store.get("old").status == "answered"


def test_abort_abandons_open_questions_for_turn(store):
    """TASK-3190: a stopped turn's form expires, live or deferred."""
    add(store, live=True, question_id="live")
    add(store, live=False, question_id="deferred")
    assert sorted(store.abandon_for_turn("turn")) == ["deferred", "live"]
    assert store.list_awaiting(bot_id="loopy", user_id="operator") == []
    assert not store.claim_deferred_answer("deferred", "Yes", None)


def _add_form(store, question_id, questions):
    store.upsert_awaiting(tool_use_id=question_id, bot_id="loopy", user_id="operator", turn_id="turn",
                          session_key="loopy:operator", arguments={"questions": questions},
                          origin_harness="claude-code", live_deadline=None)


SHIP_FORM = [{"question": "Ship it now?", "header": "Ship", "options": [{"label": "Yes"}, {"label": "No"}]}]


def test_a_spoken_option_answers_the_open_question(store, app):
    """TASK-3268: one matcher for chat and calls, on the server."""
    _add_form(store, "t1", SHIP_FORM)
    miss = asyncio.run(chat.answer_spoken(chat.SpokenAnswerRequest(
        bot_id="loopy", user_id="operator", text="what about the tests?", question_id="t1")))
    assert not miss.answered and store.get("t1").status != "answered"
    hit = asyncio.run(chat.answer_spoken(chat.SpokenAnswerRequest(
        bot_id="loopy", user_id="operator", text="the second one", question_id="t1")))
    assert hit.answered and hit.label == "No" and hit.result.ok
    assert store.get("t1").status == "answered"
    assert json.loads(store.get("t1").answer_json) == [{"question_id": "Ship", "selected": ["No"], "other": None}]


def test_a_multi_question_form_says_it_needs_a_tap(store, app):
    _add_form(store, "t2", SHIP_FORM * 2)
    out = asyncio.run(chat.answer_spoken(chat.SpokenAnswerRequest(bot_id="loopy", user_id="operator", text="yes", question_id="t2")))
    assert not out.answered and out.needs_tap


def test_a_spoken_answer_only_applies_to_the_presented_form(store, app):
    """Codex r1: another open form offering the same option is never answered."""
    _add_form(store, "a", SHIP_FORM)
    _add_form(store, "b", SHIP_FORM)
    asyncio.run(chat.answer_question("a", chat.QuestionAnswerRequest(
        bot_id="loopy", user_id="operator",
        responses=[chat.QuestionResponseItem(question_id="Ship", selected=["No"])])))
    out = asyncio.run(chat.answer_spoken(chat.SpokenAnswerRequest(
        bot_id="loopy", user_id="operator", text="yes", question_id="a")))
    assert not out.answered and store.get("b").status != "answered"


def test_losing_to_a_tap_reports_the_race_not_the_spoken_label(store, app, monkeypatch):
    _add_form(store, "r", SHIP_FORM)
    real = chat.answer_question

    async def tap_first(question_id, request):
        await real(question_id, chat.QuestionAnswerRequest(
            bot_id="loopy", user_id="operator",
            responses=[chat.QuestionResponseItem(question_id="Ship", selected=["No"])]))
        return await real(question_id, request)

    monkeypatch.setattr(chat, "answer_question", tap_first)
    out = asyncio.run(chat.answer_spoken(chat.SpokenAnswerRequest(
        bot_id="loopy", user_id="operator", text="yes", question_id="r")))
    assert out.answered and out.already_answered and out.label is None


def test_user_message_releases_live_question_form(store, app):
    """TASK-3516: a new user message dismisses a held form so it can arrive."""
    bridge = app.bridge = FakeBridge(store)

    async def scenario():
        cb = bridge._make_can_use_tool(request_id="r", session_key="loopy:operator", seq_holder=[0], question_answer_wait_seconds=5)
        pending = asyncio.create_task(cb("AskUserQuestion", {"questions": []}, SimpleNamespace(tool_use_id="t1")))
        await asyncio.sleep(0)
        service = ServiceStub(_pending_question_store=store)
        assert await steer_turn._dismiss_live_question_for_message(service, "turn", "loopy", "operator")
        assert (await pending).message == shipped_body("chat.question_superseded")
        assert store.get("t1").status == "skipped"
        assert '"question_answered"' in app._redis.events[-1][0][1]["payload"]
        # Already released: a second message leaves it alone.
        assert not await steer_turn._dismiss_live_question_for_message(service, "turn", "loopy", "operator")

    asyncio.run(scenario())


def test_user_message_leaves_deferred_question_alone(store, app):
    add(store, live=False)
    service = ServiceStub(_pending_question_store=store)
    assert not asyncio.run(steer_turn._dismiss_live_question_for_message(service, "turn", "loopy", "operator"))
    assert store.get("t1").status == "awaiting"
    assert app.sent == []


# TASK-4464: a new chat drops the old chat's unanswered question.

def _put_in_chat(store, status="active", **meta):
    with store.engine.begin() as conn:
        conn.exec_driver_sql("INSERT INTO turn_logs VALUES ('turn', 'chat')")
        conn.exec_driver_sql("INSERT INTO sessions VALUES ('chat', ?, ?)", (status, json.dumps(meta)))


@pytest.mark.parametrize("chat", [
    {},
    {"status": "archived", "reset_successor_id": "next"},  # an automatic reset came in between
    {"status": "archived", "side_ended_at": "2026-01-01T00:00:00+00:00"},
])
def test_new_chat_drops_the_old_chats_question(store, app, chat):
    add(store, live=False)
    _put_in_chat(store, **chat)
    asyncio.run(left_questions.drop_questions_for_new_chat(
        ServiceStub(_pending_question_store=store), "loopy", "operator"))
    assert store.get("t1").status == "unanswered"
    assert store.list_awaiting(bot_id="loopy", user_id="operator") == []
    assert app.sent == []  # no turn is held on it
    closed = json.loads(app._redis.events[-1][0][1]["payload"])
    assert (closed["_type"], closed["tool_use_id"], closed["status"]) == ("tool_await_resolved", "t1", "unanswered")
    assert not store.claim_deferred_answer("t1", "Yes", None)


def test_new_chat_leaves_another_threads_question(store):
    add(store, live=False)
    _put_in_chat(store, "archived")
    assert store.close_left("loopy", "operator") == []
    assert store.get("t1").status == "awaiting"


def test_new_chat_releases_the_turn_held_on_a_question(store, app):
    bridge = app.bridge = FakeBridge(store)
    _put_in_chat(store)

    async def scenario():
        cb = bridge._make_can_use_tool(request_id="r", session_key="loopy:operator", seq_holder=[0], question_answer_wait_seconds=5)
        pending = asyncio.create_task(cb("AskUserQuestion", {"questions": []}, SimpleNamespace(tool_use_id="t1")))
        await asyncio.sleep(0)
        await left_questions.drop_questions_for_new_chat(
            ServiceStub(_pending_question_store=store), "loopy", "operator")
        assert (await pending).message == shipped_body("chat.question_left")
        assert store.get("t1").status == "unanswered"

    asyncio.run(scenario())
