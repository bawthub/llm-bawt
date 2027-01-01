"""TASK-1907: selected native HTTP turns through real history and PG.

Only model output, prompt augmentation, media/events and turn-log instrumentation
are isolated. Admission, adapters, coordinators, prepare/finalize, HistoryManager,
MemoryClient, the owner check and partitioned writes are production.
Provisioning and pool bootstrap are warmed OUTSIDE the whole-request receipts.
"""
from __future__ import annotations

import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from sqlalchemy import text
from starlette.testclient import TestClient

from llm_bawt.bots import Bot, BotManager
from llm_bawt.service.core import ServiceLLMBawt
from tests.context_rows import context_rows
from tests.session_lifecycle_pg_fixtures import rig
from tests.support.message_rows import capture_sql
from tests.test_message_native_upsert_pg import history_runtime, owned_insert, real_storage
from tests.support.turn_service import _service
from tests.turn_ending_fake import install_fake_ending

__all__ = ["rig", "history_runtime", "real_storage"]
pytestmark = [
    pytest.mark.integration,
    pytest.mark.usefixtures("private_app_pg", "persisted_master_key"),
]


def _receipt(sql):
    return {"application": len(sql), "pings": len(sql.pool_ping_sql),
            "total": len(sql.all_statements),
            "read_bearing_owner_dml": sum(s.lstrip().startswith("INSERT") and "FROM sessions" in s for s in sql),
            "selects": sum(s.lstrip().upper().startswith("SELECT") for s in sql.all_statements),
            "statements": sql.all_statements}


def _record(record_property, scope, sql):
    record_property(scope, json.dumps(_receipt(sql)))


@pytest.fixture
def native_runtime(history_runtime, rig, monkeypatch):
    from llm_bawt.service import chat_streaming, dependencies
    from llm_bawt.service.routes import chat, sessions
    from llm_bawt.service.turn_stream_worker import TurnStreamWorker

    runtime = history_runtime
    # Like pool/schema bootstrap, lazy bot-profile loading is provisioning,
    # not part of the warmed request's history SQL budget.
    BotManager(rig.config).list_bots()
    model_calls, appends, reads, admissions, session_reads, dream_reads, hello_reads = [], [], [], [], [], [], []
    real_owned = sessions._owned_session_or_404
    measure_admission = [True]

    async def owned(*args, **kwargs):
        if not measure_admission[0]:
            return await real_owned(*args, **kwargs)
        with capture_sql(rig.engine) as sql:
            try:
                return await real_owned(*args, **kwargs)
            finally:
                admissions.append(sql)

    monkeypatch.setattr(sessions, "_owned_session_or_404", owned)
    llm = ServiceLLMBawt.__new__(ServiceLLMBawt)
    llm.bot_id, llm.user_id = rig.bot, rig.user
    llm.bot = Bot(slug=rig.bot, name="Snark", description="isolated native chat",
                  system_prompt="Fixture Snark", uses_tools=False)
    llm.history_manager = runtime.history
    llm.config = SimpleNamespace(SYSTEM_MESSAGE="Fixture Snark")
    llm.adapter, llm.tool_format = None, "none"
    llm.model_definition = {"type": "openai"}
    llm._get_generation_kwargs = lambda: {}
    # No memory retrieval/prompt-registry augmentation. Real preparation still
    # loads the explicit session and assembles the real history pool.
    llm._build_context_messages = lambda *_a, **_k: context_rows(runtime.history)

    def query(messages, **kwargs):
        model_calls.append(list(messages))
        return "native answer"

    def stream(messages, **kwargs):
        model_calls.append(list(messages))
        yield "native "
        yield "answer"

    llm.client = SimpleNamespace(model_definition=llm.model_definition,
        query=query, stream_raw=stream, get_token_usage=lambda: None)
    real_add, real_load = runtime.history.add_message, runtime.history.load_history
    real_current = runtime.history._current_session

    def current(*args, **kwargs):
        # TASK-3394/3395: context assembly reads the current session row to
        # size the /new seed. A measured scope of its own, not unscoped SQL.
        with capture_sql(rig.engine) as sql:
            result = real_current(*args, **kwargs)
        session_reads.append(sql)
        return result

    real_dreams = runtime.history._dreams

    def dreams():
        # TASK-4061: each assembly reads the bot's dreams, so one finished
        # between turns is in the next prompt.
        with capture_sql(rig.engine) as sql:
            result = real_dreams()
        dream_reads.append(sql)
        return result

    real_hello = runtime.history._first_hello_requests

    def hello(messages):
        # TASK-5043: each assembly asks which rows were BawtHub's own request
        # for the first hello, so a later turn doesn't carry one.
        with capture_sql(rig.engine) as sql:
            result = real_hello(messages)
        hello_reads.append(sql)
        return result

    def add(*args, **kwargs):
        with capture_sql(rig.engine) as sql:
            result = real_add(*args, **kwargs)
        appends.append((args[0], kwargs.get("session_id"), sql))
        return result

    def load(*args, **kwargs):
        with capture_sql(rig.engine) as sql:
            result = real_load(*args, **kwargs)
        reads.append(sql)
        return result

    monkeypatch.setattr(runtime.history, "add_message", add)
    monkeypatch.setattr(runtime.history, "load_history", load)
    monkeypatch.setattr(runtime.history, "_current_session", current)
    monkeypatch.setattr(runtime.history, "_dreams", dreams)
    monkeypatch.setattr(runtime.history, "_first_hello_requests", hello)
    service = _service(None, model_type="openai")
    service.config.DEFAULT_USER, service.config.DEFAULT_BOT = rig.user, rig.bot
    service.config.DEBUG_TURN_LOG = False
    service._get_llm_bawt.return_value = llm
    install_fake_ending(monkeypatch)
    monkeypatch.setattr(chat, "get_service", lambda: service)
    monkeypatch.setattr(dependencies, "_service", service)
    monkeypatch.setattr(chat_streaming, "prepare_stream_request_attachments",
                        AsyncMock(return_value=("hello selected", [], [], None)))
    monkeypatch.setattr(chat_streaming, "ToolEventCoordinator", Mock())
    monkeypatch.setattr(TurnStreamWorker, "_publish_unified", AsyncMock())
    monkeypatch.setattr("llm_bawt.entity_presentation.EntityPresentationResolver",
        lambda *_a: SimpleNamespace(resolve_many_safe=lambda refs: {
            (r.entity_type, r.entity_id): r.to_dict() for r in refs}))
    app = FastAPI()
    app.include_router(chat.router)
    with TestClient(app) as http:
        yield SimpleNamespace(http=http, service=service, llm=llm, memory=runtime,
                              appends=appends, reads=reads, admissions=admissions,
                              session_reads=session_reads, dream_reads=dream_reads,
                              hello_reads=hello_reads,
                              measure_admission=measure_admission, model_calls=model_calls)


def _body(rig, *, stream=False, **updates):
    return {"model": "fixture-native", "bot_id": rig.bot, "user": rig.user,
            "session_id": rig.session_id, "stream": stream, "augment_memory": False,
            "user_message_id": str(uuid.uuid4()), "assistant_message_id": str(uuid.uuid4()),
            "messages": [{"role": "user", "content": "hello selected"}], **updates}


def _assert_response(response, stream):
    assert response.status_code == 200, response.text
    if stream:
        frames = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        assert not any("error" in frame for frame in frames), frames
        assert "".join(frame["choices"][0]["delta"].get("content", "") for frame in frames) == "native answer"
        assert response.text.endswith("data: [DONE]\n\n")
    else:
        assert response.json()["choices"][0]["message"]["content"] == "native answer"


@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
@pytest.mark.parametrize("status", ["active", "archived"])
@pytest.mark.parametrize("title", [None, "settled title"], ids=["cold-title", "settled-title"])
def test_actual_http_selected_native_history_sql(native_runtime, real_storage, rig,
                                                record_property, stream, status, title):
    runtime = native_runtime
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE sessions SET status=:status, session_metadata=CAST(:meta AS jsonb) WHERE id=:sid"),
                     {"status": status, "meta": json.dumps({"title": title, "title_source": "user"} if title else {}),
                      "sid": rig.session_id})
    body = _body(rig, stream=stream)
    with capture_sql(rig.engine) as whole:
        response = runtime.http.post("/v1/chat/completions", json=body)
    _record(record_property, "whole_http_unfiltered", whole)
    _assert_response(response, stream)
    assert len(runtime.model_calls) == 1
    assert any(m.content == "test" for m in runtime.model_calls[0])  # real scoped read
    assert any(m.content == "hello selected" for m in runtime.model_calls[0])
    # The reply is written by the turn's ending, never by this client.
    assert [role for role, _, _ in runtime.appends] == ["user"]
    assert runtime.service._turn_log_store.ended[-1]["response_text"] == "native answer"
    assert len(runtime.reads) == 1 and runtime.reads[0]  # not an empty mock read
    _record(record_property, "context_history_reads", runtime.reads[0])
    assert len(runtime.admissions) == 1
    _record(record_property, "http_owned_row_admission", runtime.admissions[0])
    # Every statement belongs to an explicit scope; nothing in the whole
    # warmed HTTP receipt (including real pings) was filtered away.
    assert len(whole.all_statements) == sum(len(sql.all_statements) for sql in
        [*runtime.admissions, *runtime.reads, *runtime.session_reads, *runtime.dream_reads,
         *runtime.hello_reads, *(entry[2] for entry in runtime.appends)])
    # One assembly, one dreams query and one first-hello query (+ a ping each).
    assert [len(sql.all_statements) for sql in runtime.dream_reads] == [2], runtime.dream_reads
    assert [len(sql.all_statements) for sql in runtime.hello_reads] == [2], runtime.hello_reads
    _record(record_property, "first_hello_reads", runtime.hello_reads[0])
    _record(record_property, "dream_reads", runtime.dream_reads[0])
    assert runtime.session_reads  # the seed-sizing read really ran
    for sql in runtime.session_reads:
        _record(record_property, "current_session_reads", sql)
    session_total = sum(len(sql.all_statements) for sql in runtime.session_reads)
    for role, sid, sql in runtime.appends:
        assert sid == rig.session_id
        _record(record_property, role + "_append", sql)
        owned_insert(sql)  # one READ-bearing INSERT + its delegated ping
        assert "sessions.id =" in sql[0] and "sessions.bot_id =" in sql[0]
        assert "sessions.user_id =" in sql[0]
        assert "RETURNING" in sql[0] and "FOR UPDATE" not in sql[0]
    # Active: the pinned row is the active session (one read + ping). Archived:
    # the active read finds nothing, so the pinned row is read by id too.
    assert session_total == (2 if status == "active" else 4), runtime.session_reads
    assert _receipt(whole)["read_bearing_owner_dml"] == 1
    # Admission and context SELECTs remain in the WHOLE HTTP receipt; do not
    # sell the append optimization as a zero-SELECT whole request.
    assert any(s.lstrip().upper().startswith("SELECT") and s != "SELECT 1"
               for s in whole.all_statements)
    with rig.engine.connect() as conn:
        rows = conn.execute(text("SELECT id, role, content, session_id FROM messages "
                                 "WHERE bot_id=:bot ORDER BY timestamp"), {"bot": rig.bot}).mappings().all()
    assert {(r["id"], r["role"], r["content"], r["session_id"]) for r in rows} == {
        (rig.message_id, "user", "test", rig.session_id),
        (body["user_message_id"], "user", "hello selected", rig.session_id)}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure,code", [("missing", 404), ("foreign-bot", 404),
                                         ("foreign-user", 404), ("deleted", 410)])
def test_actual_http_admission_rejects_before_model_or_write(native_runtime, rig, failure, code, stream):
    body = _body(rig, stream=stream)
    if failure == "missing":
        body["session_id"] = str(uuid.uuid4())
    elif failure == "foreign-bot":
        body["bot_id"] = native_runtime.memory.other_bot
    elif failure == "foreign-user":
        body["user"] = "another-user"
    else:
        with rig.engine.begin() as conn:
            conn.execute(text("UPDATE sessions SET status='deleted' WHERE id=:sid"), {"sid": rig.session_id})
    with capture_sql(rig.engine) as sql:
        response = native_runtime.http.post("/v1/chat/completions", json=body)
    assert response.status_code == code, response.text
    assert response.json()["detail"] == ("Session deleted" if code == 410 else "Session not found")
    assert not native_runtime.model_calls and not native_runtime.appends
    assert not any(s.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE")) for s in sql), sql
    native_runtime.service._persist_turn_log.assert_not_called()


@pytest.mark.parametrize("stream", [False, True])
def test_concurrent_owners_each_write_their_own_session(
        native_runtime, rig, record_property, stream):
    from llm_bawt.memory.history import HistoryManager

    # Distinct (bot,user) cache keys use distinct actual ServiceLLMBawt and
    # MemoryClient instances, not the separate same-cache mutable-override concurrency contract.
    second_user, second_sid = "concurrent-owner", str(uuid.uuid4())
    with rig.engine.begin() as conn:
        conn.execute(text("INSERT INTO sessions (id,bot_id,user_id,status) "
                          "VALUES (:sid,:bot,:user,'archived')"),
                     {"sid": second_sid, "bot": rig.bot, "user": second_user})
    barrier = threading.Barrier(2)
    seen, instances = [], {}
    for user, sid in ((rig.user, rig.session_id), (second_user, second_sid)):
        memory = native_runtime.memory.client_for(user=user)
        history = HistoryManager(SimpleNamespace(),
            SimpleNamespace(HISTORY_FILE=None, SYSTEM_MESSAGE="Fixture Snark"),
            db_backend=memory.get_short_term_manager(), bot_id=rig.bot, user_id=user)
        llm = copy(native_runtime.llm)
        llm.user_id, llm.history_manager = user, history
        llm._build_context_messages = lambda *_a, history=history, **_k: context_rows(history)
        real_add = history.add_message

        def add(role, content, *, user=user, sid=sid, original=real_add, **kwargs):
            assert kwargs["session_id"] == sid
            barrier.wait(timeout=10)  # timing-ok: concurrent history write hang guard
            result = original(role, content, **kwargs)
            seen.append((role, user))
            return result

        history.add_message = add
        instances[user] = llm
    native_runtime.service._get_llm_bawt.side_effect = (
        lambda _model, _bot, user, _local: instances[user])
    bodies = [_body(rig, stream=stream),
              _body(rig, stream=stream, user=second_user, session_id=second_sid)]
    # capture_sql wraps the dialect ping hook; concurrent subcaptures must
    # not compete for that process-wide hook. The whole capture stays intact.
    native_runtime.measure_admission[0] = False
    # Constructed histories, partitions and initial
    # connections above are outside the concurrent whole-request receipt.
    with capture_sql(rig.engine) as sql, ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(native_runtime.http.post, "/v1/chat/completions", json=body)
                   for body in bodies]
        responses = [future.result(timeout=30) for future in futures]  # timing-ok: real HTTP workers hang guard
    _record(record_property, "concurrent_distinct_owners_whole_http", sql)
    for response in responses:
        _assert_response(response, stream)
    assert sorted(seen) == sorted(("user", user) for user in instances)
    with rig.engine.connect() as conn:
        actual = conn.execute(text("SELECT id,session_id FROM messages WHERE bot_id=:bot"),
                              {"bot": rig.bot}).all()
    actual = dict(actual)
    for body in bodies:
        assert actual[body["user_message_id"]] == body["session_id"]
