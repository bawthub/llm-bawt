"""Real PG partitions + complete production history-write SQL receipts.

No fake add_message/rotation/storage implementation: only inference
and unrelated turn-log/event infrastructure are isolated. Schema provisioning is
explicitly warmed before measuring normal writes, not silently filtered out.
"""
from __future__ import annotations

import asyncio
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from llm_bawt.memory.message_store import SessionOwnerDenied
from llm_bawt.memory.session_reset_lineage import SessionResetLineage
from llm_bawt.models.message import Message
from llm_bawt.service.schemas import ChatMessage
from tests.session_lifecycle_pg_fixtures import rig
from tests.support.message_rows import (
    FALSY_METADATA, INVALID_METADATA, OBJECT_METADATA, capture_sql, check_metadata_contract,
    check_retry_contract, one_upsert, row,
)
from tests.support.turn_service import _claimed, _isolate, _request, _service

__all__ = ["rig", "_isolate"]
pytestmark = [
    pytest.mark.integration,
    pytest.mark.usefixtures("private_app_pg", "persisted_master_key"),
]


@pytest.fixture
def real_storage(rig, monkeypatch):
    from llm_bawt.mcp_server import storage as storage_module

    storage = storage_module.MemoryStorage(rig.config)
    backend = storage.get_backend(rig.bot, provision_schema=True)
    manager = storage.get_short_term_manager(rig.bot, provision_schema=True)
    assert storage.engine is backend.engine is manager._backend.engine is rig.engine
    assert storage.engine.pool._pre_ping is True
    # Fill the pool: a turn uses several threads, and a connection opened during
    # a measured write skips the pre-ping that the receipts count.
    with ExitStack() as warmed:
        for _ in range(storage.engine.pool.size()):
            warmed.enter_context(storage.engine.connect())
    monkeypatch.setattr(storage_module, "_storage", storage)
    return storage


@pytest.mark.parametrize("stored_role", ["user", "assistant", "system", "summary"])
def test_partition_retry_contract(real_storage, rig, stored_role):
    check_retry_contract(real_storage.get_backend(rig.bot)._message_rows, stored_role, rig.session_id)


@pytest.mark.parametrize("metadata", FALSY_METADATA + INVALID_METADATA + OBJECT_METADATA)
def test_partition_retry_preserves_stored_summary_metadata(real_storage, rig, metadata):
    check_metadata_contract(real_storage.get_backend(rig.bot)._message_rows, metadata, rig.session_id)


def test_partition_concurrent_same_id_is_one_row_with_first_user_timestamp(real_storage, rig):
    store = real_storage.get_backend(rig.bot)._message_rows
    barrier = threading.Barrier(2)

    def write(number):
        barrier.wait(timeout=10)  # timing-ok: hang guard for two real DB writers
        store.upsert(message_id="stable", role="user", content=str(number), timestamp=number,
                     session_id=rig.session_id)

    with capture_sql(rig.engine) as sql:
        with ThreadPoolExecutor(max_workers=2) as executor:
            list(executor.map(write, [1, 2]))
    assert len(sql) == 2 and all("ON CONFLICT (bot_id, id)" in s for s in sql), sql
    assert sql.pool_ping_sql == ["SELECT 1", "SELECT 1"]
    assert len(sql.all_statements) == 4
    actual = row(store)
    assert actual["session_id"] == rig.session_id
    assert actual["timestamp"] in {1, 2}
    assert actual["content"] in {"1", "2"}


@pytest.mark.parametrize("invalid", [{"role": "x" * 21}, {"session_id": "x" * 37}])
def test_partition_constraint_failure_rolls_back_and_connection_remains_usable(real_storage, rig, invalid):
    store = real_storage.get_backend(rig.bot)._message_rows
    store.upsert(message_id="stable", role="assistant", content="first", timestamp=10,
                 session_id=rig.session_id)
    first = row(store)
    # An INSERT candidate is validated before conflict handling. Invalid immutable
    # fields formerly ignored by UPDATE can now fail; do not hide that distinction.
    values = {"message_id": "stable", "role": "assistant", "content": "invalid", "timestamp": 20,
              "session_id": rig.session_id, **invalid}
    with capture_sql(rig.engine) as sql, pytest.raises(DBAPIError) as failure:
        store.upsert(**values)
    assert failure.value.orig.pgcode == "22001"  # string_data_right_truncation, never coercion
    one_upsert(sql)
    assert row(store) == first
    with capture_sql(rig.engine) as sql:
        store.upsert(message_id="stable", role="assistant", content="recovered", timestamp=30,
                     session_id=rig.session_id)
    one_upsert(sql)
    assert row(store)["content"] == "recovered"


def test_same_id_is_partition_scoped(real_storage, rig):
    from llm_bawt.memory.postgresql import PARENT_TABLES, partition_name

    first = real_storage.get_backend(rig.bot)._message_rows
    other_bot = rig.bot + "isolated"
    second = real_storage.get_backend(other_bot, provision_schema=True)._message_rows
    try:
        for store, content in [(first, "first bot"), (second, "second bot"), (first, "first retry")]:
            with capture_sql(rig.engine) as sql:
                store.upsert(message_id="stable", role="assistant", content=content, timestamp=10,
                             session_id=rig.session_id)
            one_upsert(sql)
        assert row(first)["content"] == "first retry"
        assert row(second)["content"] == "second bot"
        with rig.engine.connect() as conn:
            actual = conn.execute(text("SELECT bot_id FROM messages WHERE id='stable'")).scalars().all()
        assert set(actual) == {rig.bot, other_bot}
    finally:
        with rig.engine.begin() as conn:
            for parent in PARENT_TABLES:
                conn.execute(text(f"DROP TABLE IF EXISTS {partition_name(parent, other_bot)}"))


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_precommit_error_or_cancellation_rolls_back_native_dml(real_storage, rig, failure):
    from sqlalchemy import event
    from sqlalchemy.orm import Session

    store = real_storage.get_backend(rig.bot)._message_rows
    store.upsert(message_id="stable", role="assistant", content="original", timestamp=10,
                 session_id=rig.session_id)
    first = row(store)

    def fail(_session):
        raise failure("precommit failure")

    event.listen(Session, "before_commit", fail)
    try:
        with capture_sql(rig.engine) as sql, pytest.raises(failure, match="precommit failure"):
            store.upsert(message_id="stable", role="assistant", content="must rollback", timestamp=20,
                         session_id=rig.session_id)
        one_upsert(sql)
    finally:
        event.remove(Session, "before_commit", fail)
    assert row(store) == first
    store.upsert(message_id="stable", role="assistant", content="recovered", timestamp=30,
                     session_id=rig.session_id)
    assert row(store)["content"] == "recovered"


@pytest.fixture
def history_runtime(real_storage, rig, monkeypatch):
    """The app's own history client and manager on this bot's real partition."""
    from llm_bawt.bots import invalidate_bots_cache
    from llm_bawt.mcp_server.client import MemoryClient
    from llm_bawt.runtime_settings import BotProfileStore
    from llm_bawt.utils.history import HistoryManager

    # TASK-2064: these suites count the exact SQL of each append. The generated-title
    # worker (covered by test_generated_title_pg) runs on the same engine and would
    # add its own statements to the capture.
    monkeypatch.setattr("llm_bawt.sessions.generated_title.schedule_session_title",
                        lambda *args, **kwargs: None)
    other_bot = rig.bot + "x"
    BotProfileStore(rig.config).upsert({"slug": other_bot, "include_in_global_search": False})
    invalidate_bots_cache()

    def client_for(bot=None, user=None):
        client = MemoryClient(rig.config, bot_id=bot or rig.bot, user_id=user or rig.user)
        # Provisioning is warmed here, outside every measured write.
        client.get_short_term_manager().ensure_schema()
        return client

    client = client_for()
    assert client.get_short_term_manager()._backend.engine is rig.engine
    history = HistoryManager(SimpleNamespace(), SimpleNamespace(HISTORY_FILE=None, SYSTEM_MESSAGE="fixture"),
                             db_backend=client.get_short_term_manager(),
                             bot_id=rig.bot, user_id=rig.user)
    yield SimpleNamespace(client=client, client_for=client_for, history=history, other_bot=other_bot)
    from llm_bawt.memory.postgresql import PARENT_TABLES, partition_name

    with rig.engine.begin() as conn:
        for parent in PARENT_TABLES:
            conn.execute(text(f"DROP TABLE IF EXISTS {partition_name(parent, other_bot)}"))
        conn.execute(text("DELETE FROM bot_profiles WHERE slug=:bot"), {"bot": other_bot})
    invalidate_bots_cache()


def owned_insert(sql):
    """The write is one INSERT that itself checks who owns the session."""
    one_upsert(sql)
    assert "FROM sessions" in sql[0] and "ON CONFLICT (bot_id, id)" in sql[0]


@pytest.mark.parametrize("kind", ["agent", "agent-stream", "native-nonstream", "native-stream",
                                  "native-nonstream-task", "native-stream-task"])
def test_coordinator_user_write_full_store_sql(history_runtime, real_storage, rig, monkeypatch, kind):
    from llm_bawt.service import chat_streaming
    from llm_bawt.service.session_lifecycle.bridge_reset import BridgeSessionResetMixin
    from agent_bridge.continuity import RESET_CONFIRMATION
    from llm_bawt.service.turn_stream_worker import TurnStreamWorker

    runtime = history_runtime
    agent = kind.startswith("agent")
    command = "/help" if agent else "/new task" if kind.endswith("-task") else "/new"
    service = _service(Mock(return_value=["answer"]), model_type="claude-code" if agent else "openai")
    llm = service._get_llm_bawt.return_value
    llm.history_manager = runtime.history
    llm.bot.slug, llm.user_id = rig.bot, rig.user
    if agent:
        service._bind_agent_thread = BridgeSessionResetMixin._bind_agent_thread.__get__(service)
        service._resolve_thread_sdk_key = BridgeSessionResetMixin._resolve_thread_sdk_key.__get__(service)
        service._resolve_active_thread_binding.return_value = None
    measured = []
    written = []

    def persist(role, content, message_id=None):
        # Capture the WHOLE HistoryManager call: provisioning guard, owner check
        # and the actual MessageRowStore write.
        with capture_sql(rig.engine) as sql:
            runtime.history.add_message(role, content, message_id=message_id,
                                        session_id=llm._session_id_override)
        measured.append(sql)
        written.append((role, content, llm._session_id_override))

    def prepare(prompt, **kwargs):
        persist("user", prompt, kwargs.get("message_id"))
        return [Message(role="user", content=prompt)]

    llm.prepare_messages_for_query.side_effect = prepare
    llm.bot.uses_tools, llm.adapter = False, None
    llm._get_generation_kwargs = Mock(return_value={})
    llm.client.stream_raw = Mock(return_value=iter(("answer",)))
    monkeypatch.setattr(chat_streaming, "prepare_stream_request_attachments",
                        AsyncMock(return_value=(command, [], [], None)))
    monkeypatch.setattr(chat_streaming, "ToolEventCoordinator", Mock())
    monkeypatch.setattr(TurnStreamWorker, "_publish_unified", AsyncMock())
    monkeypatch.setattr("llm_bawt.entity_presentation.EntityPresentationResolver",
        lambda *_a: SimpleNamespace(resolve_many_safe=lambda refs: {
            (r.entity_type, r.entity_id): r.to_dict() for r in refs}))
    request = _claimed(_request()).model_copy(update={
        "bot_id": rig.bot, "user": rig.user,
        "stream": kind in {"agent-stream", "native-stream", "native-stream-task"},
        "session_id": rig.session_id if agent else None,
        "user_message_id": str(uuid.uuid4()),
        "inter_bot_turn_id": "turn-delivery-" + uuid.uuid4().hex,
        "messages": [ChatMessage(role="user", content=command)],
    })

    async def run():
        if request.stream:
            return [chunk async for chunk in service.chat_completion_stream(request)]
        return await service.chat_completion(request)

    asyncio.run(run())
    # The reply is written by the turn's ending, never by this client.
    assert [(role, content) for role, content, _ in written] == [("user", command)]
    assert [ended["response_text"] for ended in service._turn_log_store.ended] == [
        "answer" if agent or kind.endswith("-task") else RESET_CONFIRMATION]
    expected_session = rig.session_id if agent else SessionResetLineage.delivery_successor_id("delivery-test")
    assert all(sid == expected_session for _, _, sid in written)
    assert len(measured) == 1
    owned_insert(measured[0])
    # A later write outside the coordinator costs the same: nothing it set up
    # is needed to reach the session.
    with capture_sql(rig.engine) as sql:
        runtime.client.add_message("assistant", "after coordinator", session_id=expected_session)
    owned_insert(sql)
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM messages WHERE bot_id=:bot AND session_id=:sid"),
                            {"bot": rig.bot, "sid": expected_session}).scalar_one() == (3 if agent else 2)


@pytest.mark.parametrize("negative", ["cross-bot", "wrong-session", "wrong-user"])
def test_a_write_to_another_owners_session_is_refused_by_the_insert(history_runtime, real_storage, rig, negative):
    runtime = history_runtime
    client, sid = runtime.client, rig.session_id
    if negative == "cross-bot":
        client = runtime.client_for(bot=runtime.other_bot)
    elif negative == "wrong-user":
        client = runtime.client_for(user="fixture_other_user")
    else:
        sid = str(uuid.uuid4())
        with rig.engine.begin() as conn:
            conn.execute(text("INSERT INTO sessions (id, bot_id, user_id, status) "
                              "VALUES (:id, :bot, 'fixture_other_user', 'archived')"),
                         {"id": sid, "bot": rig.bot})
    with capture_sql(rig.engine) as sql, pytest.raises(SessionOwnerDenied) as refused:
        client.add_message("assistant", "forbidden", session_id=sid)
    owned_insert(sql)  # one statement, no separate owner lookup
    assert "INSERT" not in str(refused.value) and sid not in str(refused.value)
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM messages WHERE content='forbidden' "
                                 "AND bot_id = ANY(:bots)"),
                            {"bots": [rig.bot, runtime.other_bot]}).scalar_one() == 0


@pytest.mark.parametrize("named", [True, False], ids=["named-session", "active-session"])
def test_a_reused_id_never_updates_another_users_row(history_runtime, real_storage, rig, named):
    runtime = history_runtime
    message_id = str(uuid.uuid4())
    runtime.client.add_message("user", "theirs", message_id=message_id, session_id=rig.session_id)
    store = real_storage.get_backend(rig.bot)._message_rows
    first = row(store, message_id)
    other = runtime.client_for(user="fixture_other_user")
    sid = other.get_short_term_manager().get_or_create_active_session()
    with pytest.raises(SessionOwnerDenied):
        other.add_message("user", "overwritten", message_id=message_id, session_id=sid if named else None)
    assert row(store, message_id) == first
    assert other.add_message("user", "own row", session_id=sid if named else None)


def test_a_reused_id_never_updates_the_same_users_other_thread(history_runtime, real_storage, rig):
    client = history_runtime.client
    message_id = str(uuid.uuid4())
    client.add_message("user", "in the first thread", message_id=message_id, session_id=rig.session_id)
    store = real_storage.get_backend(rig.bot)._message_rows
    first = row(store, message_id)
    manager = client.get_short_term_manager()
    second = manager.create_inactive_session(bot_id=rig.bot, user_id=rig.user)
    with pytest.raises(SessionOwnerDenied):
        client.add_message("user", "meant for the second", message_id=message_id, session_id=second)
    assert row(store, message_id) == first
    assert manager.last_write_session_id == rig.session_id


def test_duplicate_and_retry_preserve_row(history_runtime, real_storage, rig):
    runtime = history_runtime
    message_id = str(uuid.uuid4())
    for content, ts in [("/help", 10), ("/help", 10), ("/help edited", 20)]:
        with capture_sql(rig.engine) as sql:
            assert runtime.client.add_message("user", content, timestamp=ts, message_id=message_id,
                                              session_id=rig.session_id) == message_id
        owned_insert(sql)
    actual = row(real_storage.get_backend(rig.bot)._message_rows, message_id)
    assert (actual["content"], actual["timestamp"], actual["session_id"]) == ("/help edited", 10, rig.session_id)


def test_constraint_failure_does_not_mutate_existing_row(history_runtime, real_storage, rig):
    runtime = history_runtime
    message_id = str(uuid.uuid4())
    store = real_storage.get_backend(rig.bot)._message_rows
    runtime.client.add_message("assistant", "original", message_id=message_id, session_id=rig.session_id)
    first = row(store, message_id)
    with capture_sql(rig.engine) as sql, pytest.raises(DBAPIError):
        runtime.client.add_message("x" * 21, "must rollback", message_id=message_id,
                                   session_id=rig.session_id)
    owned_insert(sql)
    assert row(store, message_id) == first
    with capture_sql(rig.engine) as sql:
        runtime.client.add_message("assistant", "recovered", message_id=message_id,
                                   session_id=rig.session_id)
    owned_insert(sql)
    assert row(store, message_id)["content"] == "recovered"


@pytest.mark.parametrize("end", ["error", "cancel"])
def test_agent_error_and_cancel_with_real_initial_write(history_runtime, real_storage, rig, end):
    from llm_bawt.service.session_lifecycle.bridge_reset import BridgeSessionResetMixin

    runtime = history_runtime
    service = _service(Mock())
    llm = service._get_llm_bawt.return_value
    llm.history_manager = runtime.history
    llm.bot.slug, llm.user_id = rig.bot, rig.user
    service._bind_agent_thread = BridgeSessionResetMixin._bind_agent_thread.__get__(service)
    service._resolve_thread_sdk_key = BridgeSessionResetMixin._resolve_thread_sdk_key.__get__(service)
    measured = []

    def prepare(prompt, **kwargs):
        with capture_sql(rig.engine) as sql:
            runtime.history.add_message("user", prompt, session_id=llm._session_id_override)
        measured.append(sql)
        return [Message(role="user", content=prompt)]

    def execute(*_args, **_kwargs):
        if end == "error":
            raise RuntimeError("inference failed")
        _kwargs["turn_execution"].cancel_event.set()
        return ["cancelled answer"]

    llm.prepare_messages_for_query.side_effect = prepare
    llm.client.stream_raw = execute
    request = _claimed(_request()).model_copy(update={
        "bot_id": rig.bot, "user": rig.user, "session_id": rig.session_id,
        "user_message_id": str(uuid.uuid4()), "inter_bot_turn_id": "turn-delivery-" + uuid.uuid4().hex,
        "messages": [ChatMessage(role="user", content="/help")],
    })
    if end == "error":
        with pytest.raises(RuntimeError, match="inference failed"):
            asyncio.run(service.chat_completion(request))
    else:
        response = asyncio.run(service.chat_completion(request))
        assert response.choices[0].finish_reason == "length"  # OpenAI's value for a reply cut short
    assert len(measured) == 1
    owned_insert(measured[0])
    assert [ended["status"] for ended in service._turn_log_store.ended] == [
        "error" if end == "error" else "aborted"]
    with capture_sql(rig.engine) as sql:
        runtime.client.add_message("assistant", "after failure", session_id=rig.session_id)
    owned_insert(sql)


def test_named_and_omitted_session_writes_count_every_statement(history_runtime, real_storage, rig):
    runtime = history_runtime
    with capture_sql(rig.engine) as named:
        runtime.history.add_message("user", "A plain untitled message", session_id=rig.session_id)
    # TASK-2061: a user message no longer writes a stored auto title.
    owned_insert(named)
    with capture_sql(rig.engine) as omitted:
        runtime.client.add_message("assistant", "omitted session")
    # The active session is looked up on every such write, never remembered.
    assert [s.lstrip().split()[0] for s in omitted] == ["SELECT", "INSERT"], omitted
    assert "FROM sessions" in omitted[0]
    assert "FROM sessions" in omitted[1] and "ON CONFLICT (bot_id, id)" in omitted[1]
    assert omitted.pool_ping_sql == ["SELECT 1"] * 2
    assert len(omitted.all_statements) == 4
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT session_id FROM messages WHERE bot_id=:bot "
                                 "AND content='omitted session'"), {"bot": rig.bot}).scalar_one() == rig.session_id
