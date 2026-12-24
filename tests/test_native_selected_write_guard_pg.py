"""TASK-1907 corrective owner READ inside native-selected DML on private PG.

The purge cases reuse the real selected-native route/coordinator/history
chain. Only URL construction for the purge's separate engine is redirected to the
fixture-owned Unix socket; the purge SQL and commit are real. The HTTP purge
routes refuse mid-turn (TASK-2045), so the race drives the physical primitive.
No lock/fence or purge-after-write-snapshot serialization is claimed.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import contextmanager

import pytest
import sqlalchemy
from sqlalchemy import event, text, update
from sqlalchemy.orm import Session

from llm_bawt.memory.message_store import SessionOwnerDenied, SessionOwnerConstraint
from llm_bawt.message_authorship import AuthorReference
from tests.test_message_native_upsert import FALSY_METADATA, INVALID_METADATA, OBJECT_METADATA, capture_sql, one_upsert, row
from tests.test_message_native_upsert_pg import history_runtime, real_storage
from tests.test_native_selected_owner_pg import _body, _record, native_runtime, rig

__all__ = ["rig", "real_storage", "history_runtime", "native_runtime"]
pytestmark = [
    pytest.mark.integration,
    pytest.mark.usefixtures("private_app_pg", "persisted_master_key"),
]


@contextmanager
def transactions(engine):
    observed = []
    def commit(_conn):
        observed.append("commit")
    def rollback(_conn):
        observed.append("rollback")
    event.listen(engine, "commit", commit)
    event.listen(engine, "rollback", rollback)
    try:
        yield observed
    finally:
        event.remove(engine, "commit", commit)
        event.remove(engine, "rollback", rollback)


def owner_dml(sql, *, private=True):
    one_upsert(sql)
    statement = sql[0]
    assert "FROM sessions" in statement and "sessions.id =" in statement
    assert "sessions.bot_id =" in statement
    assert ("sessions.user_id =" in statement) is private
    assert "RETURNING" in statement and "FOR UPDATE" not in statement


@pytest.fixture(params=[True, False], ids=["fresh-FK", "legacy-no-FK"])
def session_fk(request, rig):
    # This module's DB is disposable and isolated. Never retrofit live schema.
    with rig.engine.begin() as conn:
        exists = conn.execute(text("SELECT count(*) FROM pg_constraint WHERE "
            "conrelid='public.messages'::regclass AND conname='fk_messages_session' ")).scalar_one()
        assert exists == 1
        if not request.param:
            conn.execute(text("ALTER TABLE public.messages DROP CONSTRAINT fk_messages_session"))
    try:
        yield request.param
    finally:
        if not request.param:
            with rig.engine.begin() as conn:
                conn.execute(text("ALTER TABLE public.messages ADD CONSTRAINT fk_messages_session "
                    "FOREIGN KEY (session_id) REFERENCES public.sessions(id) ON DELETE NO ACTION NOT DEFERRABLE"))


@pytest.fixture
def supported_purge(native_runtime, rig, monkeypatch, record_property):
    from llm_bawt.profiles import ProfileManager
    from llm_bawt.prompt_registry import PromptTemplateStore
    from llm_bawt.runtime_settings import RuntimeSettingsStore
    from llm_bawt.service.routes import settings
    from llm_bawt.service.tool_call_store import ToolCallStore

    # Real app-owned schema bootstrap, outside request/write SQL scopes.
    ProfileManager(rig.config)
    PromptTemplateStore(rig.config)
    RuntimeSettingsStore(rig.config)
    ToolCallStore(rig.engine)
    native_runtime.http.app.include_router(settings.router)
    # Preserve native fixture's isolated configuration; supply real private DB
    # configuration at the actual settings-route service dependency.
    for name in ("POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DATABASE"):
        setattr(native_runtime.service.config, name, getattr(rig.config, name))
    real_create = sqlalchemy.create_engine
    results = []

    def purge():
        # Production purge constructs a TCP URL; private PG is socket-only.
        # Redirect only engine construction, never the purge implementation.
        engine = real_create(rig.engine.url)
        # The HTTP routes now refuse a purge while a turn runs (TASK-2045, 423),
        # so this mid-turn race drives the unconfirmed physical primitive.
        from llm_bawt.runtime_settings import purge_bot_data
        with monkeypatch.context() as patch, capture_sql(engine) as sql, transactions(engine) as tx:
            patch.setattr(sqlalchemy, "create_engine", lambda *_a, **_k: engine)
            result = json.loads(json.dumps(purge_bot_data(native_runtime.service.config, rig.bot)))
        assert result["slug"] == rig.bot
        assert result["deleted_rows"]["sessions"] == 1
        assert result["deleted_rows"]["messages"] >= 1
        assert tx == ["commit"]
        _record(record_property, "supported_physical_purge_separate_engine", sql)
        record_property("purge_response", json.dumps(result))
        with rig.engine.connect() as conn:
            assert conn.execute(text("SELECT count(*) FROM sessions WHERE bot_id=:bot"), {"bot": rig.bot}).scalar_one() == 0
            assert conn.execute(text("SELECT count(*) FROM messages WHERE bot_id=:bot"), {"bot": rig.bot}).scalar_one() == 0
            assert conn.execute(text("SELECT count(*) FROM bot_profiles WHERE slug=:bot"), {"bot": rig.bot}).scalar_one() == 1
        results.append(result)
        return result

    return purge, results


@pytest.mark.parametrize("stream", [False, True])
def test_supported_physical_purge_after_admission_denies_real_native_append(
        native_runtime, real_storage, rig, session_fk, supported_purge, monkeypatch,
        record_property, stream):
    runtime = native_runtime
    purge, purges = supported_purge
    body = _body(rig, stream=stream)
    attempts, refusals = [], []
    store = runtime.memory.history._db_backend._backend._message_rows
    original_upsert = store.upsert

    def upsert(**kwargs):
        # Transparent observation of actual DML/transaction, including denial.
        with capture_sql(rig.engine) as sql, transactions(rig.engine) as tx:
            try:
                return original_upsert(**kwargs)
            except SessionOwnerDenied as error:
                refusals.append(str(error))
                raise
            finally:
                attempts.append((kwargs["role"], sql, tx))

    monkeypatch.setattr(store, "upsert", upsert)

    def purge_checked():
        assert len(runtime.admissions) == 1  # real HTTP owned-row admission completed
        purge()

    original_add = runtime.memory.history.add_message
    def add(role, *args, **kwargs):
        purge_checked()  # after admission AND actual history load, before append
        return original_add(role, *args, **kwargs)
    monkeypatch.setattr(runtime.memory.history, "add_message", add)

    with capture_sql(rig.engine) as whole:
        response = runtime.http.post("/v1/chat/completions", json=body)
    _record(record_property, "purged_native_whole_http_including_observation_reads", whole)
    assert len(purges) == 1
    if stream:
        # Denial happens before the first byte, so the stream returns the
        # real HTTP error instead of 200 + an in-band SSE error frame.
        assert response.status_code >= 400, response.text
        assert "data: " not in response.text
    else:
        assert response.status_code >= 400, response.text
        assert "choices" not in response.json()
    assert refusals == [str(SessionOwnerDenied())]
    assert "INSERT INTO" not in response.text and rig.session_id not in response.text
    assert len(attempts) == 1
    role, denied, tx = attempts[-1]
    assert role == "user"
    owner_dml(denied)
    assert tx == ["rollback"]  # no write commit or fabricated Message success
    _record(record_property, "zero_source_denied_append", denied)
    assert not runtime.model_calls
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM sessions WHERE bot_id=:bot"), {"bot": rig.bot}).scalar_one() == 0
        assert conn.execute(text("SELECT count(*) FROM messages WHERE bot_id=:bot"), {"bot": rig.bot}).scalar_one() == 0
        assert conn.execute(text("SELECT count(*) FROM bot_profiles WHERE slug=:bot"), {"bot": rig.bot}).scalar_one() == 1
    record_property("session_fk_present", session_fk)


@pytest.mark.parametrize("bound", [True, False], ids=["user-bound", "operator"])
@pytest.mark.parametrize("owner", ["matching", "wrong-user", "wrong-bot", "missing"])
def test_history_manager_owner_predicate(history_runtime, rig, bound, owner, record_property):
    """A manager bound to a user writes only that user's sessions; one without, only its bot's."""
    from llm_bawt.memory.postgresql import PostgreSQLShortTermManager

    manager = (history_runtime.client.get_short_term_manager() if bound
               else PostgreSQLShortTermManager(rig.config, rig.bot, None))
    if owner in ("wrong-user", "wrong-bot"):
        with rig.engine.begin() as conn:
            if owner == "wrong-user":
                conn.execute(text("UPDATE sessions SET user_id='other' WHERE id=:sid"), {"sid": rig.session_id})
            else:
                conn.execute(text("UPDATE sessions SET bot_id=:bot WHERE id=:sid"),
                             {"bot": history_runtime.other_bot, "sid": rig.session_id})
    sid = str(uuid.uuid4()) if owner == "missing" else rig.session_id
    allowed = owner == "matching" or (not bound and owner == "wrong-user")
    mid = str(uuid.uuid4())
    with capture_sql(rig.engine) as sql, transactions(rig.engine) as tx:
        if allowed:
            assert manager.add_message("assistant", "owner matrix", session_id=sid, message_id=mid) == mid
        else:
            with pytest.raises(SessionOwnerDenied):
                manager.add_message("assistant", "owner matrix", session_id=sid, message_id=mid)
    owner_dml(sql, private=bound)
    assert tx == (["commit"] if allowed else ["rollback"])
    _record(record_property, "owner_matrix_append", sql)
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM messages WHERE id=:id AND bot_id=:bot"), {"id": mid, "bot": rig.bot}).scalar_one() == int(allowed)


def constraint(rig, sid=None):
    return SessionOwnerConstraint(sid or rig.session_id, rig.bot, rig.user, True)


@pytest.mark.parametrize("stored_role", ["user", "assistant", "system", "summary"])
def test_constrained_real_pg_retry_immutability_and_zero_source_conflict(real_storage, rig, stored_role, record_property):
    store = real_storage.get_backend(rig.bot)._message_rows
    second = str(uuid.uuid4())
    with rig.engine.begin() as conn:
        conn.execute(text("INSERT INTO sessions (id,bot_id,user_id,status) VALUES (:id,:bot,:user,'archived')"),
                     {"id": second, "bot": rig.bot, "user": rig.user})
    def write(**kwargs):
        return store.upsert(**{"message_id": "stable", "role": stored_role, "content": "first", "timestamp": 10,
            "session_id": rig.session_id, "session_owner": constraint(rig), **kwargs})
    with capture_sql(rig.engine) as sql:
        write(attachments=[{"asset_id": "old"}], reasoning="thought", author=AuthorReference.user("first-author"))
    owner_dml(sql)
    first = row(store)
    with capture_sql(rig.engine) as sql:
        write(role="assistant" if stored_role == "user" else "user", content="retry", timestamp=20)
    owner_dml(sql)
    retried = row(store)
    assert retried == {**first, "content": "retry", "timestamp": 10 if stored_role == "user" else 20}
    with capture_sql(rig.engine) as sql:
        write(content="final", timestamp=30, attachments=[], reasoning="", author=AuthorReference.unknown())
    owner_dml(sql)
    final = row(store)
    assert final == {**retried, "content": "final", "timestamp": 10 if stored_role == "user" else 30,
                    "attachments": [], "reasoning": "", "author_entity_type": None, "author_entity_id": None}
    for elsewhere in (second, str(uuid.uuid4())):  # own other session, then a missing one
        with capture_sql(rig.engine) as sql, transactions(rig.engine) as tx, pytest.raises(SessionOwnerDenied):
            write(content="must not update conflict", session_id=elsewhere,
                  session_owner=constraint(rig, elsewhere))
        owner_dml(sql)
        assert tx == ["rollback"] and row(store) == final
    _record(record_property, "zero_source_existing_conflict", sql)


@pytest.mark.parametrize("metadata", FALSY_METADATA + INVALID_METADATA + OBJECT_METADATA)
def test_constrained_pg_retry_preserves_stored_summary_metadata(real_storage, rig, metadata):
    store = real_storage.get_backend(rig.bot)._message_rows
    values = dict(message_id="stable", role="assistant", content="first", timestamp=10,
                  session_id=rig.session_id, session_owner=constraint(rig))
    store.upsert(**values)
    with rig.engine.begin() as conn:
        conn.execute(update(store.table).where(store.table.c.id == "stable").values(summary_metadata=metadata))
    first = row(store)
    with capture_sql(rig.engine) as sql, transactions(rig.engine) as tx:
        store.upsert(**{**values, "content": "retry", "timestamp": 20})
    owner_dml(sql)
    assert tx == ["commit"]
    assert row(store) == {**first, "content": "retry", "timestamp": 20}


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_constrained_pg_commit_failure_or_cancellation_preserves_prior_row(real_storage, rig, failure):
    store = real_storage.get_backend(rig.bot)._message_rows
    values = dict(message_id="stable", role="assistant", content="original", timestamp=10,
                  session_id=rig.session_id, session_owner=constraint(rig))
    store.upsert(**values)
    first = row(store)
    def fail(_session):
        raise failure("precommit failure")
    event.listen(Session, "before_commit", fail)
    try:
        with capture_sql(rig.engine) as sql, transactions(rig.engine) as tx, pytest.raises(failure, match="precommit failure"):
            store.upsert(**{**values, "content": "must rollback", "timestamp": 20})
        owner_dml(sql)
        assert tx == ["rollback"]
    finally:
        event.remove(Session, "before_commit", fail)
    assert row(store) == first
    store.upsert(**{**values, "content": "recovered", "timestamp": 30})
    assert row(store)["content"] == "recovered"
