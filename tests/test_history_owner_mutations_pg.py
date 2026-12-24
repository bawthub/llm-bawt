"""TASK-1778: destructive proofs exclusively in the runner's private PostgreSQL."""
import uuid

import pytest
from sqlalchemy import text

from llm_bawt.memory.message_store import SessionOwnerDenied
from llm_bawt.memory.postgresql import PostgreSQLShortTermManager, PARENT_TABLES, partition_name
from llm_bawt.mcp_server.storage import MemoryStorage
from tests.pg_isolation import require_test_db_config

pytestmark = pytest.mark.integration


@pytest.fixture
def owners(private_app_pg):
    config = require_test_db_config()  # Verifies actual *_test connection before constructors/DML.
    bot = "_t1778_" + uuid.uuid4().hex[:12]
    manager = PostgreSQLShortTermManager(config, bot_id=bot)
    backend = manager._backend
    alice1 = manager.get_or_create_active_session(bot_id=bot, user_id="user_a")
    alice2 = manager.rotate_session(bot_id=bot, user_id="user_a", working_memory_mode="pinned")
    bob = manager.get_or_create_active_session(bot_id=bot, user_id="user_b")
    table = backend._messages_table_name
    rows = [("a_user", "user", 1, alice1), ("a_answer", "assistant", 2, alice1),
            ("a_summary", "summary", 0.5, alice1), ("a_new", "assistant", 4, alice2),
            ("b_answer", "assistant", 9, bob), ("b_summary", "summary", 8, bob),
            ("legacy", "assistant", 10, None)]
    with backend.engine.begin() as conn:
        for label, role, timestamp, session in rows:
            conn.execute(text(f"""INSERT INTO {table}
                (id, bot_id, role, content, timestamp, session_id, author_entity_type, author_entity_id)
                VALUES (:id, :bot, :role, :content, :ts, :sid, 'bot', :bot)"""),
                {"id": str(uuid.uuid4()), "bot": bot, "role": role, "content": label,
                 "ts": timestamp, "sid": session})
    storage = MemoryStorage.__new__(MemoryStorage)
    storage.get_short_term_manager = lambda *a, **kw: manager
    storage._get_backend = lambda *a, **kw: backend
    storage.hydrate_message_authors = lambda rows, **kw: rows
    yield bot, manager, storage
    with backend.engine.begin() as conn:
        for parent in PARENT_TABLES:
            conn.execute(text(f"DROP TABLE IF EXISTS {partition_name(parent, bot)}"))
        conn.execute(text("DELETE FROM sessions WHERE bot_id=:bot"), {"bot": bot})


def contents(manager):
    with manager._backend.engine.connect() as conn:
        return set(conn.execute(text(f"SELECT content FROM {manager._backend._messages_table_name}")).scalars())


@pytest.mark.parametrize("via_storage", [False, True])
@pytest.mark.asyncio
async def test_clear_preserves_other_user(owners, via_storage):
    bot, manager, storage = owners
    if via_storage:
        assert await storage.clear_messages(bot_id=bot, user_id="user_a") == 4
        assert await storage.clear_messages(bot_id=bot, user_id="user_a") == 0
    else:
        manager.user_id = "user_a"
        assert manager.clear() is True
    assert contents(manager) == {"b_answer", "b_summary", "legacy"}


def test_partial_selects_latest_within_owner_before_role(owners):
    _, manager, _ = owners

    def remove():
        return manager.remove_last_message_if_partial("assistant", user_id="user_a")

    assert remove() is True
    assert contents(manager) == {"a_user", "a_answer", "a_summary", "b_answer", "b_summary", "legacy"}
    assert remove() is True
    assert remove() is False  # Latest owned row is now USER, not older summary/foreign assistant.
    assert contents(manager) == {"a_user", "a_summary", "b_answer", "b_summary", "legacy"}


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [None, "", " "])
async def test_missing_owner_fails_closed_before_mutation(owners, missing):
    bot, manager, storage = owners
    before = contents(manager)
    for mutate in [lambda: manager.clear(user_id=missing),
                   lambda: manager.remove_last_message_if_partial("assistant", user_id=missing)]:
        with pytest.raises(ValueError, match="requires user_id"):
            mutate()
    with pytest.raises(ValueError, match="requires user_id"):
        await storage.clear_messages(bot_id=bot, user_id=missing)
    assert contents(manager) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("user,expected", [("user_a", {"a_user", "a_answer", "a_new", "a_summary"}),
                                          ("user_b", {"b_answer", "b_summary"})])
async def test_two_user_storage_reads_include_only_owned_summaries(owners, user, expected):
    bot, _, storage = owners
    rows = await storage.get_messages(bot_id=bot, user_id=user)
    assert {row["content"] for row in rows} == expected
    rows = await storage.get_messages(bot_id=bot, user_id=user, summaries_only=True)
    assert {row["content"] for row in rows} == {x for x in expected if x.endswith("summary")}


@pytest.mark.asyncio
async def test_explicit_internal_operator_clear_all_is_still_bot_wide(owners):
    bot, manager, storage = owners
    assert await storage.clear_all_messages(bot_id=bot) == 7
    assert contents(manager) == set()


def test_a_named_thread_is_written_only_by_its_own_bot_and_user(owners):
    """The write checks the thread itself; the app no longer asks a server to."""
    bot, manager, _ = owners
    config = require_test_db_config()
    alice = PostgreSQLShortTermManager(config, bot_id=bot, user_id="user_a")
    own = alice.get_active_session()["id"]
    foreign = manager.get_active_session(user_id="user_b")["id"]
    other_bot = manager.create_inactive_session(bot_id=bot + "_other", user_id="user_a")
    before = contents(manager)
    try:
        for session in (foreign, other_bot, str(uuid.uuid4())):
            with pytest.raises(SessionOwnerDenied):
                alice.add_message("user", "misplaced", session_id=session)
            # A picture with no text is a real message, so it is checked too.
            with pytest.raises(SessionOwnerDenied):
                alice.add_message("user", "", session_id=session,
                                  attachments=[{"asset_id": "ma_x", "kind": "image"}])
        assert contents(manager) == before
        alice.add_message("user", "placed", session_id=own)
        assert contents(manager) == before | {"placed"}
    finally:
        with manager._backend.engine.begin() as conn:
            conn.execute(text("DELETE FROM sessions WHERE id=:id"), {"id": other_bot})


def test_writes_follow_a_thread_switched_elsewhere(owners):
    """Another worker or the sessions page can switch threads between two turns."""
    bot, manager, _ = owners
    alice = PostgreSQLShortTermManager(require_test_db_config(), bot_id=bot, user_id="user_a")
    alice.add_message("user", "before the switch")
    first = alice.last_write_session_id
    second = manager.rotate_session(user_id="user_a", working_memory_mode="pinned")
    alice.add_message("user", "after the switch")
    assert alice.last_write_session_id == second != first


def test_a_bound_manager_sees_only_its_own_sessions(owners):
    bot, manager, _ = owners
    alice = PostgreSQLShortTermManager(require_test_db_config(), bot_id=bot, user_id="user_a")
    foreign = manager.get_active_session(user_id="user_b")["id"]
    assert alice.get_active_session()["user_id"] == "user_a"
    assert alice.get_session(foreign) is None
    assert alice.close_session(foreign) is False
    assert manager.get_session(foreign)["status"] == "active"


def test_a_thread_lookup_failure_keeps_the_message(owners, monkeypatch):
    bot, manager, _ = owners
    alice = PostgreSQLShortTermManager(require_test_db_config(), bot_id=bot, user_id="user_a")

    def down(*_a, **_kw):
        raise RuntimeError("sessions unavailable")

    monkeypatch.setattr(alice, "get_or_create_active_session", down)
    alice.add_message("user", "kept without a thread")
    assert alice.last_write_session_id is None
    assert "kept without a thread" in contents(manager)


@pytest.mark.parametrize("stored_user", ["user_a", "user_b", None], ids=["same-user", "other-user", "unthreaded"])
def test_a_write_without_a_thread_never_updates_a_stored_row(owners, monkeypatch, stored_user):
    """The fallback for a failed thread lookup may only add a row."""
    bot, _, _ = owners
    alice = PostgreSQLShortTermManager(require_test_db_config(), bot_id=bot, user_id="user_a")

    def down(*_a, **_kw):
        raise RuntimeError("sessions unavailable")

    message_id = str(uuid.uuid4())
    if stored_user is not None:
        PostgreSQLShortTermManager(require_test_db_config(), bot_id=bot, user_id=stored_user).add_message(
            "user", "already stored", message_id=message_id)
    monkeypatch.setattr(alice, "get_or_create_active_session", down)
    if stored_user is None:
        alice.add_message("user", "already stored", message_id=message_id)
    with pytest.raises(SessionOwnerDenied):
        alice.add_message("user", "overwritten", message_id=message_id)
    assert {"already stored", "overwritten"} & contents(alice) == {"already stored"}
