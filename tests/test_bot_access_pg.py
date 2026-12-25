"""Private-PG authorization proofs; synthetic bots and isolated schema."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text

from llm_bawt.bot_access import BotAccessError, TrustedCaller
from tests.bot_policy_helpers import warm_policy_resolver
from tests.bot_tag_fixtures import create_tag_tables
from llm_bawt.utils import db
from tests.message_schema_fixture import create_ownership_activations
from tests.pg_isolation import require_test_db_config
from tests.storage_stub import unconnected_storage

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def rig(private_app_pg):
    url = db.build_postgres_url(require_test_db_config())
    root = create_engine(url)
    schema = "access_" + uuid.uuid4().hex
    with root.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    engine = create_engine(url, connect_args={"options": f"-csearch_path={schema},public"})
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE bot_profiles (slug text, include_in_global_search boolean)"))
        conn.execute(text("INSERT INTO bot_profiles VALUES ('public-fixture', true), ('peer', true), ('private_fixture', false)"))
        create_tag_tables(conn)  # private_fixture is private through the legacy column only
        conn.execute(text("CREATE TABLE sessions (id text, bot_id text, user_id text, status text)"))
        conn.execute(text("""INSERT INTO sessions VALUES
            ('pub', 'public-fixture', 'user_a', 'active'),
            ('priv', 'private_fixture', 'user_a', 'archived'),
            ('other', 'public-fixture', 'user_b', 'active')"""))
        conn.execute(text("""CREATE TABLE messages (
            id text, bot_id text, session_id text, role text,
            author_entity_type text, author_entity_id text)"""))
        # Build the marker in this fixture's schema even if public has one.
        conn.execute(text(f"SET LOCAL search_path TO {schema}"))
        create_ownership_activations(conn)
    instance = SimpleNamespace(engine=engine)
    try:
        yield instance
    finally:
        engine.dispose()
        with root.begin() as conn:
            conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        root.dispose()


def test_session_get_close_owner_is_bound_in_sql(rig):
    from llm_bawt.memory.postgresql_short_term import PostgreSQLShortTermManager

    with rig.engine.begin() as conn:
        conn.execute(text("""ALTER TABLE sessions ADD COLUMN started_at timestamptz DEFAULT now(),
            ADD COLUMN ended_at timestamptz, ADD COLUMN archived_at timestamptz,
            ADD COLUMN session_metadata jsonb"""))
    manager = object.__new__(PostgreSQLShortTermManager)
    manager._backend = SimpleNamespace(engine=rig.engine)
    manager.user_id = None  # any user, so only the bot can refuse the first two
    assert manager.get_session("priv", bot_id="public-fixture") is None
    assert manager.close_session("priv", bot_id="public-fixture") is False
    assert manager.get_session("priv", bot_id="private_fixture", user_id="user_b") is None
    assert manager.close_session("priv", bot_id="private_fixture", user_id="user_b") is False
    own = manager.get_session("priv", bot_id="private_fixture", user_id="user_a")
    assert own["id"] == "priv" and own["ended_at"] is None
    assert manager.close_session("priv", bot_id="private_fixture", user_id="user_a") is True
    assert manager.get_session("priv", bot_id="private_fixture", user_id="user_a")["ended_at"] is not None


@pytest.mark.asyncio
async def test_session_storage_refuses_a_userless_caller_and_filters_by_the_bound_user(rig):
    from llm_bawt.bot_access.context import bind_bot_access
    from llm_bawt.memory.postgresql_short_term import PostgreSQLShortTermManager

    with rig.engine.begin() as conn:
        conn.execute(text("""ALTER TABLE sessions ADD COLUMN started_at timestamptz DEFAULT now(),
            ADD COLUMN ended_at timestamptz, ADD COLUMN archived_at timestamptz,
            ADD COLUMN session_metadata jsonb"""))
        conn.execute(text("INSERT INTO sessions (id, bot_id, user_id, status) VALUES "
                          "('priv_b', 'private_fixture', 'user_b', 'active')"))
        conn.execute(text("ALTER TABLE messages ADD COLUMN timestamp float, ADD COLUMN content text"))
    manager = object.__new__(PostgreSQLShortTermManager)
    manager._backend = SimpleNamespace(engine=rig.engine, _messages_table_name="messages")

    storage = unconnected_storage()
    storage.get_short_term_manager = lambda bot, **kwargs: manager
    access = warm_policy_resolver(rig.engine).resolve_sync(TrustedCaller("private_fixture", None, "service"))
    with bind_bot_access(access):
        # Its own bot included: no caller reads or closes a thread for nobody.
        for session, bot in [("priv", "private_fixture"), ("pub", "public-fixture")]:
            for operation in (storage.sessions.get_session, storage.sessions.close_session):
                with pytest.raises(BotAccessError, match="access_denied"):
                    await operation(session, bot)
            with pytest.raises(BotAccessError, match="access_denied"):
                await storage.sessions.list_sessions(bot)
        with pytest.raises(BotAccessError):
            await storage.sessions.list_sessions("")
    bound = warm_policy_resolver(rig.engine).resolve_sync(TrustedCaller("private_fixture", "user_b", "service"))
    with bind_bot_access(bound):
        assert await storage.sessions.get_session("priv", "private_fixture") is None
        assert await storage.sessions.close_session("priv", "private_fixture") is False
        assert (await storage.sessions.get_session("priv_b", "private_fixture"))["user_id"] == "user_b"
        assert await storage.sessions.get_session("pub", "private_fixture") is None
        assert [r["id"] for r in await storage.sessions.list_sessions("private_fixture")] == ["priv_b"]
        with pytest.raises(BotAccessError, match="access_denied"):
            await storage.sessions.list_sessions("private_fixture", user_id="user_a")
        assert await storage.sessions.close_session("priv_b", "private_fixture") is True


def test_delivery_participant_predicate_precedes_limit_and_receipt_materialization(rig):
    from llm_bawt.delivery.store import InterBotDeliveryStore

    # Minimal local table: no production receipts or store provisioning.
    with rig.engine.begin() as conn:
        conn.execute(text("""CREATE TABLE inter_bot_deliveries (
            id text, sender_bot_id text, target_bot_id text, ordinal int,
            message text, user_message_id text, turn_id text, status text,
            attempt_count int DEFAULT 0, max_attempts int DEFAULT 5,
            created_at timestamptz DEFAULT now(), updated_at timestamptz DEFAULT now(),
            available_at timestamptz DEFAULT now(), metadata_json jsonb DEFAULT '{}')"""))
        for ordinal, sender, target in [
            (1, 'public-fixture', 'peer'), (2, 'private_fixture', 'peer'),
            (3, 'peer', 'private_fixture'), (4, 'unknown', 'peer'),
            # System notices (approval fanout, ops wakes) are readable by
            # whoever may read their target, never by the target alone.
            (0, 'system', 'peer'), (0, 'system', 'private_fixture'), (0, 'peer', 'system'),
        ]:
            conn.execute(text("""INSERT INTO inter_bot_deliveries
                (id, sender_bot_id, target_bot_id, ordinal, message, user_message_id, turn_id, status)
                VALUES (:id, :sender, :target, :ordinal, 'fixture', 'u', 't', 'QUEUED')"""),
                {"id": str(ordinal) if ordinal else f"{sender}>{target}",
                 "sender": sender, "target": target, "ordinal": ordinal})
    store = object.__new__(InterBotDeliveryStore)
    store.engine = rig.engine
    public = frozenset({'public-fixture', 'peer'})
    assert [r.id for r in store.list(allowed_bot_ids=public, limit=1)] == ['1']
    for id in ['2', '3', '4']:
        assert store.get(id, allowed_bot_ids=public) is None
    own = public | {'private_fixture'}
    assert [r.id for r in store.list(allowed_bot_ids=own, limit=1)] == ['3']
    assert store.list(allowed_bot_ids=frozenset()) == []
    assert store.get('1', allowed_bot_ids=frozenset()) is None
    assert store.get('system>peer', allowed_bot_ids=public) is not None
    for id in ['system>private_fixture', 'peer>system']:
        assert store.get(id, allowed_bot_ids=public) is None
    assert store.get('system>private_fixture', allowed_bot_ids=own) is not None
    assert store.get('system>peer', allowed_bot_ids=frozenset()) is None
