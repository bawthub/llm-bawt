"""Model catalog startup against a private PostgreSQL database only."""

import pytest
from sqlalchemy import event, text

from llm_bawt.memory import model_catalog_migration as catalog
from llm_bawt.runtime_settings import BotProfileStore

pytestmark = pytest.mark.integration
_STAMP = "SELECT obj_description('public.bot_profiles_check_model_endpoint()'::regprocedure, 'pg_proc')"


@pytest.fixture
def engine(private_app_pg):
    engine = BotProfileStore(private_app_pg).engine
    assert engine is not None
    catalog.migrate_model_catalog(engine)
    return engine


@pytest.mark.parametrize("unstamped", [False, True])
def test_ready_catalog_needs_no_ddl_or_advisory_lock(engine, unstamped, monkeypatch):
    if unstamped:
        # Baseline adoption applies only while the current catalog equals the
        # deployed baseline; any seed or DDL change moves past it and repairs.
        monkeypatch.setattr(catalog, "_UNSTAMPED_BASELINE_VERSION", catalog._CATALOG_VERSION)
        with engine.begin() as conn:
            conn.execute(text("COMMENT ON FUNCTION public.bot_profiles_check_model_endpoint() IS NULL"))

    def read_only(conn, *_):
        conn.exec_driver_sql("SET TRANSACTION READ ONLY")
        conn.exec_driver_sql("SET LOCAL lock_timeout = '5s'")

    with engine.begin() as holder:
        holder.execute(text(catalog._CATALOG_LOCK))
        holder.execute(text("LOCK TABLE access_paths, models, model_endpoints, bot_profiles IN ACCESS SHARE MODE"))
        event.listen(engine, "begin", read_only)
        try:
            result = catalog.prepare_model_catalog_on_startup(engine)
        finally:
            event.remove(engine, "begin", read_only)
    assert result["startup_path"] == "read-only" and result["repaired_bots"] == []
    with engine.connect() as conn:
        assert conn.execute(text(_STAMP)).scalar_one() == (None if unstamped else catalog._CATALOG_VERSION)


def test_old_version_runs_locked_repair_then_uses_read_only_path(engine, monkeypatch):
    version = catalog._CATALOG_VERSION + " test-next-version"
    monkeypatch.setattr(catalog, "_CATALOG_VERSION", version)
    assert catalog.prepare_model_catalog_on_startup(engine)["startup_path"] == "repair"
    with engine.connect() as conn:
        assert conn.execute(text(_STAMP)).scalar_one() == version
    assert catalog.prepare_model_catalog_on_startup(engine)["startup_path"] == "read-only"


def test_missing_seed_and_constraint_take_repair_path(engine):
    key = "local-llamacpp"
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM access_paths WHERE key=:key"), {"key": key})
        conn.execute(text("ALTER TABLE models DROP CONSTRAINT models_pricing_threshold_nonnegative"))
    assert catalog.prepare_model_catalog_on_startup(engine)["startup_path"] == "repair"
    with engine.connect() as conn:
        assert conn.execute(text("SELECT 1 FROM access_paths WHERE key=:key"), {"key": key}).scalar_one() == 1
    assert catalog.prepare_model_catalog_on_startup(engine)["startup_path"] == "read-only"


def test_rechecks_readiness_after_taking_migration_lock(engine, monkeypatch):
    ready = catalog._catalog_ready
    ready_results = iter((False, True))
    monkeypatch.setattr(catalog, "_catalog_ready", lambda conn: next(ready_results) and ready(conn))
    assert catalog.prepare_model_catalog_on_startup(engine)["startup_path"] == "read-only-after-lock"


def test_unresolved_assignment_still_fails_on_a_current_catalog(engine):
    with engine.begin() as conn:
        model = conn.execute(text("""
            INSERT INTO models (key, vendor, display_name, default_context_window)
            VALUES ('fixture-old-model', 'test', 'Fixture', 1000) RETURNING id
        """)).scalar_one()
        endpoint = conn.execute(text("""
            INSERT INTO model_endpoints (model_id, access_path_id)
            SELECT :model, id FROM access_paths WHERE key='openai-api' RETURNING id
        """), {"model": model}).scalar_one()
        conn.execute(text("""
            INSERT INTO bot_profiles (slug, name, description, system_prompt, endpoint_id,
                requires_memory, voice_optimized, uses_tools, uses_search, uses_home_assistant,
                created_at, updated_at)
            VALUES ('fixture-unresolved-catalog', 'Fixture', '', '', :endpoint,
                true, false, false, false, false, now(), now())
        """), {"endpoint": endpoint})
        conn.execute(text("UPDATE models SET key='fixture-renamed-model' WHERE id=:id"), {"id": model})
    prior_stamp = catalog._CATALOG_VERSION
    try:
        with pytest.raises(RuntimeError, match="has no normalized endpoint"):
            catalog.prepare_model_catalog_on_startup(engine)
        with engine.connect() as conn:
            assert conn.execute(text(_STAMP)).scalar_one() == prior_stamp
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM bot_profiles WHERE slug='fixture-unresolved-catalog'"))


def test_seed_backfills_the_agent_ollama_path_from_an_earlier_connection(engine):
    """TASK-3052 (Loopy review): a tenant connected before ollama-anthropic
    existed gets the server root copied over, without /v1."""
    with engine.begin() as conn:
        conn.execute(text("UPDATE access_paths SET base_url='http://box:11434/v1' WHERE key='ollama'"))
        conn.execute(text("UPDATE access_paths SET base_url=NULL WHERE key='ollama-anthropic'"))
        catalog._seed_access_paths(conn)
        url = conn.execute(text("SELECT base_url FROM access_paths WHERE key='ollama-anthropic'")).scalar()
        conn.execute(text("UPDATE access_paths SET base_url='http://other:1' WHERE key='ollama'"))
        catalog._seed_access_paths(conn)  # never overwrites a set URL
        again = conn.execute(text("SELECT base_url FROM access_paths WHERE key='ollama-anthropic'")).scalar()
        conn.execute(text("UPDATE access_paths SET base_url=NULL WHERE key IN ('ollama', 'ollama-anthropic')"))
    assert url == "http://box:11434" and again == url


def test_chat_bot_may_ride_a_key_reached_messages_route_but_not_a_subscription(engine):
    """TASK-3175: the DB trigger admits what ProtocolCompatibility admits for chat."""
    insert = text("""
        INSERT INTO bot_profiles (slug, name, description, system_prompt, harness, endpoint_id,
            requires_memory, voice_optimized, uses_tools, uses_search, uses_home_assistant,
            created_at, updated_at)
        VALUES (:slug, 'Fixture', '', '', 'chat', :endpoint,
            true, false, false, false, false, now(), now())
    """)
    with engine.begin() as conn:
        model = conn.execute(text("""
            INSERT INTO models (key, vendor, display_name, default_context_window)
            VALUES ('fixture-messages-model', 'anthropic', 'Fixture', 1000) RETURNING id
        """)).scalar_one()
        endpoints = dict(conn.execute(text("""
            INSERT INTO model_endpoints (model_id, access_path_id)
            SELECT :model, id FROM access_paths WHERE key IN ('anthropic-api', 'anthropic-oauth')
            RETURNING access_path_id, id
        """), {"model": model}).all())
        by_key = dict(conn.execute(text(
            "SELECT key, id FROM access_paths WHERE key IN ('anthropic-api', 'anthropic-oauth')"
        )).all())
    api, oauth = endpoints[by_key["anthropic-api"]], endpoints[by_key["anthropic-oauth"]]
    try:
        with engine.begin() as conn:
            conn.execute(insert, {"slug": "fixture-chat-key", "endpoint": api})
            saved = conn.execute(text(
                "SELECT default_model, agent_backend FROM bot_profiles WHERE slug='fixture-chat-key'"
            )).one()
        assert tuple(saved) == ("fixture-messages-model", None)
        with pytest.raises(Exception, match="chat harness requires"):
            with engine.begin() as conn:
                conn.execute(insert, {"slug": "fixture-chat-oauth", "endpoint": oauth})
        # A key-reached Messages chat bot is a valid assignment, so startup
        # takes no repair for it.
        assert catalog.prepare_model_catalog_on_startup(engine)["repaired_bots"] == []
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM bot_profiles WHERE slug LIKE 'fixture-chat-%'"))
            conn.execute(text("DELETE FROM model_endpoints WHERE model_id=:m"), {"m": model})
            conn.execute(text("DELETE FROM models WHERE id=:m"), {"m": model})


def test_a_modelless_outside_agent_saves_and_needs_no_startup_repair(engine):
    """TASK-3185: an outside-agent identity has no endpoint; the API decides who may."""
    try:
        with engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO bot_profiles (slug, name, description, system_prompt, harness,
                    endpoint_id, default_model, requires_memory, voice_optimized, uses_tools,
                    uses_search, uses_home_assistant, created_at, updated_at)
                VALUES ('fixture-outside', 'Fixture', '', '', 'claude-code', NULL, 'stale',
                    true, false, false, false, false, now(), now())
            """))
            saved = conn.execute(text(
                "SELECT default_model, agent_backend FROM bot_profiles WHERE slug='fixture-outside'"
            )).one()
        assert tuple(saved) == (None, "claude-code")
        version = catalog._CATALOG_VERSION
        with engine.begin() as conn:
            conn.execute(text("COMMENT ON FUNCTION public.bot_profiles_check_model_endpoint() IS 'old'"))
        result = catalog.prepare_model_catalog_on_startup(engine)
        assert result["startup_path"] == "repair" and result["repaired_bots"] == []
        with engine.connect() as conn:
            assert conn.execute(text(_STAMP)).scalar_one() == version
        assert catalog.prepare_model_catalog_on_startup(engine)["startup_path"] == "read-only"
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM bot_profiles WHERE slug='fixture-outside'"))


def test_repair_accepts_a_key_reached_messages_candidate_for_a_legacy_chat_bot(engine):
    """TASK-3185 review: repair ranks only routes the bot can use, by their auth,
    so the subscription route (inserted first, lower id) can't shadow the key one."""
    with engine.begin() as conn:
        model = conn.execute(text("""
            INSERT INTO models (key, vendor, display_name, default_context_window)
            VALUES ('fixture-repair-model', 'anthropic', 'Fixture', 1000) RETURNING id
        """)).scalar_one()
        conn.execute(text("""
            INSERT INTO model_endpoints (model_id, access_path_id)
            SELECT :model, id FROM access_paths WHERE key = 'anthropic-oauth'
        """), {"model": model})
        endpoint = conn.execute(text("""
            INSERT INTO model_endpoints (model_id, access_path_id)
            SELECT :model, id FROM access_paths WHERE key = 'anthropic-api' RETURNING id
        """), {"model": model}).scalar_one()
        conn.execute(text("ALTER TABLE bot_profiles DISABLE TRIGGER bot_profiles_model_endpoint_check"))
        conn.execute(text("""
            INSERT INTO bot_profiles (slug, name, description, system_prompt, harness,
                endpoint_id, default_model, requires_memory, voice_optimized, uses_tools,
                uses_search, uses_home_assistant, created_at, updated_at)
            VALUES ('fixture-legacy-chat', 'Fixture', '', '', 'chat', NULL, 'fixture-repair-model',
                true, false, false, false, false, now(), now())
        """))
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE bot_profiles ENABLE TRIGGER bot_profiles_model_endpoint_check"))
    try:
        result = catalog.prepare_model_catalog_on_startup(engine)
        assert "fixture-legacy-chat" in result["repaired_bots"]
        with engine.connect() as conn:
            row = conn.execute(text(
                "SELECT harness, endpoint_id FROM bot_profiles WHERE slug='fixture-legacy-chat'"
            )).one()
        assert tuple(row) == ("chat", endpoint)
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM bot_profiles WHERE slug='fixture-legacy-chat'"))
            conn.execute(text("DELETE FROM model_endpoints WHERE model_id=:m"), {"m": model})
            conn.execute(text("DELETE FROM models WHERE id=:m"), {"m": model})


def test_a_modelless_bot_keeps_its_outside_agent_tags(engine, private_app_pg):
    """TASK-3185 review: neither a tag removal nor a profile save can leave a
    bot without a model unless it stays tagged external and inactive."""
    from llm_bawt.bot_tags.errors import TagConflict
    from llm_bawt.bot_tags.store import BotTagStore

    store = BotProfileStore(private_app_pg)
    store.upsert({"slug": "fixture-outside-tags", "name": "Fixture", "harness": "claude-code",
                  "endpoint_id": None, "tags": ["external", "inactive"]})
    try:
        with pytest.raises(TagConflict, match="has no model"):
            BotTagStore(engine).unassign("inactive", "fixture-outside-tags")
        with pytest.raises(ValueError, match="a model is required"):
            store.upsert({"slug": "fixture-outside-tags", "tags": ["external"]})
        with engine.connect() as conn:
            tags = sorted(conn.execute(text(
                "SELECT tag_slug FROM bot_profile_tags WHERE bot_slug='fixture-outside-tags'"
            )).scalars())
        assert tags == ["external", "inactive"]
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM bot_profile_tags WHERE bot_slug LIKE 'fixture-%'"))
            conn.execute(text("DELETE FROM bot_profiles WHERE slug LIKE 'fixture-%'"))
