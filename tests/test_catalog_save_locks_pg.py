"""TASK-3767: a catalog save on a current catalog takes no exclusive table locks."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sqlalchemy import event, text

from llm_bawt.memory import model_catalog_migration as catalog
from llm_bawt.runtime_settings import BotProfileStore
from llm_bawt.service import dependencies
from llm_bawt.service.routes import model_catalog as routes
from llm_bawt.service.routes import models

pytestmark = pytest.mark.integration
MODEL = "fixture-save-model"


@pytest.fixture
def engine(private_app_pg, monkeypatch):
    engine = BotProfileStore(private_app_pg).engine
    catalog.ensure_model_catalog(engine)
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO models (key, vendor, display_name, default_context_window)
            VALUES (:key, 'test', 'Fixture', 1000)
        """), {"key": MODEL})
    service = SimpleNamespace(
        config=Mock(), _load_available_models=Mock(), invalidate_model_catalog=Mock(return_value=0),
        _available_models=[], _default_model=None,
    )
    monkeypatch.setattr(models, "get_service", lambda: service)
    monkeypatch.setattr(dependencies, "get_model_catalog_engine", lambda _config: engine)
    monkeypatch.setattr(routes, "_engine", lambda: engine)
    yield engine
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM models WHERE key=:key"), {"key": MODEL})


def _upstream(engine):
    with engine.connect() as conn:
        return conn.execute(text("""
            SELECT e.upstream_model_id FROM model_endpoints e JOIN models m ON m.id = e.model_id
             WHERE m.key = :key
        """), {"key": MODEL}).scalar_one()


def test_endpoint_save_succeeds_while_a_turn_reads_the_catalog(engine):
    def short_lock_wait(conn, *_):
        conn.exec_driver_sql("SET LOCAL lock_timeout = '2s'")

    with engine.begin() as reader:
        # What any running turn holds; only an exclusive lock conflicts with it.
        reader.execute(text("LOCK TABLE models, model_endpoints, access_paths, bot_profiles IN ACCESS SHARE MODE"))
        event.listen(engine, "begin", short_lock_wait)
        try:
            saved = routes.put_endpoint(MODEL, "openai-api", routes.EndpointWrite(upstream_model_id="served"))
        finally:
            event.remove(engine, "begin", short_lock_wait)
    assert saved["upstream_model_id"] == "served" and _upstream(engine) == "served"


def test_endpoint_save_still_repairs_a_catalog_that_needs_it(engine):
    with engine.begin() as conn:
        conn.execute(text("UPDATE access_paths SET base_url='http://box:11434/v1' WHERE key='ollama'"))
        conn.execute(text("UPDATE access_paths SET base_url=NULL WHERE key='ollama-anthropic'"))
    try:
        routes.put_endpoint(MODEL, "openai-api", routes.EndpointWrite(upstream_model_id="served"))
        with engine.connect() as conn:
            assert catalog._catalog_ready(conn)
            assert conn.execute(text(
                "SELECT base_url FROM access_paths WHERE key='ollama-anthropic'"
            )).scalar_one() == "http://box:11434"
    finally:
        with engine.begin() as conn:
            conn.execute(text("UPDATE access_paths SET base_url=NULL WHERE key IN ('ollama', 'ollama-anthropic')"))


def test_ollama_url_alone_triggers_the_repair(engine):
    with engine.begin() as conn:
        conn.execute(text("UPDATE access_paths SET base_url='http://box:11434/v1' WHERE key='ollama'"))
        conn.execute(text("UPDATE access_paths SET base_url=NULL WHERE key='ollama-anthropic'"))
    try:
        assert catalog.ensure_model_catalog(engine)["startup_path"] == "repair"
        assert catalog.ensure_model_catalog(engine)["startup_path"] == "read-only"
    finally:
        with engine.begin() as conn:
            conn.execute(text("UPDATE access_paths SET base_url=NULL WHERE key IN ('ollama', 'ollama-anthropic')"))


def test_deleting_a_model_clears_it_as_a_quota_fallback(engine, private_app_pg):
    fallback = routes.put_endpoint(MODEL, "openai-api", routes.EndpointWrite(upstream_model_id="served"))["id"]
    BotProfileStore(private_app_pg).upsert({
        "slug": "fallback-probe", "name": "Probe", "description": "", "system_prompt": "x",
        "secondary_endpoint_id": fallback})
    try:
        assert routes.delete_catalog_model(MODEL)["ok"]
        with engine.connect() as conn:
            assert conn.execute(text("SELECT secondary_endpoint_id FROM bot_profiles"
                                     " WHERE slug='fallback-probe'")).scalar_one() is None
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM bot_profiles WHERE slug='fallback-probe'"))
