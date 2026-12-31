"""TASK-3734: one Ollama server gives every bot type its models, at the window it serves."""

import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import text

from llm_bawt.memory import model_catalog_migration as catalog
from llm_bawt.runtime_settings import BotProfileStore
from llm_bawt.service import dependencies, maintenance_default
from llm_bawt.service.ollama import routes as ollama_routes
from llm_bawt.providers import ollama
from llm_bawt.service.routes import model_catalog as routes

pytestmark = pytest.mark.integration


@pytest.fixture
def engine(private_app_pg, monkeypatch):
    engine = BotProfileStore(private_app_pg).engine
    catalog.ensure_model_catalog(engine)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM bot_profiles"))
        conn.execute(text("DELETE FROM models"))
        conn.execute(text("UPDATE access_paths SET base_url='http://box:11434/v1' WHERE key='ollama'"))
        conn.execute(text("UPDATE access_paths SET base_url='http://box:11434' WHERE key='ollama-anthropic'"))
        conn.execute(text("""
            INSERT INTO access_paths (key, vendor, protocol, base_url, auth_mechanism)
            VALUES ('hand-made', 'local', 'anthropic-messages', 'http://box:11434/', 'none'),
                   ('other-box', 'local', 'anthropic-messages', 'http://other:11434', 'none')
            ON CONFLICT (key) DO NOTHING
        """))
    monkeypatch.setattr(routes, "_engine", lambda: engine)
    monkeypatch.setattr(routes, "_refresh_catalog", lambda: None)
    monkeypatch.setattr(maintenance_default, "_reload_catalog", lambda _config: None)
    monkeypatch.setattr(dependencies, "get_model_catalog_engine", lambda _config: engine)
    monkeypatch.setattr(ollama, "_catalog_engine", lambda _config: engine)
    monkeypatch.setattr(ollama, "access_server", lambda *_: ("http://box:11434", {}))
    return engine


def _model(engine, key, window=1000):
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO models (key, vendor, display_name, default_context_window)
            VALUES (:key, 'local', :key, :window)
        """), {"key": key, "window": window})


def _endpoint(engine, key, access, upstream, **serving):
    with engine.begin() as conn:
        return conn.execute(text("""
            INSERT INTO model_endpoints (model_id, access_path_id, upstream_model_id, serving_config)
            SELECT m.id, a.id, :upstream, CAST(:serving AS jsonb) FROM models m, access_paths a
             WHERE m.key = :key AND a.key = :access RETURNING id
        """), {"key": key, "access": access, "upstream": upstream,
               "serving": json.dumps(serving)}).scalar_one()


def _bot(engine, slug, model, endpoint, harness="claude-proxy"):
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO bot_profiles (slug, name, description, system_prompt, harness, agent_backend,
                default_model, endpoint_id, requires_memory, voice_optimized, uses_tools, uses_search,
                uses_home_assistant, created_at, updated_at)
            VALUES (:slug, 'Fixture', '', '', :harness, 'claude-code', :model, :endpoint,
                true, false, false, false, false, now(), now())
        """), {"slug": slug, "model": model, "endpoint": endpoint, "harness": harness})


def _routes(engine, key):
    with engine.connect() as conn:
        return {row[0]: row for row in conn.execute(text("""
            SELECT a.key, e.id, e.upstream_model_id, e.serving_config,
                   COALESCE(e.context_window_override, m.default_context_window) AS "window"
              FROM model_endpoints e JOIN models m ON m.id = e.model_id
              JOIN access_paths a ON a.id = e.access_path_id WHERE m.key = :key
        """), {"key": key})}


@pytest.mark.parametrize("access", ["ollama", "ollama-anthropic"])
def test_saving_one_route_saves_both_and_deleting_one_deletes_both(engine, access):
    _model(engine, "m")
    saved = routes.put_endpoint("m", access, routes.EndpointWrite(upstream_model_id="m:7b"))
    rows = _routes(engine, "m")
    assert set(rows) == {"ollama", "ollama-anthropic"}
    assert {row[2] for row in rows.values()} == {"m:7b"}
    routes.delete_endpoint(saved["id"])
    assert _routes(engine, "m") == {}


def test_delete_refuses_while_a_bot_uses_the_other_route(engine):
    _model(engine, "m")
    saved = routes.put_endpoint("m", "ollama", routes.EndpointWrite(upstream_model_id="m:7b"))
    _bot(engine, "agent", "m", _routes(engine, "m")["ollama-anthropic"][1])
    with pytest.raises(HTTPException, match="agent"):
        routes.delete_endpoint(saved["id"])
    assert len(_routes(engine, "m")) == 2


def test_an_edit_reaches_the_other_route_and_leaves_what_it_did_not_change(engine):
    _model(engine, "m")
    routes.put_endpoint("m", "ollama", routes.EndpointWrite(upstream_model_id="m:7b"))
    routes.patch_endpoint("m", "ollama-anthropic", routes.EndpointPatch(context_window_override=5000))
    assert {row[4] for row in _routes(engine, "m").values()} == {5000}
    with engine.begin() as conn:
        conn.execute(text("UPDATE model_endpoints SET tool_support_override = 'native' WHERE id = :id"),
                     {"id": _routes(engine, "m")["ollama"][1]})
    routes.put_endpoint("m", "ollama-anthropic", routes.EndpointWrite(
        upstream_model_id="m:14b", context_window_override=5000, pricing={"input": 1}))
    with engine.connect() as conn:
        saved = {tuple(row) for row in conn.execute(text(
            "SELECT upstream_model_id, pricing ->> 'input', tool_support_override FROM model_endpoints"))}
    assert saved == {("m:14b", "1", "native"), ("m:14b", "1", None)}


@pytest.mark.parametrize("access,url", [("ollama", "http://new:11434/v1"), ("ollama-anthropic", "http://new:11434/")])
def test_a_new_server_address_reaches_both_routes(engine, access, url):
    protocol = "chat-completions" if access == "ollama" else "anthropic-messages"
    routes.put_access_path(access, routes.AccessPathWrite(
        vendor="local", protocol=protocol, base_url=url, auth_mechanism="none"))
    with engine.connect() as conn:
        assert dict(conn.execute(text(
            "SELECT key, base_url FROM access_paths WHERE key IN ('ollama', 'ollama-anthropic')")).all()) == {
                "ollama": "http://new:11434/v1", "ollama-anthropic": "http://new:11434"}


def test_other_providers_are_not_paired(engine):
    _model(engine, "m")
    routes.put_endpoint("m", "openai-api", routes.EndpointWrite(upstream_model_id="m"))
    assert set(_routes(engine, "m")) == {"openai-api"}


def test_startup_folds_the_same_server_and_no_bot_loses_its_model(engine):
    for key in ("solo", "both", "far"):
        _model(engine, key)
    solo = _endpoint(engine, "solo", "hand-made", "solo:7b")
    old = _endpoint(engine, "both", "hand-made", "both:7b")
    kept = _endpoint(engine, "both", "ollama-anthropic", "both:7b")
    _endpoint(engine, "both", "ollama", None, repo_id="", filename="")
    far = _endpoint(engine, "far", "other-box", "far:7b")
    _bot(engine, "a", "solo", solo)
    _bot(engine, "b", "both", old)
    _bot(engine, "c", "far", far)
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)
            VALUES ('global', '*', 'fixture_model', '"solo@hand-made"', now())
        """))
    result = ollama_routes.sync_routes(engine)
    assert result["folded"] == ["hand-made"]
    with engine.begin() as conn:
        bots = dict(conn.execute(text("SELECT slug, endpoint_id FROM bot_profiles")).all())
        setting = conn.execute(text("SELECT value_json FROM runtime_settings WHERE key='fixture_model'")).scalar_one()
        paths = set(conn.execute(text("SELECT key FROM access_paths")).scalars())
        conn.execute(text("DELETE FROM runtime_settings WHERE key='fixture_model'"))
    assert bots == {"a": solo, "b": kept, "c": far}
    assert setting == '"solo@ollama-anthropic"'
    assert "hand-made" not in paths and "other-box" in paths
    assert set(_routes(engine, "solo")) == {"ollama", "ollama-anthropic"}
    assert _routes(engine, "both")["ollama"][2] == "both:7b"
    assert ollama_routes.sync_routes(engine) == {"folded": [], "named": 0, "added": 0}


def _server(monkeypatch, shows, loaded):
    monkeypatch.setattr(ollama_routes, "loaded_windows", lambda *_: dict(loaded))

    def post(_url, json=None, **_):
        payload = shows.get(json["model"])
        if payload is None:
            raise ollama_routes.httpx.ConnectError("off")
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)

    monkeypatch.setattr(ollama_routes.httpx, "post", post)


def test_windows_drop_from_the_maximum_then_follow_the_server(engine, monkeypatch):
    big = {"model_info": {"q.context_length": 1_048_576}}
    shows = {"max:1": big, "chosen:1": big, "small:1": big, "ctx:1": {**big, "parameters": "num_ctx 65536"}}
    for name, window in {"max": 1_048_576, "chosen": 200_000, "small": 16_000, "ctx": 1_048_576, "off": 1_048_576}.items():
        _model(engine, name, window)
        _endpoint(engine, name, "ollama", f"{name}:1")
    ollama_routes.sync_routes(engine)
    _server(monkeypatch, shows, {})
    ollama_routes.settle_windows(object())

    def state(name):
        rows = _routes(engine, name).values()
        return {(row[4], row[3].get("context_estimated")) for row in rows}

    assert state("max") == {(32_768, True)}
    assert state("chosen") == {(200_000, True)}
    assert state("small") == {(16_000, False)}
    assert state("ctx") == {(65_536, False)}
    assert state("off") == {(1_048_576, None)}  # server silent: asked again next time

    _server(monkeypatch, shows, {"max:1": 65_536, "chosen:1": 65_536})
    ollama_routes.settle_windows(object())
    assert state("max") == state("chosen") == {(65_536, False)}


def test_a_model_that_also_runs_elsewhere_keeps_its_default(engine, monkeypatch):
    _model(engine, "shared", 1_048_576)
    _endpoint(engine, "shared", "ollama", "shared:1")
    _endpoint(engine, "shared", "openai-api", "shared")
    ollama_routes.sync_routes(engine)
    _server(monkeypatch, {"shared:1": {"model_info": {"q.context_length": 1_048_576}}}, {})
    ollama_routes.settle_windows(object())
    windows = {key: row[4] for key, row in _routes(engine, "shared").items()}
    assert windows == {"ollama": 32_768, "ollama-anthropic": 32_768, "openai-api": 1_048_576}


def test_an_access_running_a_different_model_is_not_folded(engine):
    _model(engine, "m")
    old = _endpoint(engine, "m", "hand-made", "m:7b-256k")
    _endpoint(engine, "m", "ollama-anthropic", "m:7b")
    _bot(engine, "a", "m", old)
    assert ollama_routes.sync_routes(engine)["folded"] == []
    with engine.connect() as conn:
        assert conn.execute(text("SELECT endpoint_id FROM bot_profiles")).scalar_one() == old
    assert _routes(engine, "m")["hand-made"][2] == "m:7b-256k"


def test_a_routes_own_smaller_window_is_kept(engine, monkeypatch):
    big = {"model_info": {"q.context_length": 1_048_576}}
    for name in ("capped", "shared", "edited"):
        _model(engine, name, 1_048_576)
        _endpoint(engine, name, "ollama", f"{name}:1")
    _endpoint(engine, "shared", "openai-api", "shared")
    ollama_routes.sync_routes(engine)
    with engine.begin() as conn:
        conn.execute(text("UPDATE model_endpoints SET context_window_override = 8000 WHERE id = :id"),
                     {"id": _routes(engine, "capped")["ollama-anthropic"][1]})
    shows = {f"{name}:1": big for name in ("capped", "shared", "edited")}

    def windows(name):
        return {key: row[4] for key, row in _routes(engine, name).items()}

    _server(monkeypatch, shows, {})
    ollama_routes.settle_windows(object())
    assert windows("capped") == {"ollama": 32_768, "ollama-anthropic": 8_000}
    with engine.begin() as conn:
        conn.execute(text("UPDATE models SET default_context_window = 16000 WHERE key = 'edited'"))

    _server(monkeypatch, shows, dict.fromkeys(shows, 65_536))
    ollama_routes.settle_windows(object())
    assert windows("capped") == {"ollama": 65_536, "ollama-anthropic": 8_000}
    assert windows("shared") == {"ollama": 65_536, "ollama-anthropic": 65_536, "openai-api": 1_048_576}
    assert windows("edited") == {"ollama": 16_000, "ollama-anthropic": 16_000}


@pytest.mark.parametrize("save", ["put", "patch"])
def test_a_cap_equal_to_the_estimate_is_still_a_choice(engine, monkeypatch, save):
    _model(engine, "m", 1_048_576)
    routes.put_endpoint("m", "ollama", routes.EndpointWrite(upstream_model_id="m:1"))
    shows = {"m:1": {"model_info": {"q.context_length": 1_048_576}}}
    _server(monkeypatch, shows, {})
    ollama_routes.settle_windows(object())
    if save == "put":
        row = _routes(engine, "m")["ollama"]
        routes.put_endpoint("m", "ollama", routes.EndpointWrite(
            endpoint_id=row[1], upstream_model_id="m:1", serving_config=row[3], context_window_override=32_768))
    else:
        routes.patch_endpoint("m", "ollama", routes.EndpointPatch(context_window_override=32_768))
    _server(monkeypatch, shows, {"m:1": 65_536})
    ollama_routes.settle_windows(object())
    assert {key: row[4] for key, row in _routes(engine, "m").items()} == {"ollama": 32_768, "ollama-anthropic": 32_768}
