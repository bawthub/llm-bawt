"""TASK-4679: the one web search setting, its API, and the model route of the deep search."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.model_catalog import AccessPath, ModelCatalog, ModelEndpoint, ModelIdentity, ModelNotFoundError
from llm_bawt.search import factory, settings
from llm_bawt.search.base import SearchProvider, SearchResult
from llm_bawt.search.credentials import SearchKey
from llm_bawt.service.routes import search_completion, search_settings
from llm_bawt.service.routes.service_auth import require_service_token


class Rows(dict):
    """The settings table, global scope only."""

    engine = object()

    def __bool__(self):
        return True

    def get_value(self, _scope, _id, key, default=None):
        return self.get(key, default)

    def set_value(self, _scope, _id, key, value):
        self[key] = value

    def set_values(self, writes):
        self.update({key: value for _, _, key, value in writes})

    def get_scope_settings(self, _scope, _id):
        return dict(self)


def _route(number: int, model: str, path: str, protocol: str = "chat-completions", auth: str = "api-key"):
    return ModelEndpoint(id=number, model=ModelIdentity(number, model, "acme", model),
                         access_path=AccessPath(number, path, "acme", protocol, None, auth), upstream_model_id=model)


CATALOG = ModelCatalog([_route(1, "cheap-model", "acme-chat"), _route(2, "twin", "acme-chat"), _route(3, "twin", "acme-eu"),
                        _route(4, "plan-model", "acme-oauth", "anthropic-messages", "oauth")])


def _resolve(ref, harness=None, default=None):
    try:
        return CATALOG.resolve(ref, harness=harness)
    except ModelNotFoundError:
        return default


@pytest.fixture
def api(monkeypatch):
    rows = Rows()
    config = SimpleNamespace(resolve_model=_resolve)
    monkeypatch.setattr(settings, "_store", lambda config: rows)
    monkeypatch.setattr(settings, "_noted", {})
    monkeypatch.setattr(search_settings, "RuntimeSettingsStore", lambda config: rows)
    monkeypatch.setattr(search_settings, "get_service", lambda: SimpleNamespace(config=config))
    monkeypatch.setattr(search_settings, "resolve_job_model",
                        lambda config, key: rows.get(key) or ("house-model" if key == "maintenance_model" else None))
    connected = {SearchProvider.BRAVE}
    for provider, about in factory.PROVIDERS.items():
        if about.credentials:
            monkeypatch.setitem(factory.PROVIDERS, provider, about._replace(
                credentials=lambda config, p=provider: SearchKey(value="k" if p in connected else None)))
    app = FastAPI()
    app.include_router(search_settings.router)
    app.dependency_overrides[require_service_token] = lambda: None
    client = TestClient(app)
    client.rows, client.config = rows, config
    return client


def _source(body: dict, name: str) -> dict:
    return next(one for one in body["providers"] if one["id"] == name)


def test_a_new_install_is_deep_and_lists_every_source(api):
    body = api.get("/v1/search/settings").json()
    assert (body["default_depth"], body["x_mode"], body["sort_model"], body["sort_model_in_use"]) == (
        "deep", "asked", "", "house-model")
    assert {one["id"] for one in body["providers"]} == {provider.value for provider in SearchProvider}
    assert _source(body, "brave") | {"description": "", "setup_url": ""} == {
        "id": "brave", "label": "Brave Search", "description": "", "setup_url": "", "needs_key": True, "paid": True,
        "connected": True, "enabled": True, "working": None, "last_error": None, "last_checked_at": None}
    assert _source(body, "feeds")["connected"] and not _source(body, "x")["connected"]


def test_a_write_changes_only_what_it_names(api):
    api.put("/v1/search/settings", json={"sources": {"brave": False}, "sort_model": "cheap-model"})
    body = api.put("/v1/search/settings", json={"default_depth": "quick", "sources": {"feeds": False}}).json()
    assert body["default_depth"] == "quick" and body["sort_model_in_use"] == "cheap-model"
    assert not _source(body, "brave")["enabled"] and not _source(body, "feeds")["enabled"]
    assert not factory.usable(api.config, SearchProvider.BRAVE)
    body = api.put("/v1/search/settings", json={"sources": {"brave": True}, "sort_model": ""}).json()
    assert _source(body, "brave")["enabled"] and not _source(body, "feeds")["enabled"]
    assert body["sort_model_in_use"] == "house-model"


@pytest.mark.parametrize("model", ["cheap-model@acme-chat", "twin@acme-eu"])
def test_the_model_picker_saves_a_model_on_one_route(api, model):
    assert api.put("/v1/search/settings", json={"sort_model": model}).json()["sort_model"] == model


@pytest.mark.parametrize("change", [
    {"default_depth": "deeper"}, {"x_mode": "always"}, {"sources": {"altavista": True}}, {"sources": {"x": True}},
    {"sort_model": "no-such-model"}, {"sort_model": "cheap-model@gone"}, {"sort_model": "twin"},
    {"sort_model": "plan-model@acme-oauth"}, {"unknown": 1},
])
def test_a_bad_write_changes_nothing(api, change):
    assert api.put("/v1/search/settings", json=change).status_code == 422
    assert not len(api.rows)


def test_testing_a_source_runs_one_search_and_records_how_it_went(api, monkeypatch):
    from llm_bawt.search import multi

    failing = [True]

    class Client:
        def find(self, query, **_):
            if failing[0]:
                raise RuntimeError("private detail")
            return [SearchResult(title="t", url="https://example.com", snippet="s")]

    monkeypatch.setattr(multi, "get_search_client", lambda *_a, **_k: Client())
    body = api.post("/v1/search/providers/brave/test").json()
    assert body["working"] is False and "private" not in body["last_error"] and body["last_checked_at"]
    failing[0] = False
    assert api.post("/v1/search/providers/brave/test").json()["working"] is True
    api.rows["web_search_status.brave"] = {"error": None, "at": "2020-01-01T00:00:00+00:00"}
    assert not api.post("/v1/search/providers/brave/test").json()["last_checked_at"].startswith("2020")

    assert api.post("/v1/search/providers/tavily/test").status_code == 409
    assert api.post("/v1/search/providers/altavista/test").status_code == 404


def test_a_save_and_a_source_test_reach_open_windows_with_the_settings(api, monkeypatch):
    from llm_bawt.search import multi

    sent, down = [], []

    class Stream:
        async def publish_global_config_event(self, event):
            if down:
                raise ConnectionError
            sent.append(event)

    monkeypatch.setattr(search_settings, "get_service",
                        lambda: SimpleNamespace(config=api.config, _redis_subscriber=Stream()))
    monkeypatch.setattr(multi, "get_search_client", lambda *_a, **_k: SimpleNamespace(
        find=lambda query, **_: [SearchResult(title="t", url="https://example.com", snippet="s")]))
    saved = api.put("/v1/search/settings", json={"default_depth": "quick"}).json()
    assert sent == [{"_type": "search_settings_changed", "settings": saved}]
    tested = api.post("/v1/search/providers/brave/test").json()
    assert len(sent) == 2 and _source(sent[1]["settings"], "brave") == tested and tested["working"] is True
    assert api.put("/v1/search/settings", json={"default_depth": "deeper"}).status_code == 422
    assert len(sent) == 2, "nothing was saved"
    down.append(True)
    assert api.put("/v1/search/settings", json={"default_depth": "deep"}).json()["default_depth"] == "deep"


def test_the_model_steps_use_the_search_model_and_their_own_schema(monkeypatch):
    seen = {}

    def complete(request, **options):
        seen.update(options, model=request.model)
        return SimpleNamespace(content="{}")

    monkeypatch.setattr("llm_bawt.service.routes.recall_completion.complete_utility", complete)
    monkeypatch.setattr(search_completion, "get_service", lambda: SimpleNamespace(config=None))
    monkeypatch.setattr(search_completion, "resolve_job_model", lambda config, key: {"web_search_model": "cheap"}[key])
    app = FastAPI()
    app.include_router(search_completion.router)
    client = TestClient(app)
    body = {"step": "sort", "system": "s", "prompt": "p", "usage_bot_id": "helper"}
    assert client.post("/v1/llm/search-complete", json=body).json() == {"content": "{}"}
    assert (seen["model"], seen["caller"], seen["bot_id"]) == ("cheap", "web_search", "helper")
    assert "findings" in seen["response_schema"]["properties"]
    assert client.post("/v1/llm/search-complete", json={**body, "step": "chat"}).status_code == 422
    assert client.post("/v1/llm/search-complete", json={**body, "prompt": "word " * 15_000}).status_code == 413
