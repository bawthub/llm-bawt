"""Provider health aggregate flags endpoint providers (TASK-2104)."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.providers import base, registry
from llm_bawt.service.routes import providers as routes


class _Adapter:
    def __init__(self, id_, methods, state):
        self.id, self.label, self.auth_methods, self._state = id_, id_.title(), methods, state

    def health(self):
        return base.health_block(self._state)


def test_health_flags_endpoint_providers_and_reports_offline(monkeypatch):
    adapters = [_Adapter("ollama", ("endpoint",), "offline"), _Adapter("github", ("device_oauth",), "broken")]
    monkeypatch.setattr(routes, "all_adapters", lambda _config: adapters)
    monkeypatch.setattr(routes, "get_service", lambda: SimpleNamespace(config=None))
    app = FastAPI()
    app.include_router(routes.router)
    health = {p["id"]: p for p in TestClient(app).get("/v1/providers/health").json()["providers"]}
    assert health["ollama"]["endpoint"] is True and health["ollama"]["state"] == "offline"
    assert health["github"]["endpoint"] is False and health["github"]["state"] == "broken"


def test_health_is_complete_only_when_every_account_can_be_listed(monkeypatch):
    """TASK-4682: BawtHub deletes the check of an id missing from a complete list."""
    def unreadable():
        raise RuntimeError("database is starting")

    monkeypatch.setattr(routes, "all_adapters", lambda _config: [_Adapter("github", ("device_oauth",), "ok")])
    app = FastAPI()
    app.include_router(routes.router)
    for catalog, stored, expected in [
        (lambda: object(), True, True), (lambda: None, True, False),
        (lambda: object(), False, False), (unreadable, True, False),
    ]:
        config = SimpleNamespace(ensure_model_catalog=catalog)
        monkeypatch.setattr(registry, "CredentialStore", lambda _config, stored=stored: SimpleNamespace(available=stored))
        monkeypatch.setattr(routes, "get_service", lambda config=config: SimpleNamespace(config=config))
        assert TestClient(app).get("/v1/providers/health").json()["complete"] is expected


class _GuidedAdapter(_Adapter):
    """TASK-2728: a failing credential carries its own purpose and setup guide."""

    def __init__(self, id_, state):
        super().__init__(id_, ("api_key",), state)
        self.descriptor_calls = 0

    def descriptor(self):
        self.descriptor_calls += 1
        return {"id": self.id, "category": "deploy", "description": "Starts releases.",
                "credential_help": "Fine-grained token.", "setup_url": "https://example.com/new",
                "credential_label": "token", "connection": {"secret": "never"}, "health": {"state": "ok"}}


def test_failing_credential_reports_its_guide_and_healthy_one_skips_it(monkeypatch):
    expiring, fine = _GuidedAdapter("release", "warning"), _GuidedAdapter("search", "ok")
    monkeypatch.setattr(routes, "all_adapters", lambda _config: [expiring, fine])
    monkeypatch.setattr(routes, "get_service", lambda: SimpleNamespace(config=None))
    app = FastAPI()
    app.include_router(routes.router)
    health = {p["id"]: p for p in TestClient(app).get("/v1/providers/health").json()["providers"]}
    assert {k: health["release"][k] for k in ("category", "description", "credential_help", "setup_url")} == {
        "category": "deploy", "description": "Starts releases.",
        "credential_help": "Fine-grained token.", "setup_url": "https://example.com/new"}
    # Only guide fields: the provider's own health wins and nothing else leaks.
    assert health["release"]["state"] == "warning" and "connection" not in health["release"]
    assert "setup_url" not in health["search"] and fine.descriptor_calls == 0


def test_expiring_api_key_names_its_date():
    from datetime import datetime, timedelta, timezone

    from llm_bawt.providers.api_key_health import api_key_health

    soon = datetime.now(timezone.utc) + timedelta(days=3)
    record = base.ConnectionRecord(provider="release", status=base.STATUS_CONNECTED,
                                   meta={"expires_at": int(soon.timestamp() * 1000)})
    detail = api_key_health(record)["detail"]
    assert f"{soon:%b} {soon.day}, {soon.year}" in detail and "paste it in" in detail
