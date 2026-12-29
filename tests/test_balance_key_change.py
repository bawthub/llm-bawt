"""Replacing a provider key clears the old key's balance anchor (TASK-3710)."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.service import usage as usage_registry
from llm_bawt.providers.api_key import ApiKeyAdapter
from llm_bawt.providers.base import ConnectionRecord
from llm_bawt.service.routes import providers as provider_routes
from llm_bawt.service.routes.service_auth import require_service_token
from llm_bawt.service.usage import usage_push
from llm_bawt.service.usage.adapters.anthropic_api import AnthropicApiUsageAdapter
from llm_bawt.service.usage.adapters.moonshot import MoonshotUsageAdapter


class FakeStore:
    def __init__(self, record: ConnectionRecord | None = None) -> None:
        self.record = record

    def load(self, provider: str) -> ConnectionRecord | None:
        return self.record if self.record and self.record.provider == provider else None

    def save(self, record: ConnectionRecord) -> None:
        self.record = record


class SampleKeyAdapter(ApiKeyAdapter):
    id = "sample-api"
    label = "Sample API"

    def _probe(self, key: str):
        return ("sample-account", None) if key.startswith("valid") else (None, "rejected")


def _adapter(record: ConnectionRecord | None = None) -> tuple[SampleKeyAdapter, FakeStore]:
    adapter = object.__new__(SampleKeyAdapter)
    adapter.config, adapter.store = None, FakeStore(record)
    return adapter, adapter.store


def _connected(key: str) -> ConnectionRecord:
    return ConnectionRecord(provider="sample-api", status="connected", secret={"api_key": key},
                            connected_at="2026-01-01T00:00:00+00:00")


def test_resaving_the_same_key_keeps_its_connection_time() -> None:
    adapter, store = _adapter(_connected("valid-one"))
    assert adapter.set_api_key(" valid-one ").ok
    assert store.record.connected_at == "2026-01-01T00:00:00+00:00"


def test_a_different_key_is_a_new_connection() -> None:
    adapter, store = _adapter(_connected("valid-one"))
    assert adapter.set_api_key("valid-two").ok
    assert store.record.connected_at is None  # the credential store stamps it now


@pytest.fixture
def balance_calls(monkeypatch):
    calls: list[tuple] = []
    monkeypatch.setitem(usage_registry._REGISTRY, "anthropic_api", AnthropicApiUsageAdapter())
    monkeypatch.setitem(usage_registry._REGISTRY, "moonshot", MoonshotUsageAdapter())
    monkeypatch.setattr(usage_registry, "clear_balance", lambda provider: calls.append(("clear", provider)))

    async def report(provider, *, force=False):
        calls.append(("read", provider, force))
        return usage_registry._REGISTRY[provider]._base(status="ok", available=True)

    async def publish(report):
        calls.append(("push", report.provider))
        return True

    monkeypatch.setattr(usage_registry, "get_usage", report)
    monkeypatch.setattr(usage_push, "publish_report", publish)
    return calls


@pytest.mark.asyncio
async def test_new_key_clears_the_anchor_and_pushes_a_fresh_report(balance_calls):
    await usage_registry.credential_saved("anthropic-api", key_changed=True)
    assert balance_calls == [("clear", "anthropic_api"), ("read", "anthropic_api", True), ("push", "anthropic_api")]


@pytest.mark.asyncio
async def test_same_key_keeps_the_anchor(balance_calls):
    await usage_registry.credential_saved("anthropic-api", key_changed=False)
    assert ("clear", "anthropic_api") not in balance_calls
    assert ("push", "anthropic_api") in balance_calls


@pytest.mark.asyncio
async def test_provider_reported_balance_is_reread_not_cleared(balance_calls):
    await usage_registry.credential_saved("moonshot", key_changed=True)
    assert balance_calls == [("read", "moonshot", True), ("push", "moonshot")]


@pytest.mark.asyncio
async def test_unrelated_connection_touches_no_balance(balance_calls):
    await usage_registry.credential_saved("anthropic-admin", key_changed=True)
    assert balance_calls == []


@pytest.mark.parametrize(("stored", "new", "changed"), [
    (None, "valid-one", True),
    ("valid-one", "valid-one", False),
    ("valid-one", "valid-two", True),
])
def test_connect_route_reports_whether_the_key_changed(monkeypatch, stored, new, changed):
    monkeypatch.setenv("BRIDGE_GATE_DEFAULT_ENFORCED", "0")
    adapter, _ = _adapter(_connected(stored) if stored else None)
    monkeypatch.setattr(provider_routes, "_adapter_or_404", lambda _provider_id: adapter)
    monkeypatch.setattr(provider_routes, "_background_model_after_connect", lambda: None)
    seen = []

    async def saved(connection_id, *, key_changed):
        seen.append((connection_id, key_changed))

    monkeypatch.setattr(usage_registry, "credential_saved", saved)
    app = FastAPI()
    app.include_router(provider_routes.router)
    app.dependency_overrides[require_service_token] = lambda: None
    response = TestClient(app).post("/v1/providers/sample-api/connect/api-key", json={"api_key": new})
    assert response.status_code == 200
    assert seen == [("sample-api", changed)]
