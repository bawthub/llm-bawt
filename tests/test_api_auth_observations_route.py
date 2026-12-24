"""GET /v1/admin/auth-observations (TASK-2380)."""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.api_auth import wiring
from llm_bawt.api_auth.middleware import Observations
from llm_bawt.bawthub_auth.service_token import TokenCheck
from llm_bawt.service.routes import auth_observations, service_auth


def test_requires_service_bearer_and_returns_all_rows(monkeypatch):
    app = FastAPI()
    app.include_router(auth_observations.router)
    client = TestClient(app)
    obs = Observations()
    for i in range(3):
        obs.record(("anon", f"10.0.0.{i}", "curl", "GET", "/v1/bots"))
    monkeypatch.setattr(wiring, "OBSERVATIONS", obs)
    monkeypatch.setattr(wiring, "RESOLVER", SimpleNamespace(mode=lambda: "log"))

    monkeypatch.setattr(service_auth, "service_token_source",
                        lambda: SimpleNamespace(check=lambda header: TokenCheck.INVALID))
    assert client.get("/v1/admin/auth-observations").status_code == 401

    monkeypatch.setattr(service_auth, "service_token_source",
                        lambda: SimpleNamespace(check=lambda header: TokenCheck.OK))
    res = client.get("/v1/admin/auth-observations", headers={"Authorization": "Bearer x"})
    assert res.status_code == 200
    assert res.headers["cache-control"] == "no-store"
    body = res.json()
    assert body["mode"] == "log"
    assert sorted(r["key"][1] for r in body["rows"]) == ["10.0.0.0", "10.0.0.1", "10.0.0.2"]
    assert all(r["count"] == 1 for r in body["rows"])


@pytest.fixture
def admin(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from sqlmodel import SQLModel

    from llm_bawt.runtime_settings import RuntimeSettingsStore

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    store = RuntimeSettingsStore.__new__(RuntimeSettingsStore)
    store.engine = engine
    SQLModel.metadata.create_all(engine)
    monkeypatch.setattr(wiring.SETTINGS, "store", store)
    monkeypatch.setattr(service_auth, "service_token_source", lambda: SimpleNamespace(
        check=lambda header: TokenCheck.OK if header else TokenCheck.INVALID))
    app = FastAPI()
    app.include_router(auth_observations.router)
    return SimpleNamespace(client=TestClient(app), bearer={"Authorization": "Bearer x"})


def test_login_checks_change_only_with_the_service_token(admin):
    """TASK-3999: a bot's API key could switch the login checks off."""
    from llm_bawt.service.routes.settings import is_protected_setting_key

    write = {"api_auth_mode": "enforce", "mcp_auth_mode": "log", "api_auth_denylist": ["old-key"]}
    assert all(is_protected_setting_key(key) for key in write)
    assert admin.client.put("/v1/admin/api-auth", json=write).status_code == 401
    assert wiring.SETTINGS() == {}

    assert admin.client.put("/v1/admin/api-auth", json=write, headers=admin.bearer).status_code == 200
    assert wiring.SETTINGS() == write

    # One field leaves the others alone; null returns it to the env default.
    assert admin.client.put("/v1/admin/api-auth", json={"mcp_auth_mode": None},
                            headers=admin.bearer).status_code == 200
    assert wiring.SETTINGS() == {"api_auth_mode": "enforce", "api_auth_denylist": ["old-key"]}


@pytest.mark.parametrize("body", [{}, {"api_auth_mode": "of"}, {"api_auth_denylist": "x"}, {"other": 1}])
def test_a_bad_login_check_write_changes_nothing(admin, body):
    assert admin.client.put("/v1/admin/api-auth", json=body, headers=admin.bearer).status_code == 422
    assert wiring.SETTINGS() == {}
