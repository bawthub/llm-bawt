"""The Claude broker falls back to the long-lived setup-token (TASK-2768).

Hermetic: dummy tokens, no credential DB and no upstream calls.
"""
import hashlib
import time

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.service.providers import claude_setup_token
from llm_bawt.service.routes.providers import router
from llm_bawt.service.usage import claude_oauth as oauth

SETUP = "sk-ant-oat01-dummy-setup"


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def hour_from_now():
    return int(time.time() * 1000) + 3600000


@pytest.fixture
def login(monkeypatch):
    """A dummy login whose refresh outcome each test chooses."""
    state = {"accessToken": "login-a", "refreshToken": "refresh-a", "expiresAt": hour_from_now()}
    calls = []
    outcome = {"refresh": lambda bundle: {**bundle, "accessToken": "login-b", "refreshToken": "refresh-b"}}

    def refresh(bundle):
        calls.append(bundle["refreshToken"])
        return outcome["refresh"](bundle)

    monkeypatch.setattr(oauth, "_load", lambda: ({}, dict(state) if state else None))
    monkeypatch.setattr(oauth, "_save", lambda _raw, bundle, **_: state.update(bundle) or True)
    monkeypatch.setattr(oauth, "_record_refresh_outcome", lambda _error: None)
    monkeypatch.setattr(oauth, "_refresh_upstream", refresh)
    monkeypatch.setattr(oauth, "_dead_refresh_sha256", None)
    stored = {"token": SETUP}
    monkeypatch.setattr(claude_setup_token, "setup_token", lambda: stored["token"])
    return state, calls, outcome, stored


def rejected(bundle):
    raise oauth.RefreshRejected("Claude OAuth refresh failed (400): invalid_grant")


def test_healthy_login_is_used_and_setup_token_ignored(login):
    result = oauth.get_inference_token()
    assert (result.token, result.state) == ("login-a", "ok")


def test_missing_login_falls_back(login):
    state, *_ = login
    state.clear()
    assert (oauth.get_inference_token().token, oauth.get_inference_token().state) == (SETUP, "fallback")


def test_expired_login_with_failing_refresh_falls_back_but_usage_stays_stale(login):
    state, _calls, outcome, _ = login
    state["expiresAt"] = 1

    def outage(bundle):
        raise RuntimeError("Claude OAuth refresh failed (503): upstream down")

    outcome["refresh"] = outage
    result = oauth.get_inference_token()
    assert (result.token, result.state) == (SETUP, "fallback")
    usage = oauth.get_access_token()
    assert (usage.token, usage.state) == ("login-a", "stale")


def test_revoked_login_falls_back_after_one_rejected_refresh(login):
    _state, calls, outcome, _ = login
    outcome["refresh"] = rejected
    # Revoked but not yet expired: the login still looks fine until a 401.
    assert oauth.get_inference_token().token == "login-a"
    recovered = oauth.get_inference_token(force_refresh=True, rejected_token_sha256=digest("login-a"))
    assert (recovered.token, recovered.state) == (SETUP, "fallback")
    assert calls == ["refresh-a"]
    # The dead refresh token isn't retried; later requests go straight to the fallback.
    for _ in range(3):
        assert oauth.get_inference_token().token == SETUP
        assert oauth.get_inference_token(force_refresh=True, rejected_token_sha256=digest(SETUP)).token == SETUP
    assert calls == ["refresh-a"]


def test_legacy_force_without_digest_also_falls_back_on_rejected_refresh(login):
    _state, _calls, outcome, _ = login
    outcome["refresh"] = rejected
    assert oauth.get_inference_token(force_refresh=True).token == SETUP


def test_reconnect_switches_back_to_the_login(login):
    state, _calls, outcome, _ = login
    outcome["refresh"] = rejected
    oauth.get_inference_token(force_refresh=True, rejected_token_sha256=digest("login-a"))
    assert oauth.get_inference_token().token == SETUP
    # Reconnect stores a fresh bundle with a new refresh token.
    state.update(accessToken="login-new", refreshToken="refresh-new", expiresAt=hour_from_now())
    result = oauth.get_inference_token()
    assert (result.token, result.state) == ("login-new", "ok")


def test_without_setup_token_behavior_is_unchanged(login):
    state, _calls, outcome, stored = login
    stored["token"] = None
    outcome["refresh"] = rejected
    state["expiresAt"] = 1
    result = oauth.get_inference_token()
    assert (result.token, result.state) == ("login-a", "stale")
    state.clear()
    assert oauth.get_inference_token().state == "missing"


@pytest.mark.parametrize("status,error", [(400, oauth.RefreshRejected), (401, oauth.RefreshRejected),
                                          (403, oauth.RefreshRejected), (429, RuntimeError), (503, RuntimeError)])
def test_only_refusals_mark_the_refresh_token_dead(monkeypatch, status, error):
    monkeypatch.setattr(oauth.httpx, "post", lambda *_a, **_k: httpx.Response(status, text="nope"))
    with pytest.raises(RuntimeError) as raised:
        oauth._refresh_upstream({"refreshToken": "refresh-a", "scopes": []})
    assert type(raised.value) is error


def test_broker_route_serves_the_fallback(login, monkeypatch):
    monkeypatch.setenv("BRIDGE_GATE_DEFAULT_ENFORCED", "0")  # route test, gate opted out (TASK-2369)
    monkeypatch.delenv("BRIDGE_CLAUDE_TOKEN_SECRET", raising=False)
    state, *_ = login
    state["expiresAt"] = 1
    login[2]["refresh"] = rejected
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        body = client.get("/v1/providers/claude/token").json()
    assert body == {"access_token": SETUP, "expires_at": None, "state": "fallback"}


def test_setup_token_probe_rejects_a_non_setup_token():
    account, detail = claude_setup_token.ClaudeSetupTokenAdapter._probe("sk-ant-api03-not-oauth")
    assert account is None and "setup-token" in detail
