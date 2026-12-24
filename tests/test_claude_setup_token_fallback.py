"""The Claude broker falls back to the long-lived setup-token (TASK-2768).

Hermetic: dummy tokens, no credential DB and no upstream calls.
"""
import hashlib
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.service.providers import claude_setup_token
from llm_bawt.service.routes.providers import router
from llm_bawt.service.usage import claude_oauth as oauth
from llm_bawt.service.usage.failed_refresh import FailedRefreshes
from llm_bawt.service.usage.rotating_login import PROACTIVE_BUFFER_S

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

    owner = oauth.login()
    monkeypatch.setattr(owner, "load", lambda: dict(state) if state else None)
    monkeypatch.setattr(owner, "_save", lambda _spent, bundle: state.update(bundle))
    monkeypatch.setattr(owner, "exchange", refresh)
    monkeypatch.setattr(oauth, "_rejected_access_sha256", None)
    stored = {"token": SETUP}
    monkeypatch.setattr(claude_setup_token, "setup_token", lambda: stored["token"])
    return state, calls, outcome, stored


def refused(bundle):
    raise RuntimeError("Claude OAuth refresh failed (400): invalid_grant")


def test_healthy_login_is_used_and_setup_token_ignored(login):
    result = oauth.get_inference_token()
    assert (result.token, result.state) == ("login-a", "ok")


def test_missing_login_falls_back(login):
    state, *_ = login
    state.clear()
    result = oauth.get_inference_token()
    assert (result.token, result.state) == (SETUP, "fallback")


def test_expired_login_with_failing_refresh_falls_back_but_usage_stays_stale(login):
    state, _calls, outcome, _ = login
    state["expiresAt"] = 1
    outcome["refresh"] = refused
    result = oauth.get_inference_token()
    assert (result.token, result.state) == (SETUP, "fallback")
    usage = oauth.get_access_token()
    assert (usage.token, usage.state) == ("login-a", "stale")


def test_refused_refresh_alone_keeps_a_working_login(login):
    """Review blocker: a proactive invalid_grant with time left on the bearer."""
    state, _calls, outcome, _ = login
    outcome["refresh"] = refused
    state["expiresAt"] = int(time.time() * 1000) + 15 * 60 * 1000  # inside the proactive window
    with pytest.raises(RuntimeError):
        oauth.login().refresh(buffer_s=PROACTIVE_BUFFER_S)
    assert oauth.get_inference_token().token == "login-a"
    # The setup-token itself is rejected: recovery must hand back the working login.
    recovered = oauth.get_inference_token(force_refresh=True, rejected_token_sha256=digest(SETUP))
    assert (recovered.token, recovered.state) == ("login-a", "ok")


def test_revoked_login_falls_back_after_its_bearer_is_rejected(login):
    _state, calls, outcome, _ = login
    outcome["refresh"] = refused
    # Revoked but not yet expired: the login still looks fine until a 401.
    assert oauth.get_inference_token().token == "login-a"
    recovered = oauth.get_inference_token(force_refresh=True, rejected_token_sha256=digest("login-a"))
    assert (recovered.token, recovered.state) == (SETUP, "fallback")
    assert calls == ["refresh-a"]
    # Later requests go straight to the fallback; no refresh retry per request.
    for _ in range(3):
        assert oauth.get_inference_token().token == SETUP
    assert calls == ["refresh-a"]


def test_digestless_force_falls_back_once_without_recording(login):
    """Review rounds 2-3: an older caller's force names no bearer."""
    _state, calls, outcome, _ = login
    outcome["refresh"] = refused
    recovered = oauth.get_inference_token(force_refresh=True)
    assert (recovered.token, recovered.state) == (SETUP, "fallback")
    assert calls == ["refresh-a"]
    # The guess isn't recorded: unrelated callers keep the login.
    assert oauth.get_inference_token().token == "login-a"


def test_late_retry_for_superseded_bearer_gets_the_newer_login(login):
    """Review round 3: A rejected after rotation to B; the retry names A."""
    state, calls, outcome, _ = login
    state.update(accessToken="login-b", refreshToken="refresh-b")
    outcome["refresh"] = refused
    retry = oauth.get_inference_token(force_refresh=True, rejected_token_sha256=digest("login-a"))
    assert (retry.token, retry.state) == ("login-b", "ok")
    assert calls == []
    assert oauth.get_inference_token().token == "login-b"


def test_direct_retry_without_digest_uses_a_refreshed_bearer(login):
    result = oauth.get_inference_token(force_refresh=True)
    assert (result.token, result.state) == ("login-b", "ok")


def test_digest_without_force_records_nothing(login):
    oauth.get_inference_token(rejected_token_sha256=digest("login-a"))
    assert oauth.get_inference_token().token == "login-a"


def test_rejected_fallback_with_rejected_login_has_nothing_new(login):
    _state, _calls, outcome, _ = login
    outcome["refresh"] = refused
    oauth.get_inference_token(force_refresh=True, rejected_token_sha256=digest("login-a"))
    again = oauth.get_inference_token(force_refresh=True, rejected_token_sha256=digest(SETUP))
    assert again.token == SETUP  # same bearer: the gateway keeps the real 401


def test_refresh_without_new_refresh_token_serves_the_new_bearer(login):
    """Review: a successful exchange that keeps the same refresh token."""
    _state, _calls, outcome, _ = login
    outcome["refresh"] = lambda bundle: {**bundle, "accessToken": "login-b"}
    result = oauth.get_inference_token(force_refresh=True, rejected_token_sha256=digest("login-a"))
    assert (result.token, result.state) == ("login-b", "ok")
    assert oauth.get_inference_token().token == "login-b"


def test_reconnect_switches_back_to_the_login(login):
    state, _calls, outcome, _ = login
    outcome["refresh"] = refused
    oauth.get_inference_token(force_refresh=True, rejected_token_sha256=digest("login-a"))
    assert oauth.get_inference_token().token == SETUP
    # Reconnect stores a fresh bundle.
    state.update(accessToken="login-new", refreshToken="refresh-new", expiresAt=hour_from_now())
    result = oauth.get_inference_token()
    assert (result.token, result.state) == ("login-new", "ok")


def test_without_setup_token_behavior_is_unchanged(login):
    state, _calls, outcome, stored = login
    stored["token"] = None
    outcome["refresh"] = refused
    recovered = oauth.get_inference_token(force_refresh=True, rejected_token_sha256=digest("login-a"))
    assert (recovered.token, recovered.state) == ("login-a", "ok")
    state["expiresAt"] = 1
    result = oauth.get_inference_token()
    assert (result.token, result.state) == ("login-a", "stale")
    state.clear()
    assert oauth.get_inference_token().state == "missing"


def test_broker_route_serves_the_fallback_uncached(login, monkeypatch):
    monkeypatch.setenv("BRIDGE_GATE_DEFAULT_ENFORCED", "0")  # route test, gate opted out (TASK-2369)
    monkeypatch.delenv("BRIDGE_CLAUDE_TOKEN_SECRET", raising=False)
    state, _calls, outcome, _ = login
    state["expiresAt"] = 1
    outcome["refresh"] = refused
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        resp = client.get("/v1/providers/claude/token")
    assert resp.json() == {"access_token": SETUP, "expires_at": None, "state": "fallback"}
    assert resp.headers["cache-control"] == "no-store"


def test_setup_token_probe_rejects_a_non_setup_token():
    account, detail = claude_setup_token.ClaudeSetupTokenAdapter._probe("sk-ant-api03-not-oauth")
    assert account is None and "setup-token" in detail


def test_a_dead_refresh_token_is_tried_once_until_the_login_changes(login):
    state, calls, outcome, _ = login
    state["expiresAt"] = 1
    outcome["refresh"] = refused
    for _ in range(3):
        assert oauth.get_inference_token().state == "fallback"
    assert calls == ["refresh-a"]
    # A reconnect stores a new refresh token.
    state["refreshToken"] = "refresh-new"
    outcome["refresh"] = lambda bundle: {**bundle, "accessToken": "login-b", "expiresAt": hour_from_now()}
    assert oauth.get_inference_token().token == "login-b"
    assert calls == ["refresh-a", "refresh-new"]


def test_a_passing_refresh_error_is_retried_after_a_short_wait(login, monkeypatch):
    state, calls, outcome, _ = login
    state["expiresAt"] = 1

    def down(_bundle):
        raise RuntimeError("Claude OAuth refresh failed (503): unavailable")

    outcome["refresh"] = down
    oauth.get_inference_token()
    oauth.get_inference_token()
    assert calls == ["refresh-a"]
    monkeypatch.setattr("llm_bawt.service.usage.failed_refresh.RETRY_SECONDS", 0)
    monkeypatch.setattr(oauth.login(), "_failed", FailedRefreshes())
    oauth.get_inference_token()
    oauth.get_inference_token()
    assert calls == ["refresh-a"] * 3
