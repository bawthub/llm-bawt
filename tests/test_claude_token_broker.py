from __future__ import annotations

from claude_code_bridge import _bridge_helpers as helpers


def test_no_broker_or_legacy_bundle_never_reads_deployment_env_token(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "retired-env-token")
    monkeypatch.setattr(helpers, "_fetch_broker_token", lambda **_kwargs: (None, None))
    monkeypatch.setattr(helpers, "_read_oauth_bundle", lambda _path: None)
    assert helpers._get_fresh_oauth_token() is None


def test_legacy_sdk_route_suppresses_inherited_oauth_env_when_no_token(monkeypatch):
    from claude_code_bridge import native_auth

    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "retired-env-token")
    monkeypatch.setattr(native_auth, "_get_fresh_oauth_token", lambda **_kwargs: None)
    assert native_auth.LegacyNativeRoute().env(
        force_refresh=False, gateway_base_url=None,
    )["CLAUDE_CODE_OAUTH_TOKEN"] == ""


def test_direct_turn_reads_broker_each_time_and_observes_rotation(monkeypatch):
    tokens = iter([("token-a", 1000), ("token-b", 2000)])
    calls: list[bool] = []

    def fake_fetch(*, force: bool = False, rejected_token_sha256=None):
        calls.append(force)
        return next(tokens)

    monkeypatch.setattr(helpers, "_fetch_broker_token", fake_fetch)

    assert helpers._get_fresh_oauth_token() == "token-a"
    assert helpers._get_fresh_oauth_token() == "token-b"
    assert calls == [False, False]


def test_confirmed_401_force_fetches_broker(monkeypatch):
    calls: list[bool] = []

    def fake_fetch(*, force: bool = False, rejected_token_sha256=None):
        calls.append(force)
        return "token-b", 2000

    monkeypatch.setattr(helpers, "_fetch_broker_token", fake_fetch)

    assert helpers._get_fresh_oauth_token(force_refresh=True) == "token-b"
    assert calls == [True]


def test_conditional_recovery_sends_digest_not_bearer(monkeypatch):
    import hashlib
    import httpx

    digest = hashlib.sha256(b"rejected-bearer").hexdigest()
    captured = []

    def get(url, **kwargs):
        captured.append((url, kwargs))
        return httpx.Response(200, json={"access_token": "current", "expires_at": 2000})

    monkeypatch.setenv("LLM_BAWT_API_URL", "http://app-fixture")
    monkeypatch.setenv("BRIDGE_CLAUDE_TOKEN_SECRET", "guard-fixture")
    monkeypatch.setattr(helpers.httpx, "get", get)
    assert helpers._fetch_broker_token(force=True, rejected_token_sha256=digest) == ("current", 2000)
    url, kwargs = captured[0]
    assert url == "http://app-fixture/v1/providers/claude/token"
    assert kwargs["params"] == {"force": "true", "rejected_token_sha256": digest}
    assert kwargs["headers"] == {"X-Bridge-Token": "guard-fixture"}
    assert "rejected-bearer" not in str(captured)


def test_oauth_route_retry_names_the_bearer_it_ran_on(monkeypatch):
    """TASK-2768: a forced retry sends the digest of the previous attempt's bearer."""
    import hashlib

    from claude_code_bridge import native_auth

    calls = []
    tokens = iter(["bearer-a", "bearer-b"])

    def fake_fetch(*, force=False, rejected_token_sha256=None):
        calls.append((force, rejected_token_sha256))
        return next(tokens), None

    monkeypatch.setattr(native_auth, "_fetch_broker_token", fake_fetch)
    route = native_auth.AnthropicOAuthRoute()
    assert route.env(force_refresh=False, gateway_base_url=None)["CLAUDE_CODE_OAUTH_TOKEN"] == "bearer-a"
    assert route.env(force_refresh=True, gateway_base_url=None)["CLAUDE_CODE_OAUTH_TOKEN"] == "bearer-b"
    assert calls == [(False, None), (True, hashlib.sha256(b"bearer-a").hexdigest())]


def test_legacy_route_retry_names_the_bearer_it_ran_on(monkeypatch):
    import hashlib

    from claude_code_bridge import native_auth

    calls = []

    def fake_fresh(*, force_refresh=False, rejected_token_sha256=None):
        calls.append((force_refresh, rejected_token_sha256))
        return "bearer-a"

    monkeypatch.setattr(native_auth, "_get_fresh_oauth_token", fake_fresh)
    route = native_auth.LegacyNativeRoute()
    route.env(force_refresh=False, gateway_base_url=None)
    route.env(force_refresh=True, gateway_base_url=None)
    assert calls == [(False, None), (True, hashlib.sha256(b"bearer-a").hexdigest())]


def test_fresh_token_forwards_the_digest_to_the_broker(monkeypatch):
    calls = []

    def fake_fetch(*, force=False, rejected_token_sha256=None):
        calls.append((force, rejected_token_sha256))
        return "token-b", 2000

    monkeypatch.setattr(helpers, "_fetch_broker_token", fake_fetch)
    assert helpers._get_fresh_oauth_token(force_refresh=True, rejected_token_sha256="d" * 64) == "token-b"
    assert calls == [(True, "d" * 64)]
