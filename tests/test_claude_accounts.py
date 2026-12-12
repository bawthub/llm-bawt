"""More than one Claude subscription (TASK-3033). All credentials are synthetic."""
from __future__ import annotations

import time

import pytest

from llm_bawt import claude_accounts
from llm_bawt.model_catalog import AccessPath, ModelCatalog, ModelEndpoint, ModelIdentity
from llm_bawt.service.usage import claude_oauth


def test_account_naming_round_trips():
    assert claude_accounts.provider_for_access_path("anthropic-oauth") == "claude"
    assert claude_accounts.provider_for_access_path("anthropic-oauth-2") == "claude-2"
    assert claude_accounts.access_path_for_provider("claude-12") == "anthropic-oauth-12"
    assert claude_accounts.label(3) == "Claude account 3"
    for not_an_account in ("anthropic-api", "anthropic-oauth-1", "anthropic-oauth-x", "", None):
        assert claude_accounts.account_number_for_access_path(not_an_account) is None
    for not_an_account in ("claude-setup-token", "claude-sub", "claude-1", "claude-02"):
        assert claude_accounts.account_number_for_provider(not_an_account) is None
    assert claude_accounts.is_extra_account_path("anthropic-oauth-2")
    assert not claude_accounts.is_extra_account_path("anthropic-oauth")


def _bundle(token, expires_ms):
    return {"accessToken": token, "refreshToken": f"r-{token}", "expiresAt": expires_ms}


@pytest.fixture
def two_accounts(monkeypatch):
    rows = {
        "claude": _bundle("first", int(time.time() * 1000) + 3_600_000),
        "claude-2": _bundle("second", 1),  # expired: must refresh on its own chain
    }
    refreshed = []

    def load_db(*, provider="claude"):
        return {}, rows.get(provider)

    def save(_raw, bundle, *, expect_refresh_token=None, provider="claude"):
        rows[provider] = bundle
        return True

    def upstream(bundle):
        refreshed.append(bundle["refreshToken"])
        return _bundle(bundle["accessToken"] + "+", int(time.time() * 1000) + 3_600_000)

    monkeypatch.setattr(claude_oauth, "_pending", {})
    monkeypatch.setattr(claude_oauth, "_load_db", load_db)
    monkeypatch.setattr(claude_oauth, "_save", save)
    monkeypatch.setattr(claude_oauth, "_refresh_upstream", upstream)
    monkeypatch.setattr(claude_oauth.credential_events, "record", lambda *a, **k: None)
    monkeypatch.setattr(claude_oauth, "_record_refresh_outcome", lambda *a, **k: None)
    return rows, refreshed


def test_each_account_has_its_own_token_and_refresh_chain(two_accounts, monkeypatch):
    rows, refreshed = two_accounts
    from llm_bawt.service.providers import claude_setup_token

    monkeypatch.setattr(claude_setup_token, "setup_token", lambda: "setup-token")

    assert claude_oauth.get_inference_token().token == "first"
    second = claude_oauth.get_inference_token(provider="claude-2")
    assert (second.token, second.state) == ("second+", "ok")
    assert refreshed == ["r-second"]  # only account 2's chain rotated
    assert rows["claude"]["accessToken"] == "first"
    assert claude_oauth.get_access_token(provider="claude-3").state == "missing"
    # The setup-token fallback belongs to the first account only.
    assert claude_oauth.get_inference_token(provider="claude-3").token is None


def _endpoint(eid, path_key):
    path = AccessPath(eid, path_key, "anthropic", "anthropic-messages", "https://api.anthropic.com", "oauth")
    model = ModelIdentity(1, "claude-opus-5-5", "anthropic", "Opus")
    return ModelEndpoint(eid, model, path, "claude-opus-5-5")


def test_bare_model_key_keeps_the_first_account():
    catalog = ModelCatalog([_endpoint(1, "anthropic-oauth"), _endpoint(2, "anthropic-oauth-2")])
    assert catalog.resolve_endpoint("claude-opus-5-5", harness="claude-code").id == 1
    pinned = catalog.resolve("claude-opus-5-5@anthropic-oauth-2", harness="claude-code")
    assert pinned["access_path"] == "anthropic-oauth-2"
    assert pinned["access_path_provider"] is None
    mapping = catalog.compatibility_mapping()
    assert mapping["claude-opus-5-5"]["endpoint_id"] == 1
    assert mapping["claude-opus-5-5@anthropic-oauth-2"]["endpoint_id"] == 2


def test_registry_owns_extra_account_paths(monkeypatch):
    from llm_bawt.service.providers import registry
    from llm_bawt.service import usage

    assert registry.access_path_billing_mode("anthropic-oauth-2") == "subscription"
    cls = registry._path_owner("anthropic-oauth-2")
    assert (cls.id, cls.label, cls.access_path_keys) == ("claude-2", "Claude account 2", ("anthropic-oauth-2",))
    assert registry._path_owner("anthropic-oauth") is registry.ClaudeAdapter
    adapter = usage.usage_adapter_for_access_path("anthropic-oauth-2")
    assert (adapter.provider, adapter.display_name) == ("claude-2", "Claude account 2")
    assert usage.usage_adapter_for_access_path("anthropic-oauth").provider == "claude"

    from llm_bawt.service.providers import claude_account_admin
    monkeypatch.setattr(claude_account_admin, "extra_account_numbers", lambda config=None: [2])
    built = []
    monkeypatch.setattr(registry, "claude_account_adapter", lambda n: (lambda cfg: built.append(n) or n))
    assert registry.get_adapter(object(), "claude-2") == 2
    assert registry.get_adapter(object(), "claude-3") is None  # not in the catalog


def test_bridge_routes_a_later_account_to_its_own_bearer(monkeypatch):
    from claude_code_bridge import native_auth

    calls = []

    def broker(**kwargs):
        calls.append(kwargs)
        return "bearer-2", None

    monkeypatch.setattr(native_auth, "_fetch_broker_token", broker)
    route = native_auth.resolve_native_route("anthropic-oauth-2", proxy_provider=None)
    assert isinstance(route, native_auth.AnthropicOAuthRoute)
    assert (route.access_path, route.gateway_suffix) == ("anthropic-oauth-2", "/account/2")
    env = route.env(force_refresh=False, gateway_base_url=None)
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "bearer-2"
    assert calls == [{"force": False, "rejected_token_sha256": None, "account": 2}]
    first = native_auth.resolve_native_route("anthropic-oauth", proxy_provider=None)
    assert first.gateway_suffix == ""
    with pytest.raises(native_auth.EndpointRouteError):
        native_auth.resolve_native_route("anthropic-oauth-2", proxy_provider="openrouter",
                                         access_path_provider="openrouter")


def test_account_2_credential_failure_points_recovery_at_account_2():
    from claude_code_bridge.send_errors import classify_terminal_error

    _, raw = classify_terminal_error(
        Exception("OAuth token has expired (401 authentication_error)"),
        direct_anthropic=True, subscription_provider="claude-2",
    )
    assert raw == {"error_code": "credential_expired", "provider": "claude-2"}
    _, raw = classify_terminal_error(Exception("OAuth token has expired (401 authentication_error)"))
    assert raw["provider"] == "claude"


def test_login_session_finishes_only_on_the_account_that_started_it():
    from pathlib import Path

    from llm_bawt.service.providers import claude_sub

    session = claude_sub._LoginSession("s-1", pid=0, fd=-1, config_dir=Path("/nonexistent"))
    session.provider_id = "claude-2"
    claude_sub._SESSIONS["s-1"] = session
    try:
        from llm_bawt.service.providers.claude import ClaudeAdapter

        first = object.__new__(ClaudeAdapter)
        result = first.complete_cli_login("s-1", "code")
        assert result.status == "error"
        assert claude_sub._SESSIONS.get("s-1") is session  # untouched for its owner
    finally:
        claude_sub._SESSIONS.pop("s-1", None)
