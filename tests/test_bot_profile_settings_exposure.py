"""Bot profile responses carry bot settings only, never global connection rows (TASK-1415)."""

import asyncio
from types import SimpleNamespace

import pytest

import llm_bawt.bots as bots_module
from llm_bawt import runtime_settings
from llm_bawt.service.routes import settings

# Shape only; never a real secret.
_CONNECTION = {"account": "acct", "auth_method": "api_key", "secret_enc": "CIPHERTEXT-PLACEHOLDER",
               "status": "connected", "meta": {"label": "x"}}

_GLOBAL = {
    "provider_connection:anthropic-api": _CONNECTION,
    "integration_connection:radarr": _CONNECTION,
    "Provider_Connection:look-alike ": _CONNECTION,
    "ops_gate_environment:llm-bawt:abc": {"schema": 1, "evidence_json": "{}"},
    "nav_favorites": ["/tasks"],
    "home_audio": {"targets": []},
    "top_p": 0.7,                   # registered, not on Tuning
    "max_output_tokens": 4096,      # global-only registry key
    "history_scope": "inline+summaries",
}

_BOT = {
    "max_output_tokens": 2048,      # global-only: a bot row for it is ignored
    "history_scope": "summaries",   # bot override wins over global
    "custom_bot_key": "kept",       # explicit per-bot row stays visible
    "provider_connection:planted": _CONNECTION,
    "top_p": None,                  # empty: the global value applies
}


class _Store:
    engine = object()
    global_reads = 0

    def __init__(self, _config):
        pass

    def get_scope_settings(self, scope_type, scope_id):
        if scope_type == "global":
            _Store.global_reads += 1
            return dict(_GLOBAL)
        return dict(_BOT) if scope_id == "probe" else {}


@pytest.fixture
def service(monkeypatch):
    svc = SimpleNamespace(config=object(), _redis_subscriber=None)
    monkeypatch.setattr(runtime_settings, "RuntimeSettingsStore", _Store)
    monkeypatch.setattr(_Store, "global_reads", 0)
    bot = SimpleNamespace(settings={"temperature": 0.8, "integration_connection:yaml": _CONNECTION})
    monkeypatch.setattr(bots_module, "BotManager",
                        lambda _config: SimpleNamespace(get_bot=lambda _slug: bot))
    return svc


def _assert_safe(result):
    assert not any(key.strip().lower().startswith(("provider_connection:", "integration_connection:"))
                   for key in result)
    assert "secret_enc" not in repr(result)
    assert not any(key.startswith("ops_gate_environment:") for key in result)
    assert "nav_favorites" not in result and "home_audio" not in result


def test_effective_settings_drop_connection_records_and_global_app_config(service):
    result = settings._effective_bot_settings(service, "probe")

    _assert_safe(result)
    assert result["top_p"] == 0.7
    assert result["history_scope"] == "summaries"
    assert result["custom_bot_key"] == "kept"
    assert result["temperature"] == 0.8


def test_effective_settings_show_what_the_runtime_uses(service):
    result = settings._effective_bot_settings(service, "probe")
    assert result["max_output_tokens"] == 4096
    assert result["top_p"] == 0.7


def test_a_list_of_bots_reads_the_global_settings_once(service):
    shared = runtime_settings.RuntimeSettingsResolver(service.config)
    first = settings._effective_bot_settings(service, "probe", shared)
    other = settings._effective_bot_settings(service, "other", shared)
    assert first == settings._effective_bot_settings(service, "probe")
    assert "custom_bot_key" not in other and other["max_output_tokens"] == 4096
    assert _Store.global_reads == 2  # one for the list, one for the single lookup


def test_get_profile_route_returns_filtered_settings(service, monkeypatch):
    captured = {}
    profile = SimpleNamespace(slug="probe")
    monkeypatch.setattr(settings, "get_service", lambda: service)
    monkeypatch.setattr(settings, "get_bot_profile_store",
                        lambda _config: SimpleNamespace(engine=object(), get=lambda _slug: profile))
    monkeypatch.setattr(settings, "_profile_tags", lambda *_args: {})
    monkeypatch.setattr(settings, "last_choice_by_runtime", lambda _engine, _profile: {"chat": {"endpoint_id": 42}})
    monkeypatch.setattr(settings, "_to_profile_response",
                        lambda _profile, settings, tags=None, coming_ids=None: captured.setdefault(
                            "response", SimpleNamespace(settings=settings)))

    response = settings.get_bot_profile("probe")

    captured["settings"] = response.settings
    assert response.last_choice_by_runtime == {"chat": {"endpoint_id": 42}}
    _assert_safe(captured["settings"])
    assert captured["settings"]["top_p"] == 0.7


def test_profile_write_response_returns_filtered_settings(service, monkeypatch):
    captured = {}
    profile = SimpleNamespace(slug="probe", agent_backend="claude-code")
    store = SimpleNamespace(engine=object(), get=lambda slug: None,
                            upsert=lambda payload, *, guard, require_existing=False: profile)
    monkeypatch.setattr(settings, "get_service", lambda: service)
    monkeypatch.setattr(settings, "get_bot_profile_store", lambda _config: store)
    monkeypatch.setattr(settings, "_validate_profile_payload", lambda _payload: None)
    monkeypatch.setattr(settings.ProfileRouteGate, "for_payload",
                        classmethod(lambda cls, *_args: cls({})))
    monkeypatch.setattr(settings, "_reload_bot_registry", lambda: None)
    monkeypatch.setattr(settings, "_reload_service_model_catalog", lambda _service: None)
    monkeypatch.setattr(settings, "_invalidate_bot_instance_cache", lambda *_args: None)
    monkeypatch.setattr(settings, "_clear_session_model_overrides", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(settings, "_profile_tags", lambda *_args: {})
    monkeypatch.setattr(settings, "_to_profile_response",
                        lambda _profile, settings, tags=None, coming_ids=None: captured.setdefault("settings", settings))

    asyncio.run(settings._persist_bot_profile({"slug": "probe", "endpoint_id": 42}, create_only=False))

    _assert_safe(captured["settings"])
    assert captured["settings"]["custom_bot_key"] == "kept"


def test_a_talk_signing_secret_is_neither_shown_nor_accepted():
    from llm_bawt.runtime_settings import BotProfile
    from llm_bawt.service.schemas.bots import BotProfilePatchRequest, BotProfileUpsertRequest

    profile = BotProfile(slug="probe", name="Probe", description="", system_prompt="x", nextcloud_config={
        "bot_id": 12, "conversation_token": "room123", "secret": "synthetic-signing-secret"})
    response = settings._to_profile_response(profile, {})
    assert response.nextcloud_config == {"bot_id": 12, "conversation_token": "room123"}
    assert "synthetic-signing-secret" not in response.model_dump_json()
    for model in (BotProfilePatchRequest, BotProfileUpsertRequest):
        assert "nextcloud_config" not in model.model_fields
