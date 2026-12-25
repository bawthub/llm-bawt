"""Credential readers use stored connections; OpenAI/xAI no longer fall back to env."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from llm_bawt.media.clients.grok_media import GrokMediaClient
from llm_bawt.media.clients.openai_images import OpenAIImageClient
from llm_bawt.service import connection_secrets
from llm_bawt.service.providers import registry as provider_registry
from llm_bawt.service.providers.api_key import ApiKeyAdapter

_ENV_NAMES = (
    "XAI_API_KEY", "LLM_BAWT_XAI_API_KEY", "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY", "LLM_BAWT_ANTHROPIC_API_KEY",
)


class _StoredKey(ApiKeyAdapter):
    def __init__(self, key):  # no store/config needed for the resolver
        self._key = key

    def api_key(self):
        return self._key


@pytest.fixture
def stored(monkeypatch):
    """Patch the provider registry: ``stored({"xai": "rec"})`` sets records."""
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    calls: list[str] = []

    def install(records, *, broken=False):
        def get_adapter(_config, provider_id):
            calls.append(provider_id)
            if broken:
                raise RuntimeError("credential store down")
            return _StoredKey(records.get(provider_id))

        monkeypatch.setattr(provider_registry, "get_adapter", get_adapter)

        def read(_config, _kind, provider_id, _spec):
            calls.append(provider_id)
            if broken:
                raise connection_secrets.ConnectionUnavailable("store_unavailable")
            key = records.get(provider_id)
            return SimpleNamespace(secret={"api_key": key}) if key else None

        monkeypatch.setattr(connection_secrets, "read_connection", read)
        return calls

    return install


def _close(client):
    asyncio.run(client.close())


CONFIG = SimpleNamespace()


@pytest.mark.parametrize(
    ("client_cls", "provider_id", "env_name"),
    [
        (GrokMediaClient, "xai", "XAI_API_KEY"),
        (GrokMediaClient, "xai", "LLM_BAWT_XAI_API_KEY"),
        (OpenAIImageClient, "openai-api", "OPENAI_API_KEY"),
    ],
)
def test_media_client_prefers_stored_key_over_env(stored, monkeypatch, client_cls, provider_id, env_name):
    calls = stored({provider_id: "stored-key"})
    monkeypatch.setenv(env_name, "env-key")
    client = client_cls(config=CONFIG)
    try:
        assert client.api_key == "stored-key"
        assert calls == [provider_id]
    finally:
        _close(client)


@pytest.mark.parametrize(
    ("client_cls", "env_name"),
    [(GrokMediaClient, "LLM_BAWT_XAI_API_KEY"), (OpenAIImageClient, "OPENAI_API_KEY")],
)
@pytest.mark.parametrize("broken", [False, True])
def test_media_client_ignores_env_without_usable_record(stored, monkeypatch, client_cls, env_name, broken):
    stored({}, broken=broken)
    monkeypatch.setenv(env_name, "env-key")
    client = client_cls(config=CONFIG)
    try:
        assert client.api_key == ""
    finally:
        _close(client)


@pytest.mark.parametrize("client_cls", [GrokMediaClient, OpenAIImageClient])
def test_media_client_explicit_key_skips_lookup(stored, client_cls):
    calls = stored({"xai": "stored-key", "openai-api": "stored-key"})
    client = client_cls(api_key="explicit", config=CONFIG)
    try:
        assert client.api_key == "explicit"
        assert calls == []
    finally:
        _close(client)


@pytest.mark.parametrize("client_cls", [GrokMediaClient, OpenAIImageClient])
def test_media_client_without_any_key_is_empty(stored, client_cls):
    stored({})
    client = client_cls(config=CONFIG)
    try:
        assert client.api_key == ""
    finally:
        _close(client)


def test_media_registry_factory_resolves_stored_key(stored, monkeypatch):
    """The registry builds clients with no arguments; that path must still find the record."""
    from llm_bawt.media.clients import media_provider_registry

    stored({"xai": "stored-xai", "openai-api": "stored-openai"})
    monkeypatch.setattr("llm_bawt.utils.config.Config", lambda: CONFIG)
    for provider, expected in (("grok", "stored-xai"), ("openai", "stored-openai")):
        client = media_provider_registry.create_client(provider, "image")
        try:
            assert client.api_key == expected
        finally:
            _close(client)
