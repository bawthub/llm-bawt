"""TASK-3161: an unset maintenance_model is filled from a background-capable bot model."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_bawt.service import maintenance_default as md


@pytest.fixture(autouse=True)
def _fresh_cache():
    md.reset_cache()
    yield
    md.reset_cache()


class _Store:
    writes: list = []

    def __init__(self, _config):
        pass

    def set_value(self, *args):
        _Store.writes.append(args)


def _setup(monkeypatch, bots, defs, keys=None):
    _Store.writes = []
    monkeypatch.setattr(md, "_candidate_bots", lambda _c: bots)
    monkeypatch.setattr("llm_bawt.model_catalog.bot_model_ref", lambda _c, bot: bot.default_model)

    def resolve(_c, ref):
        if isinstance(defs.get(ref), Exception):
            raise defs[ref]
        return defs.get(ref)

    def api_key(_c, model_def):
        if model_def["auth_mechanism"] == "api-key" and not (keys or {}).get(model_def["access_path"]):
            raise ValueError("no key")
        return "k"

    bc = "llm_bawt.service.background_clients"
    monkeypatch.setattr(f"{bc}.resolve_background_model", resolve)
    monkeypatch.setattr(f"{bc}.factory_for", lambda _d: object())
    monkeypatch.setattr(f"{bc}.endpoint_api_key", api_key)
    monkeypatch.setattr("llm_bawt.runtime_settings.RuntimeSettingsStore", _Store)


def _bot(slug, model):
    return SimpleNamespace(slug=slug, default_model=model)


def test_subscription_bot_is_skipped_and_api_key_bot_is_stored(monkeypatch):
    _setup(monkeypatch,
           [_bot("a", "opus@claude-subscription"), _bot("b", "m@openrouter")],
           {"opus@claude-subscription": ValueError("oauth access path"),
            "m@openrouter": {"auth_mechanism": "api-key", "access_path": "openrouter"}},
           keys={"openrouter": "k"})
    assert md.ensure_default_maintenance_model(None) == "m@openrouter"
    assert _Store.writes == [("global", "*", "maintenance_model", "m@openrouter")]


def test_api_key_path_without_a_connected_key_does_not_qualify(monkeypatch):
    _setup(monkeypatch, [_bot("a", "m@openrouter")],
           {"m@openrouter": {"auth_mechanism": "api-key", "access_path": "openrouter"}})
    assert md.ensure_default_maintenance_model(None) is None
    assert _Store.writes == []


def test_local_no_auth_model_qualifies(monkeypatch):
    _setup(monkeypatch, [_bot("a", "llama@ollama")],
           {"llama@ollama": {"auth_mechanism": "none", "access_path": "ollama"}})
    assert md.ensure_default_maintenance_model(None) == "llama@ollama"


def test_miss_is_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(md, "find_background_model", lambda _c: calls.append(1))
    assert md.ensure_default_maintenance_model(None) is None
    assert md.ensure_default_maintenance_model(None) is None
    assert len(calls) == 1


def test_resolve_job_model_fills_only_maintenance_model(monkeypatch):
    from llm_bawt import runtime_settings as rs

    class Resolver:
        def __init__(self, **_k):
            pass

        def resolve(self, _key, fallback=None):
            return fallback

    monkeypatch.setattr(rs, "RuntimeSettingsResolver", Resolver)
    monkeypatch.setattr(md, "ensure_default_maintenance_model", lambda _c: "m@openrouter")
    assert rs.resolve_job_model(None, "maintenance_model") == "m@openrouter"
    assert rs.resolve_job_model(None, "extraction_model") is None
