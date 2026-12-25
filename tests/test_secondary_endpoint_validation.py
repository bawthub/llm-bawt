"""TASK-2836: saving a bot's quota-fallback ``secondary_endpoint_id``."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from llm_bawt.model_catalog import AccessPath, ModelCatalog, ModelEndpoint, ModelIdentity
from llm_bawt.service.routes import bot_profile_validation as validation
from llm_bawt.service.routes import settings as settings_route
from llm_bawt.service.schemas_bots import BotProfilePatchRequest

OPUS = ModelIdentity(1, "opus", "anthropic", "Opus")
SONNET = ModelIdentity(2, "sonnet", "anthropic", "Sonnet")
GPT = ModelIdentity(3, "gpt", "openai", "GPT")
OAUTH = AccessPath(1, "anthropic-oauth", "anthropic", "anthropic-messages", None, "oauth")
CODEX = AccessPath(2, "openai-oauth", "openai", "responses", None, "oauth")
CHAT = AccessPath(3, "openai-api", "openai", "chat-completions", None, "api-key")


@pytest.fixture(autouse=True)
def _catalog(monkeypatch):
    catalog = ModelCatalog([
        ModelEndpoint(10, OPUS, OAUTH, "opus"),
        ModelEndpoint(11, SONNET, OAUTH, "sonnet"),
        ModelEndpoint(20, GPT, CODEX, "gpt"),
        ModelEndpoint(30, GPT, CHAT, "gpt"),
    ])
    service = SimpleNamespace(config=SimpleNamespace(ensure_model_catalog=lambda: catalog))
    monkeypatch.setattr(validation, "get_service", lambda: service)


def _save(harness, endpoint_id, secondary):
    payload = {"slug": "b", "harness": harness, "endpoint_id": endpoint_id,
               "secondary_endpoint_id": secondary}
    validation._validate_model_endpoint(payload)
    return payload


@pytest.mark.parametrize(("harness", "primary"), [("claude-code", 10), ("codex", 20)])
def test_a_claude_code_secondary_saves_for_eligible_primaries(harness, primary):
    assert _save(harness, primary, 11)["secondary_endpoint_id"] == 11


def test_none_clears_without_checks():
    assert _save("chat", 30, None)["secondary_endpoint_id"] is None


@pytest.mark.parametrize(("harness", "primary", "secondary", "fragment"), [
    ("claude-code", 10, 10, "differ"),
    ("codex", 20, 20, "differ"),
    ("codex", 20, 30, "not a Claude Code endpoint"),
    ("chat", 30, 11, "no quota fallback"),
    ("claude-code", 10, 999, ""),
])
def test_invalid_secondaries_are_rejected(harness, primary, secondary, fragment):
    with pytest.raises(HTTPException) as exc:
        _save(harness, primary, secondary)
    assert exc.value.status_code == 422
    assert fragment in str(exc.value.detail)


def _existing(harness):
    return SimpleNamespace(
        slug="b", name="B", description="", system_prompt="", prompt_override_id=None,
        requires_memory=True, voice_optimized=False, tts_mode=False, include_summaries=True,
        include_in_global_search=True, uses_tools=False, uses_search=False,
        uses_home_assistant=False, default_model="opus", harness=harness, endpoint_id=10,
        secondary_endpoint_id=11, color=None, cli_color=None, avatar=None, default_voice=None,
        nextcloud_config=None, agent_backend="claude-code", agent_backend_config={},
        house=None, house_pinned=False, updated_at=None)


def test_patch_keeps_the_secondary_within_a_harness_family():
    payload = settings_route._patch_payload(
        _existing("claude-code"), BotProfilePatchRequest(harness="claude-proxy"))
    assert payload["secondary_endpoint_id"] == 11


def test_patch_harness_change_clears_the_secondary():
    payload = settings_route._patch_payload(
        _existing("claude-code"), BotProfilePatchRequest(harness="codex", endpoint_id=20))
    assert payload["secondary_endpoint_id"] is None


def test_patch_harness_change_keeps_an_explicit_secondary():
    payload = settings_route._patch_payload(
        _existing("claude-code"),
        BotProfilePatchRequest(harness="codex", endpoint_id=20, secondary_endpoint_id=11))
    assert payload["secondary_endpoint_id"] == 11


def test_json_true_is_not_endpoint_one():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        BotProfilePatchRequest.model_validate({"secondary_endpoint_id": True})
    assert BotProfilePatchRequest.model_validate({"secondary_endpoint_id": 11}).secondary_endpoint_id == 11


def test_route_gate_checks_a_changed_secondary_credential():
    from llm_bawt.runtime_settings import ProfileRuntime
    from llm_bawt.service import profile_route_gate as gate

    class _Conn:
        def execute(self, _sql, params):
            key = {10: "anthropic-oauth", 11: "anthropic-api"}[params["endpoint_id"]]
            return SimpleNamespace(first=lambda: SimpleNamespace(key=key, auth_mechanism="api-key"))

    g = gate.ProfileRouteGate({"anthropic-oauth": {"connected": True}, "anthropic-api": None})
    gate_verdicts = {"anthropic-oauth": True, "anthropic-api": False}
    orig = gate.route_eligibility
    gate.route_eligibility = lambda key, *_: {"eligible": gate_verdicts[key], "reason": key}
    try:
        row = SimpleNamespace(endpoint_id=10, secondary_endpoint_id=11)
        with pytest.raises(gate.RouteIneligible):
            g.check(_Conn(), ProfileRuntime("agent", "codex", 10, None), row)
        # An unchanged secondary is never rechecked, like the primary.
        g.check(_Conn(), ProfileRuntime("agent", "codex", 10, 11), row)
    finally:
        gate.route_eligibility = orig
