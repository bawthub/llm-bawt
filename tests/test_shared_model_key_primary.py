"""A model key served by two harnesses must never poison other bots (TASK-2726).

Incident: a chat bot's request named the bare key of a model that another
harness also serves. It became the process-wide primary alias, and every
later request for any other bot resolved that alias without a harness and
failed with "Model reference ... is ambiguous" until the app restarted.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from llm_bawt.core.model_lifecycle import ModelLifecycleManager
from llm_bawt.model_catalog import (
    AccessPath,
    AmbiguousModelError,
    ModelCatalog,
    ModelEndpoint,
    ModelIdentity,
)
from llm_bawt.service.background_service import BackgroundService

SHARED = ModelIdentity(id=1, key="vendor-shared-flash", vendor="vendor", display_name="Shared")
AGENT = ModelIdentity(id=2, key="agent-model", vendor="anthropic", display_name="Agent")


def _path(pid: int, key: str, vendor: str, protocol: str) -> AccessPath:
    return AccessPath(id=pid, key=key, vendor=vendor, protocol=protocol,
                      base_url=None, auth_mechanism="api-key")


CATALOG = ModelCatalog([
    ModelEndpoint(id=10, model=SHARED, upstream_model_id="vendor/shared",
                  access_path=_path(1, "openrouter-anthropic", "openrouter", "anthropic-messages")),
    ModelEndpoint(id=11, model=SHARED, upstream_model_id="vendor/shared",
                  access_path=_path(2, "openrouter-chat", "openrouter", "chat-completions")),
    ModelEndpoint(id=12, model=AGENT, upstream_model_id="agent-model",
                  access_path=_path(3, "anthropic-oauth", "anthropic", "anthropic-messages")),
])
BOTS = {
    "chatty": SimpleNamespace(slug="chatty", harness="chat", endpoint_id=11),
    "proxied": SimpleNamespace(slug="proxied", harness="claude-proxy", endpoint_id=10),
    "agent": SimpleNamespace(slug="agent", harness="claude-code", endpoint_id=12),
}


class _Config(SimpleNamespace):
    def ensure_model_catalog(self):
        return CATALOG

    def resolve_model(self, ref, harness=None, default=None):
        return CATALOG.resolve(ref, harness=harness)

    def model_copy(self, deep=False):
        return self


def _service() -> BackgroundService:
    svc = BackgroundService.__new__(BackgroundService)
    svc._llm_bawt_cache = {}
    svc._chat_instance_lock = threading.Lock()
    svc._client_cache = {}
    svc._bg_client_cache = {}
    svc._bg_client_lock = threading.Lock()
    svc._session_model_overrides = {}
    svc._chat_build_key = None
    svc.config = _Config(defined_models={"models": {}})
    svc._model_lifecycle = ModelLifecycleManager.__new__(ModelLifecycleManager)
    lifecycle = svc._model_lifecycle
    lifecycle._model_lock = threading.RLock()
    lifecycle._current_client = None
    lifecycle._current_model_alias = None
    lifecycle._pending_model_switches = {}
    lifecycle._on_model_loaded = []
    lifecycle._on_model_unloaded = []
    lifecycle.get_model_info = lambda alias: {}
    return svc


def _build(svc, model, bot_id):
    def fake_instance(*, resolved_model_alias, **_kwargs):
        # BaseLLMBawt registers its alias as the process-wide primary.
        svc._model_lifecycle.register_client(resolved_model_alias, MagicMock())
        return SimpleNamespace(client=MagicMock(), memory=MagicMock(), _db_available=True, for_turn=MagicMock())

    with patch("llm_bawt.service.instance_manager.BotManager") as manager, \
            patch("llm_bawt.service.core.ServiceLLMBawt", side_effect=fake_instance) as cls:
        manager.return_value.get_bot.side_effect = BOTS.get
        svc._get_llm_bawt(model, bot_id, "user-a", local_mode=False)
    return cls.call_args.kwargs["resolved_model_alias"]


def test_bare_shared_key_resolves_to_the_bots_endpoint() -> None:
    assert _build(_service(), "vendor-shared-flash", "chatty") == "vendor-shared-flash@openrouter-chat"
    assert _build(_service(), "vendor-shared-flash", "proxied") == "vendor-shared-flash@openrouter-anthropic"


def test_bare_shared_key_never_becomes_an_ambiguous_primary() -> None:
    svc = _service()
    _build(svc, "vendor-shared-flash", "chatty")
    assert svc._model_lifecycle.current_model == "vendor-shared-flash@openrouter-chat"
    # Another bot's next turn still resolves.
    assert _build(svc, "agent-model@anthropic-oauth", "agent") == "agent-model@anthropic-oauth"


def test_unresolvable_previous_primary_does_not_fail_other_bots() -> None:
    svc = _service()
    svc._model_lifecycle._current_model_alias = "vendor-shared-flash"  # pre-fix state
    with pytest.raises(AmbiguousModelError):
        CATALOG.resolve("vendor-shared-flash")
    assert _build(svc, "agent-model@anthropic-oauth", "agent") == "agent-model@anthropic-oauth"
