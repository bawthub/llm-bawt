"""Every Codex bot steers, and settings nothing reads are kept out of its config.

``codex_transport`` chose between app-server and ``codex exec`` until
TASK-3990 left app-server as the only one. Saved profiles may still carry it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from llm_bawt.agent_backends.codex import CodexBackend
from llm_bawt.service.routes import bot_profile_validation
from llm_bawt.steer_capabilities import IMAGES, NEXT, bot_steer_caps


@pytest.mark.parametrize("config", [{}, {"codex_transport": "exec"}, {"codex_transport": "app_server"}])
def test_every_codex_run_can_steer(config):
    caps = frozenset({NEXT, IMAGES})
    assert CodexBackend().steer_capabilities(config) == caps
    bot = SimpleNamespace(agent_backend="codex", agent_backend_config=config)
    assert bot_steer_caps(bot) == caps


def _validated(monkeypatch, backend, config):
    monkeypatch.setattr(bot_profile_validation, "_validate_model_endpoint", lambda payload: None)
    payload = {"slug": "bot", "bot_type": "agent", "agent_backend": backend,
               "agent_backend_config": config}
    bot_profile_validation._validate_profile_payload(payload)
    return payload["agent_backend_config"]


@pytest.mark.parametrize("backend", ["claude-code", "codex"])
def test_a_save_drops_retired_keys(monkeypatch, backend):
    saved = _validated(monkeypatch, backend, {"codex_transport": "exec", "timeout_seconds": 300, "effort": "high"})
    assert saved == {"effort": "high"}


@pytest.mark.parametrize("backend", ["claude-code", "codex"])
def test_profile_refuses_the_retired_skill_bundle(monkeypatch, backend):
    # TASK-2196: nothing reads it any more, so storing it would be a silent no-op.
    with pytest.raises(HTTPException) as refused:
        _validated(monkeypatch, backend, {"skill_bundle": "tenant"})
    assert refused.value.status_code == 400 and "no longer supported" in refused.value.detail
