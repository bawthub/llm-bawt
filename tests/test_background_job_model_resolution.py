"""TASK-857: background job model resolution must not borrow a bot identity.

Regression: ``_get_background_client`` resolved the global job model AS nova
(``bot_id="nova"`` + nova's harness). Once nova became a ``claude-proxy``
agent, every job model resolved to ``type="claude-code"`` and the openai/grok
gate rejected it — summaries and extraction silently fell back to heuristics.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from llm_bawt.service.background_service import BackgroundService


def _make_service(model_def: dict | None, preferred: str = "grok-4.3") -> BackgroundService:
    svc = BackgroundService.__new__(BackgroundService)
    svc._bg_client_cache = {}
    import threading
    svc._bg_client_lock = threading.Lock()
    config = MagicMock()
    config.resolve_model = MagicMock(return_value=model_def)
    svc.config = config
    return svc


def _background_client(svc):
    """The job settings' model, resolved the way ``get_background_client`` does it."""
    preferred = svc._preferred_background_model()
    return svc._resolve_background_endpoint(preferred)[:2] if preferred else (None, None)


@pytest.fixture
def job_model(monkeypatch):
    monkeypatch.setattr(
        "llm_bawt.runtime_settings.resolve_job_model",
        lambda config, key: "grok-4.3" if key == "maintenance_model" else None,
    )


def test_resolves_with_chat_harness_and_no_bot(job_model):
    svc = _make_service({"type": "grok", "model_id": "grok-4.3", "model_key": "grok-4.3"})
    fake_client = MagicMock()
    with patch("llm_bawt.clients.grok_client.GrokClient", return_value=fake_client) as grok_cls, \
         patch("llm_bawt.service.instance_manager.BotManager") as bot_manager:
        client, alias = _background_client(svc)

    assert client is fake_client
    assert alias == "grok-4.3"
    # Resolved directly against the catalog with the plain-client harness…
    svc.config.resolve_model.assert_called_once_with("grok-4.3", harness="chat", default=None)
    # …and never through a bot identity.
    bot_manager.assert_not_called()
    grok_cls.assert_called_once()
    assert grok_cls.call_args.kwargs["model"] == "grok-4.3"


def test_cached_by_canonical_model_key(job_model):
    svc = _make_service({"type": "openai", "model_id": "gpt-x", "model_key": "gpt-x"})
    fake_client = MagicMock()
    with patch("llm_bawt.clients.openai_client.OpenAIClient", return_value=fake_client) as cls:
        first = _background_client(svc)
        second = _background_client(svc)
    assert first == (fake_client, "gpt-x") == second
    assert cls.call_count == 1


def test_alias_is_the_endpoint_ref_once_the_model_has_an_access_path(job_model):
    """TASK-1795: callers size budgets off this alias; a bare key is ambiguous
    once the model is on two access paths, and summaries fell to 6000 tokens."""
    from llm_bawt.memory.summarization_limits import UNKNOWN_MODEL_LIMITS, resolve_summarization_limits

    svc = _make_service({"type": "openai", "model_id": "up", "model_key": "shared",
                         "access_path": "path-a"})
    svc.config.get_model_context_window = lambda ref: {"shared@path-a": 1_000_000}[ref]
    with patch("llm_bawt.clients.openai_client.OpenAIClient", return_value=MagicMock()):
        first = _background_client(svc)
        cached = _background_client(svc)
    assert first[1] == cached[1] == "shared@path-a"
    assert resolve_summarization_limits(svc.config, first[1]) != UNKNOWN_MODEL_LIMITS


def test_agent_only_endpoint_still_rejected(job_model):
    """A model whose chat-harness type is not a plain client still falls back."""
    svc = _make_service({"type": "claude-code", "model_id": "x", "model_key": "x"})
    assert _background_client(svc) == (None, None)


def test_unknown_model_falls_back(job_model):
    svc = _make_service(None)
    assert _background_client(svc) == (None, None)


def test_no_job_model_configured(monkeypatch):
    monkeypatch.setattr("llm_bawt.runtime_settings.resolve_job_model", lambda c, k: None)
    svc = _make_service({"type": "grok"})
    assert _background_client(svc) == (None, None)
    svc.config.resolve_model.assert_not_called()


# --- summarize_session_with_client -------------------------------------------

def _session(text: str = "hello") -> Any:
    from llm_bawt.memory.summarization import Session
    return Session(
        session_id="s1",
        start_timestamp=0,
        end_timestamp=1,
        messages=[{"role": "user", "content": text, "timestamp": 0}],
        message_ids=["1"],
    )


def _render_stub(monkeypatch):
    resolver = MagicMock()
    resolver.render.return_value = "PROMPT"
    monkeypatch.setattr("llm_bawt.prompts.registry.PromptResolver", lambda cfg: resolver)
    return resolver


def test_summarize_with_client_happy_path(monkeypatch):
    from llm_bawt.memory.summarization import summarize_session_with_client
    _render_stub(monkeypatch)
    client = MagicMock()
    client.query.return_value = "  Summary: a real summary.  "
    assert summarize_session_with_client(_session(), client, config=None) == "Summary: a real summary."
    kwargs = client.query.call_args.kwargs
    from llm_bawt.memory.summarization_limits import SUMMARY_MAX_OUTPUT_TOKENS
    assert kwargs["max_tokens"] == SUMMARY_MAX_OUTPUT_TOKENS and kwargs["stream"] is False
    assert [m.role for m in kwargs["messages"]] == ["system", "user"]


def test_summarize_with_client_none_client():
    from llm_bawt.memory.summarization import summarize_session_with_client
    assert summarize_session_with_client(_session(), None) is None


def test_summarize_with_client_empty_reply_is_no_summary(monkeypatch):
    from llm_bawt.memory.summarization import summarize_session_with_client
    _render_stub(monkeypatch)
    client = MagicMock()
    client.query.return_value = "  "
    assert summarize_session_with_client(_session(), client) is None


@pytest.mark.parametrize("status", [None, 401, 404, 429, 500, 503])
def test_summarize_with_client_reports_an_unusable_model(monkeypatch, status):
    from llm_bawt.memory.summarization import SummaryModelUnavailable, summarize_session_with_client
    from llm_bawt.utils.provider_errors import ProviderError
    _render_stub(monkeypatch)
    client = MagicMock()
    client.query.side_effect = ProviderError("upstream down", status_code=status)
    with pytest.raises(SummaryModelUnavailable):
        summarize_session_with_client(_session(), client)


@pytest.mark.parametrize("status", [400, 413, 422])
def test_summarize_with_client_refused_text_is_no_summary(monkeypatch, status):
    from llm_bawt.memory.summarization import summarize_session_with_client
    from llm_bawt.utils.provider_errors import ProviderError
    _render_stub(monkeypatch)
    client = MagicMock()
    client.query.side_effect = ProviderError("too long", status_code=status)
    assert summarize_session_with_client(_session(), client) is None
