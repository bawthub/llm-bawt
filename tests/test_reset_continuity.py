"""TASK-1203: one /new scope drives its summary, its seed and its receipt."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt.service.session_lifecycle.execution import NewSessionExecution
from llm_bawt.memory.history import effective_history_scope
from tests.service_stub import ServiceStub


def resolver(scope):
    return SimpleNamespace(resolve_scalar=lambda key: SimpleNamespace(
        value=scope if key == "history_scope" else None,
    ))


def test_effective_history_scope():
    assert effective_history_scope(resolver("summaries")) == "summaries"
    assert effective_history_scope(resolver(None)) == "inline+summaries"
    assert effective_history_scope(resolver("summaries"), "none") == "none"
    assert effective_history_scope(None, "inline") == "inline"
    with pytest.raises(ValueError):
        effective_history_scope(resolver("inline"), "everything")


@pytest.mark.parametrize("backend", ["claude-code", "codex"])
def test_seed_obeys_override_in_both_directions(monkeypatch, backend):
    from llm_bawt.service import history_seed

    built = Mock(return_value={"messages": [{"role": "user", "content": "carried"}]})
    monkeypatch.setattr(history_seed, "build_context_seed", built)
    binding = {"thread_session_id": "old"}

    on = SimpleNamespace(bot=SimpleNamespace(agent_backend=backend),
                         config_resolver=resolver("inline+summaries"))
    assert history_seed.maybe_build_session_seed(on, "fixture", "m", "/new", None, binding,
                                                 history_scope="none") == []
    built.assert_not_called()

    off = SimpleNamespace(bot=SimpleNamespace(agent_backend=backend), config_resolver=resolver("none"))
    assert history_seed.maybe_build_session_seed(off, "fixture", "m", "/new", None, binding,
                                                 history_scope="inline") == [
        {"role": "user", "content": "carried"}]
    assert built.call_args.kwargs["history_scope"] == "inline"
    assert history_seed.maybe_build_session_seed(off, "fixture", "m", "/new", None, binding) == []


def test_summarize_gate_obeys_override():
    from llm_bawt.service.session_lifecycle.bridge_reset import BridgeSessionResetMixin

    llm = SimpleNamespace(config_resolver=resolver("inline+summaries"),
                          history_manager=SimpleNamespace(_db_backend=None))
    summarize = BridgeSessionResetMixin._maybe_summarize_on_new
    # The override removes summaries before any backend is consulted.
    assert summarize(Mock(), llm, "fixture", "/new", history_scope="inline") is False
    assert summarize(Mock(), llm, "fixture", "/new", history_scope="none") is False


def counting_llm(scope):
    reads = []

    def resolve(key):
        reads.append(key)
        return SimpleNamespace(value=scope if key == "history_scope" else None)

    return SimpleNamespace(config_resolver=SimpleNamespace(resolve_scalar=resolve)), reads


def prepare(monkeypatch, llm, summarized=True):
    from llm_bawt.service import history_seed

    service = ServiceStub()
    seed = Mock(return_value=[])
    monkeypatch.setattr(history_seed, "maybe_build_session_seed", seed)
    service._maybe_summarize_on_new = Mock(return_value=summarized)
    request = SimpleNamespace(inter_bot_session_policy=None, inter_bot_typed_follow_up=False)
    prepared = NewSessionExecution.prepare_agent(
        service, llm, request, bot_id="fixture", user_prompt="/new", model_alias="m",
        thread_binding={"thread_session_id": "old"}, delivery_id="d",
        backend_name="claude-code", is_agent=False,
    )
    return prepared, service._maybe_summarize_on_new.call_args.kwargs["history_scope"], \
        seed.call_args.kwargs["history_scope"]


@pytest.mark.parametrize("scope,summarized,seeded", [
    ("summaries", False, "inline+summaries"),
    ("summaries", True, "summaries"),
    ("inline", False, "inline"),
    ("none", False, "none"),
])
def test_slow_summary_seeds_raw_turns_for_summaries_only(monkeypatch, scope, summarized, seeded):
    """TASK-1216: a summary still running past the bound must not drop the
    just-ended session from a summaries-only seed."""
    llm, _ = counting_llm(scope)
    prepared, summary_scope, seed_scope = prepare(
        monkeypatch, llm, summarized=summarized)
    assert summary_scope == scope
    assert seed_scope == prepared.history_scope == seeded


def test_bounded_summarize_reports_a_slow_summary(monkeypatch):
    """The real gate returns False when the summary outlasts its bound."""
    import threading
    from llm_bawt.service.session_lifecycle.bridge_reset import BridgeSessionResetMixin
    from llm_bawt.memory import summarization

    release = threading.Event()

    class Slow:
        def __init__(self, *a, **k):
            pass

        def summarize_thread(self, *a, **k):
            release.wait(5)
            return {}

    monkeypatch.setattr(summarization, "HistorySummarizer", Slow)
    llm = SimpleNamespace(config_resolver=resolver("summaries"),
                          history_manager=SimpleNamespace(_db_backend=object()))
    svc = SimpleNamespace(
        config=SimpleNamespace(resolve_summarization_job=lambda: {"model": "job-model"}),
        _get_background_client=lambda **k: (None, None))
    try:
        ok = BridgeSessionResetMixin._maybe_summarize_on_new(
            svc, llm, "fixture", "/new",
            thread_binding={"thread_session_id": "old-thread"}, timeout_s=0.2,
            history_scope="summaries")
        # The summary worker is still blocked, so False means the bound fired.
        assert ok is False and not release.is_set()
    finally:
        release.set()


def test_prepare_agent_ordinary_new_uses_the_bot_scope_once(monkeypatch):
    llm, reads = counting_llm("inline")
    prepared, summary_scope, seed_scope = prepare(monkeypatch, llm)
    assert summary_scope == seed_scope == prepared.history_scope == "inline"
    assert reads.count("history_scope") == 1


def test_prepare_agent_unresolvable_bot_scope_keeps_consumer_fallbacks(monkeypatch):
    llm, _ = counting_llm("legacy-garbage")
    prepared, summary_scope, seed_scope = prepare(monkeypatch, llm)
    assert summary_scope is seed_scope is prepared.history_scope is None


def test_continuity_receipt_records_the_scope_actually_used(monkeypatch):
    from llm_bawt.memory.session_continuity import SessionContinuity
    from llm_bawt.service import session_continuity

    record = Mock(return_value=True)
    monkeypatch.setattr(session_continuity, "get_storage", lambda: SimpleNamespace(engine="engine"))
    monkeypatch.setattr(SessionContinuity, "record", record)
    llm = SimpleNamespace(config=None, resolved_model_alias="m", config_resolver=resolver("inline+summaries"))
    session_continuity.record_session_continuity(
        llm, {"thread_session_id": "new"}, [], bot_id="fixture", user_id="owner", history_scope="none")
    assert record.call_args.args[3]["settings"]["history_scope"] == "none"
