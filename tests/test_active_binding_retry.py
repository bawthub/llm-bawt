"""TASK-3484: a transient session-store failure must not drop a user turn."""
from types import SimpleNamespace

from llm_bawt.service.session_lifecycle import bridge_reset
from llm_bawt.service.session_lifecycle.bridge_reset import BridgeSessionResetMixin


class _Service(BridgeSessionResetMixin):
    ACTIVE_BINDING_RETRY_DELAYS = (0.0, 0.0)


def _llm(get_active):
    backend = SimpleNamespace(get_active_session=get_active,
                              get_session=lambda sid: None)
    return SimpleNamespace(
        bot=SimpleNamespace(agent_backend="claude-code", slug="bot-a"),
        user_id="user-a",
        history_manager=SimpleNamespace(_db_backend=backend),
    )


def _flaky(failures):
    calls = []

    def get_active(**_kw):
        calls.append(1)
        if len(calls) <= failures:
            raise RuntimeError("MCP tool sessions_get failed: source_unavailable")
        return {"id": "thread-1"}
    return get_active, calls


def test_retry_recovers_from_transient_lookup_failure(monkeypatch):
    monkeypatch.setattr(bridge_reset.time, "sleep", lambda _s: None)
    get_active, calls = _flaky(2)
    binding = _Service()._resolve_active_thread_binding(
        _llm(get_active), retry_transient=True)
    assert binding == {"thread_session_id": "thread-1"}
    assert len(calls) == 3


def test_default_does_not_retry_or_sleep(monkeypatch):
    monkeypatch.setattr(bridge_reset.time, "sleep",
                        lambda _s: (_ for _ in ()).throw(AssertionError("slept")))
    get_active, calls = _flaky(1)
    assert _Service()._resolve_active_thread_binding(_llm(get_active)) is None
    assert len(calls) == 1


def test_retry_gives_up_after_budget(monkeypatch):
    monkeypatch.setattr(bridge_reset.time, "sleep", lambda _s: None)
    get_active, calls = _flaky(99)
    assert _Service()._resolve_active_thread_binding(
        _llm(get_active), retry_transient=True) is None
    assert len(calls) == 3
