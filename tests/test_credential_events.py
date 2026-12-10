"""Provider credential audit and single alert (TASK-2974)."""
from __future__ import annotations

from llm_bawt.service.usage import credential_events


def _capture(monkeypatch):
    events, alerts = [], []
    monkeypatch.setattr(credential_events, "_write_event",
                        lambda provider, change, **kw: events.append((provider, change, kw)))

    class _Now:
        def __init__(self, target, args, **_):
            self.target, self.args = target, args

        def start(self):
            alerts.append(self.args)

    monkeypatch.setattr(credential_events.threading, "Thread", _Now)
    monkeypatch.setattr(credential_events, "_alerted", set())
    return events, alerts


def test_failure_alerts_once_until_credential_works_again(monkeypatch):
    events, alerts = _capture(monkeypatch)

    credential_events.record("openai_chatgpt", credential_events.EXPIRED, actor_type="bot", actor_id="b")
    credential_events.record("codex", credential_events.EXPIRED)
    credential_events.record("codex", credential_events.REFRESH_FAILED)
    assert alerts == [("codex", "expired")]

    credential_events.record("codex", credential_events.CONNECTED, actor_type="user", actor_id=None)
    credential_events.record("codex", credential_events.EXPIRED)
    assert alerts == [("codex", "expired"), ("codex", "expired")]
    assert [e[:2] for e in events] == [("codex", "expired")] * 2 + [
        ("codex", "refresh_failed"), ("codex", "connected"), ("codex", "expired")]


def test_providers_alert_independently(monkeypatch):
    _, alerts = _capture(monkeypatch)
    credential_events.record("claude", credential_events.REFRESH_FAILED)
    credential_events.record("codex", credential_events.EXPIRED)
    assert alerts == [("claude", "refresh_failed"), ("codex", "expired")]


def test_audit_failure_never_raises(monkeypatch):
    _, alerts = _capture(monkeypatch)

    def boom(*_a, **_k):
        raise RuntimeError("db down")

    monkeypatch.setattr(credential_events, "_write_event", boom)
    credential_events.record("claude", credential_events.REFRESHED)
    assert alerts == []
