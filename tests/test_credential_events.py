"""Provider credential audit and single alert (TASK-2974)."""
from __future__ import annotations

from llm_bawt.providers import credential_events


def _capture(monkeypatch):
    events, alerts = [], []
    monkeypatch.setattr(credential_events, "_write_event",
                        lambda provider, change, **kw: events.append((provider, change, kw)))

    monkeypatch.setattr(credential_events, "_alert", lambda provider, change: alerts.append((provider, change)))
    # Run the background delivery inline so the test sees it.
    monkeypatch.setattr(credential_events, "_dispatch",
                        lambda p, c, write, alert, actor: credential_events._deliver(p, c, write, alert, actor))
    monkeypatch.setattr(credential_events, "_alerted", set())
    return events, alerts


def test_failure_alerts_once_until_credential_works_again(monkeypatch):
    events, alerts = _capture(monkeypatch)

    credential_events.record("openai_chatgpt", credential_events.EXPIRED, actor_type="bot", actor_id="b")
    credential_events.record("codex", credential_events.EXPIRED)
    credential_events.record("codex", credential_events.REFRESH_FAILED)
    credential_events.record("codex", credential_events.REFRESH_FAILED)  # the next request's
    assert alerts == [("codex", "expired")]

    credential_events.record("codex", credential_events.CONNECTED, actor_type="user", actor_id=None)
    credential_events.record("codex", credential_events.EXPIRED)
    assert alerts == [("codex", "expired"), ("codex", "expired")]
    assert [e[:2] for e in events] == [
        ("codex", "expired"), ("codex", "refresh_failed"), ("codex", "connected"), ("codex", "expired")]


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


def test_undelivered_alert_rearms(monkeypatch):
    import asyncio as _asyncio

    from llm_bawt.houses import fallback as house_fallback

    monkeypatch.setattr(credential_events, "_alerted", {"codex"})

    async def not_sent(**_kw):
        return {"result": "not_configured"}

    monkeypatch.setattr(house_fallback, "push_system_notice", not_sent)
    credential_events._alert("codex", credential_events.EXPIRED)
    assert "codex" not in credential_events._alerted

    async def deduped(**_kw):
        return {"result": "suppressed:dedupe"}

    credential_events._alerted.add("codex")
    monkeypatch.setattr(house_fallback, "push_system_notice", deduped)
    credential_events._alert("codex", credential_events.EXPIRED)
    assert "codex" not in credential_events._alerted

    async def sent(**_kw):
        return {"result": "sent"}

    credential_events._alerted.add("codex")
    monkeypatch.setattr(house_fallback, "push_system_notice", sent)
    credential_events._alert("codex", credential_events.EXPIRED)
    assert "codex" in credential_events._alerted
    assert _asyncio  # keep import used
