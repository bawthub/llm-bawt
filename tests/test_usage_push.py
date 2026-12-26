"""TASK-3179: usage moves are pushed to windows, never refetched at turn end."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from llm_bawt.service import usage as usage_mod
from llm_bawt.service.usage import balance as balance_mod
from llm_bawt.service.usage import usage_push
from llm_bawt.service.usage.canonical import ProviderUsage, UsageBalance, UsageLimit


def _adapter(mode: str | None, provider: str = "acme"):
    return SimpleNamespace(provider=provider, balance_mode=mode)


def _report(**overrides) -> ProviderUsage:
    fields = dict(provider="acme", display_name="Acme", kind="balance", status="ok", available=True,
                  fetched_at=1_700_000_000, balance_supported=True,
                  balance=UsageBalance(amount_usd=None, remaining_usd=12.5, used_usd=None, as_of=None,
                                       source="provider_reported"))
    fields.update(overrides)
    return ProviderUsage(**fields)


class _Subscriber:
    def __init__(self):
        self.events = []

    async def publish_global_config_event(self, event):
        self.events.append(event)
        return "1-0"


@pytest.fixture
def subscriber(monkeypatch):
    from llm_bawt.service import dependencies

    sub = _Subscriber()
    monkeypatch.setattr(dependencies, "get_service", lambda: SimpleNamespace(_redis_subscriber=sub))
    usage_push._published.clear()
    yield sub
    usage_push._published.clear()


def test_fresh_provider_credit_is_a_push_without_raw():
    event = usage_push.usage_event(_report(raw={"secret": "x"}), "acme-chat", _adapter(balance_mod.BALANCE_PROVIDER))
    assert event["_type"] == "provider_usage" and event["access_path_key"] == "acme-chat"
    assert event["report"]["balance"]["remaining_usd"] == 12.5
    assert "raw" not in event["report"]


@pytest.mark.parametrize("overrides", [{"status": "error"}, {"cached": True}, {"status": "rate_limited"},
                                       {"provider": "other"}])
def test_failed_stale_or_foreign_provider_credit_pushes_nothing(overrides):
    adapter = _adapter(balance_mod.BALANCE_PROVIDER)
    assert usage_push.usage_event(_report(**overrides), "acme-chat", adapter) is None


def test_cached_subscription_windows_are_pushed():
    report = _report(kind="subscription_windows", balance=None, balance_supported=False, cached=True,
                     limits=[UsageLimit(id="five_hour", label="5h", used_pct=40.0)])
    event = usage_push.usage_event(report, "sub-path", _adapter(None))
    assert event["report"]["limits"][0]["used_pct"] == 40.0


def test_a_cleared_anchor_is_pushed_as_no_balance():
    event = usage_push.usage_event(_report(balance=None), "acme-chat", _adapter(balance_mod.BALANCE_ANCHOR))
    assert event["report"]["balance"] is None


def test_an_unchanged_report_is_published_once(subscriber):
    adapter = _adapter(None)
    first = usage_push.usage_event(_report(kind="subscription_windows", balance=None), "p", adapter)
    again = usage_push.usage_event(_report(kind="subscription_windows", balance=None, cached=True,
                                           balance_updated_at=1_700_000_000.5), "p", adapter)
    assert asyncio.run(usage_push._publish(first, "acme")) is True
    assert asyncio.run(usage_push._publish(again, "acme")) is False
    assert len(subscriber.events) == 1


def test_push_forces_only_a_provider_reported_credit(subscriber, monkeypatch):
    forced = []

    async def fake_get_usage(provider, *, force=False):
        forced.append(force)
        return _report(fetched_at=1_700_000_000 + len(forced))

    monkeypatch.setattr(usage_mod, "get_usage", fake_get_usage)
    for mode, expected in ((balance_mod.BALANCE_PROVIDER, True), (balance_mod.BALANCE_ANCHOR, False),
                           (None, False)):
        monkeypatch.setattr(usage_mod, "usage_adapter_for_access_path", lambda key, m=mode: _adapter(m))
        assert asyncio.run(usage_push.push_usage("acme-chat")) is True
        assert forced[-1] is expected


def test_every_finished_turn_requests_a_push(monkeypatch):
    calls = []
    monkeypatch.setattr(usage_push, "request_usage_push", lambda path: calls.append(path))
    monkeypatch.setattr(balance_mod, "balance_adapter_for_path", lambda key: None)
    assert balance_mod.balance_update_for_turn(None, {"access_path": {"key": "sub-path"}}) is None
    assert calls == ["sub-path"]


def test_unbound_process_ignores_push_requests():
    usage_push.bind_loop(None)
    usage_push.request_usage_push("acme-chat")
    assert not usage_push._timers


def test_a_burst_coalesces_into_one_read_per_provider(monkeypatch):
    pushed = []

    async def fake_push(path):
        pushed.append(path)
        return True

    adapters = {"acme-chat": _adapter(None, "acme"), "acme-alt": _adapter(None, "acme"),
                "other-chat": _adapter(None, "other")}
    monkeypatch.setattr(usage_mod, "usage_adapter_for_access_path", lambda key: adapters.get(key))
    monkeypatch.setattr(usage_push, "push_usage", fake_push)
    monkeypatch.setattr(usage_push, "DEBOUNCE_SECONDS", 0.05)

    async def run():
        usage_push.bind_loop(asyncio.get_running_loop())
        try:
            for path in ("acme-chat", "acme-chat", "acme-alt", "other-chat", "unknown"):
                usage_push.request_usage_push(path)
            await asyncio.sleep(0.2)
        finally:
            usage_push.bind_loop(None)

    asyncio.run(run())
    assert sorted(pushed) == ["acme-alt", "other-chat"]
