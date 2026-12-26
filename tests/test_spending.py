"""TASK-4436: the spending period, the balance explanation and the tool that reads them."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx
import pytest

from llm_bawt.mcp_server import usage_tools
from llm_bawt.service import usage
from llm_bawt.service.usage import spending
from llm_bawt.service.usage.canonical import ProviderUsage, UsageBalance

EASTERN = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 26, 12, 7, tzinfo=timezone.utc)  # 7:07 AM in New York


def _period(**asked):
    start, end = spending.period(**{"days": 1, "since": None, "until": None, "zone": EASTERN, "now": NOW, **asked})
    return start.isoformat(), end.isoformat()


@pytest.mark.parametrize(("asked", "start", "end"), [
    ({}, "2026-12-26T05:00:00+00:00", NOW.isoformat()),
    ({"days": 2}, "2026-12-25T05:00:00+00:00", NOW.isoformat()),
    ({"since": "2026-12-25T21:00"}, "2026-12-26T02:00:00+00:00", NOW.isoformat()),
    ({"since": "2026-12-24", "until": "2026-12-24"}, "2026-12-24T05:00:00+00:00", "2026-12-25T05:00:00+00:00"),
    ({"until": "2026-12-24"}, "2026-12-24T05:00:00+00:00", "2026-12-25T05:00:00+00:00"),
    ({"since": "2026-12-25", "until": "2026-12-31"}, "2026-12-25T05:00:00+00:00", NOW.isoformat()),
])
def test_the_period_is_in_the_users_own_time(asked, start, end):
    assert _period(**asked) == (start, end)


@pytest.mark.parametrize("asked", [
    {"since": "last night"}, {"since": "2027-01-01"}, {"since": "2026-01-01"},
    {"since": "2026-12-25", "until": "2026-12-20"},
])
def test_a_period_that_makes_no_sense_is_refused(asked):
    with pytest.raises(ValueError):
        _period(**asked)


@pytest.mark.asyncio
async def test_a_reported_balance_says_it_covers_the_whole_account(monkeypatch):
    async def get_usage(provider):
        if provider == "xai":
            raise RuntimeError("down")
        balance = UsageBalance(amount_usd=None, remaining_usd=40.891, used_usd=None, as_of=None,
                               source="provider_reported" if provider == "openrouter" else "bawt_recorded_estimate")
        return ProviderUsage(provider=provider, display_name=provider.title(), balance=balance)

    monkeypatch.setattr(usage, "get_usage", get_usage)
    reported, by_hand = await spending.balances(["openrouter", "xai", "openai_api"])
    assert reported["left_now_usd"] == 40.89 and "whole Openrouter account" in reported["covers"]
    assert by_hand["provider"] == "openai_api" and "estimate" in by_hand["covers"]


def test_only_models_with_unknown_billing_are_counted_beside_the_ledger():
    def endpoint(key, **facts):
        path = SimpleNamespace(**{"key": key, "vendor": "x", "protocol": "chat-completions",
                                  "auth_mechanism": "api-key", "engine_kind": None, **facts})
        return SimpleNamespace(ref=f"m@{key}", access_path=path)

    found = [endpoint("openrouter-chat"), endpoint("openai-oauth"), endpoint("ollama", vendor="local"),
             endpoint("openai-compatible")]
    catalog = SimpleNamespace(endpoints=lambda: found, endpoint_by_ref={e.ref: e for e in found}.get)
    assert spending.unmetered_unknown_refs(catalog) == ["m@openai-compatible"]


@pytest.mark.asyncio
async def test_the_tool_asks_in_the_callers_time_and_passes_on_a_bad_period(monkeypatch):
    asked = []

    async def get_json(path):
        asked.append(path)
        if "since=nope" in path:
            request = httpx.Request("GET", "http://app")
            raise httpx.HTTPStatusError("400", request=request, response=httpx.Response(
                400, json={"detail": "since must look like a date"}, request=request))
        return {"recorded_total_usd": 0.04}

    monkeypatch.setattr(usage_tools, "_get_json", get_json)
    monkeypatch.setattr(usage_tools, "current_user_id", lambda: "sam")
    assert await usage_tools.usage_utility_rollup(since="2026-12-25T21:00") == {"recorded_total_usd": 0.04}
    assert asked == ["/v1/usage/spending?days=1&since=2026-12-25T21%3A00&user_id=sam"]
    with pytest.raises(ValueError, match="must look like"):
        await usage_tools.usage_utility_rollup(since="nope")
