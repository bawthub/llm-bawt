"""Accounting tests: unknown is not zero; context isn't cumulative spend."""
import pytest

from llm_bawt.service.task_retro_accounting import estimated_quota_share, usage_facts, usage_totals


def test_cumulative_requests_not_resident_context_and_no_session_cost():
    facts = usage_facts({
        "input_tokens": 2, "cache_read_tokens": 199000,
        "session_cost_usd": 99, "output_tokens": 456,
        "turn_request_totals": {"input_tokens": 3000000, "cache_read_tokens": 2000000,
                                "cache_creation_tokens": 500000, "requests": 20},
        "access_path": {"vendor": "anthropic", "billing_mode": "subscription"},
    })
    assert facts["cost_usd"] is None
    assert facts["fresh_input_tokens"] == 1000000
    assert facts["cache_read_tokens"] == 2000000
    assert facts["cache_write_tokens"] == 500000
    assert facts["model_requests"] == 20
    assert facts["output_tokens"] == 456
    assert facts["billing_mode"] == "subscription"


@pytest.mark.parametrize("source, unmeasured, summed, expected", [
    ("catalog_pricing", 0, 1549, 1549),
    ("catalog_pricing", 0, 0, 0),
    ("catalog_pricing", 0, None, 1541),
    ("catalog_pricing", 1, 1549, 1541),
    (None, 0, 1549, 1541),
])
def test_catalog_priced_retro_shows_the_output_used_for_cost(source, unmeasured, summed, expected):
    facts = usage_facts({
        "total_cost_usd": 0.4174288, "cost_source": source, "output_tokens": 1541,
        "turn_request_totals": {"output_tokens": summed, "unmeasured_requests": unmeasured},
    })
    assert facts["cost_usd"] == "0.4174288"
    assert facts["output_tokens"] == expected


@pytest.mark.parametrize("raw", [None, "", "{", "null", "[]", [],
                                {"input_tokens": 199000, "cache_read_tokens": 190000}])
def test_old_or_missing_request_totals_remain_unmeasured(raw):
    facts = usage_facts(raw)
    assert facts["fresh_input_tokens"] is None
    assert facts["cache_read_tokens"] is None
    assert facts["model_requests"] is None


@pytest.mark.parametrize("invalid", [None, True, -1, float("nan"), float("inf"), "oops"])
def test_bad_cost_is_not_zero(invalid):
    assert usage_facts({"total_cost_usd": invalid})["cost_usd"] is None


def test_partial_sums_and_separate_coverage():
    totals = usage_totals([usage_facts({"total_cost_usd": "0.10", "output_tokens": 0}),
                           usage_facts({"total_cost_usd": "0.20"}), usage_facts(None)])
    assert totals["cost_usd"] == "0.30"
    assert totals["output_tokens"] == 0
    assert totals["fresh_input_tokens"] is None
    assert totals["coverage_pct"]["cost_usd"] == 66.7
    assert totals["coverage_pct"]["output_tokens"] == 33.3
    assert totals["coverage_pct"]["fresh_input_tokens"] == 0
    assert usage_totals([])["coverage_pct"]["cost_usd"] is None


def test_impossible_request_counters_not_counted():
    facts = usage_facts({"turn_request_totals": {
        "input_tokens": 100, "cache_read_tokens": 90, "cache_creation_tokens": 20}})
    assert facts["fresh_input_tokens"] is None
    assert facts["cache_read_tokens"] is None


@pytest.mark.parametrize("value, counted", [
    (0, 0), (7, 7), (-1, None), (True, None), (7.0, 7), ("7", 7), (7.5, None), (float("nan"), None), ([], None)])
def test_only_whole_nonnegative_counts_count(value, counted):
    assert usage_facts({"output_tokens": value})["output_tokens"] == counted


def test_quota_share_estimate_not_fraction_of_bill_or_current_utc_week():
    assert estimated_quota_share("12", "120", "65") == 6.5
    assert estimated_quota_share("0", "120", "65") == 0
    for args in [(None, 120, 65), (12, 0, 65), (121, 120, 65), (12, 120, None), (12, 120, 101)]:
        assert estimated_quota_share(*args) is None


@pytest.mark.parametrize("extra", [
    {}, {"start": "2026-11-01T00:00:00Z"},
    {"start": "2026-11-01T00:00:00Z", "end": "2026-11-09T00:00:00Z"},
    {"start": "2026-11-01T00:00:00", "end": "2026-11-02T00:00:00"},
    {"task_refs": []}, {"task_refs": ["TASK-1"], "links": [{}]},
    {"task_refs": ["TASK-1"], "include_quota": True},
])
def test_read_route_rejects_unbounded_or_invalid_input(extra):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from llm_bawt.service.routes.task_retros import router
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post("/v1/task-retros/read", json={"user_id": "fixture-user", **extra})
    assert response.status_code == 422


@pytest.mark.parametrize("include", [False, "totals"])
def test_read_route_skips_the_quota_week_when_asked(monkeypatch, include):
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace

    from llm_bawt.service.routes import task_retros as route

    conn = SimpleNamespace(execute=lambda *_: None)
    reads, fleet_reads = [], []

    def read_turns(_conn, **kwargs):
        reads.append(kwargs)
        return {"turns": [], "truncated": False, "limit": 1}

    monkeypatch.setattr(route, "get_service", lambda: SimpleNamespace(config=None))
    monkeypatch.setattr(route, "get_shared_engine",
                        lambda _config: SimpleNamespace(connect=lambda: nullcontext(conn)))
    monkeypatch.setattr(route, "read_retro_turns", read_turns)
    monkeypatch.setattr(route, "read_quota_fleet", lambda _conn, **kwargs: (
        fleet_reads.append(kwargs) or {"fleet": {}, "truncated": False}))
    monkeypatch.setattr(route, "read_retro_messages", lambda *_a, **_k: {"messages": [], "messages_truncated": False})
    monkeypatch.setattr(route, "cached_claude_quota", lambda: {
        "start": 495200, "end": 1100000, "fetched_at": 1000000, "utilization_pct": 65,
        "access_path": "anthropic-oauth"})
    body = route.RetroRead(user_id="fixture-user", start="2026-11-01T00:00:00Z",
                           end="2026-11-08T00:00:00Z", include_quota=include)
    result = json.loads(route.task_retro_read(body).body)
    quota = result["claude_quota"]
    assert (quota is not None) is bool(include)
    assert len(reads) == 1
    if include:
        assert "turns" not in quota
        assert fleet_reads[0]["window"][2]["turns"] == []
        assert fleet_reads[0]["access_path"] == quota["access_path"] == "anthropic-oauth"


def test_only_a_task_read_lists_messages(monkeypatch):
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace

    from llm_bawt.service.routes import task_retros as route

    conn = SimpleNamespace(execute=lambda *_: None)
    monkeypatch.setattr(route, "get_service", lambda: SimpleNamespace(config=None))
    monkeypatch.setattr(route, "get_shared_engine",
                        lambda _config: SimpleNamespace(connect=lambda: nullcontext(conn)))
    monkeypatch.setattr(route, "read_retro_turns", lambda *_a, **_k: {"turns": [], "truncated": False, "limit": 1})
    monkeypatch.setattr(route, "read_retro_messages", lambda *_a, **_k: {"messages": ["m"], "messages_truncated": True})

    def read(**body):
        found = json.loads(route.task_retro_read(route.RetroRead(include_quota=False, **body)).body)
        return found["messages"], found["messages_truncated"]

    assert read(task_refs=["TASK-1"]) == (["m"], True)
    assert read(start="2026-11-01T00:00:00Z", end="2026-11-08T00:00:00Z") == ([], False)


def test_quota_uses_only_existing_snapshot_in_its_actual_reset_window(monkeypatch):
    from types import SimpleNamespace

    from llm_bawt.service import usage
    from llm_bawt.service.task_retro_read import cached_claude_quota

    snapshot = SimpleNamespace(status="ok", fetched_at=1_000_000, limits=[
        SimpleNamespace(id="weekly_all", resets_at=1_100_000, used_pct=65),
    ])
    calls = []

    def cached(provider):
        calls.append(provider)
        return snapshot

    monkeypatch.setattr(usage, "get_cached", cached)
    assert cached_claude_quota() == {
        "start": 495200, "end": 1100000, "fetched_at": 1000000, "utilization_pct": 65,
        "access_path": "anthropic-oauth",
    }
    snapshot.fetched_at = 1_100_000
    assert cached_claude_quota() is None
    snapshot.fetched_at = 495199
    assert cached_claude_quota() is None
    snapshot.status = "error"
    assert cached_claude_quota() is None
    assert calls == ["claude"] * 4
