"""TASK-4295: a metered key whose provider reports tokens, not dollars, is priced from the published list."""
import json
import threading
from decimal import Decimal
from types import SimpleNamespace as NS

import pytest

from llm_bawt.shared import openrouter_models
from llm_bawt.clients.direct_usage import DirectTurnUsage
from llm_bawt.service.turn_usage import encode_token_usage
from llm_bawt.service.usage import background_spend as bs

SONNET = {"prompt": "0.000002", "completion": "0.00001", "input_cache_read": "0.0000001",
          "input_cache_write": "0.0000025", "input_cache_write_1h": "0.000004"}
PUBLISHED = [
    {"id": "anthropic/claude-sonnet-5.6", "pricing": SONNET},
    {"id": "anthropic/claude-sonnet-5.6:batch", "pricing": {"prompt": "0.000001", "completion": "0.000005"}},
    {"id": "anthropic/claude-haiku-5.5", "pricing": {
        "prompt": "0.0000001", "completion": "0.0000005",
        "overrides": [{"min_prompt_tokens": 100000, "prompt": "0.0000005", "completion": "0.0000025"}]}},
    {"id": "openai/gpt-6.2-sol", "pricing": {
        "prompt": "0.000002", "completion": "0.00001", "input_cache_read": "0.0000001",
        "input_cache_write": "0.0000025"}},
    {"id": "anthropic/no-price", "pricing": {"prompt": "-1", "completion": "-1"}},
]
CLAUDE = {"access_path": "anthropic-api", "access_vendor": "anthropic", "auth_mechanism": "api-key",
          "upstream_model_id": "claude-sonnet-5-6"}


@pytest.fixture(autouse=True)
def published(monkeypatch):
    calls = []

    def get(*_args, **_kwargs):
        calls.append(1)
        return NS(raise_for_status=lambda: None, json=lambda: {"data": PUBLISHED})

    monkeypatch.setattr(openrouter_models.httpx, "get", get)
    monkeypatch.setattr(openrouter_models, "_models", {})
    monkeypatch.setattr(openrouter_models, "_refresh_at", float("-inf"))
    openrouter_models._known()
    return calls


def answer(**usage):
    return {"id": "r", "usage": {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, **usage}}


@pytest.mark.parametrize("model", [
    "claude-sonnet-5-6", "claude-sonnet-5.6", "claude-sonnet-5-6[1m]", "claude-sonnet-5-6-20261221",
])
def test_every_spelling_of_a_model_finds_its_standard_rates(model):
    assert openrouter_models.list_rates("anthropic", "api-key", model) == {
        "input": 2.0, "output": 10.0, "cache_read": 0.1, "cache_write": 2.5, "cache_write_1h": 4.0}


@pytest.mark.parametrize(("vendor", "auth", "model"), [
    ("anthropic", "oauth", "claude-sonnet-5-6"),
    ("openrouter", "api-key", "anthropic/claude-sonnet-5.6"),
    ("anthropic", "api-key", "claude-sonnet-9"),
    ("anthropic", "api-key", "no-price"),
    ("anthropic", "api-key", None),
])
def test_subscriptions_other_vendors_and_unknown_models_have_no_list_price(vendor, auth, model):
    assert openrouter_models.list_rates(vendor, auth, model) is None


def test_a_direct_claude_turn_is_billed_with_cache_rates():
    turn = DirectTurnUsage(CLAUDE)
    turn.record(answer(input_tokens=6, output_tokens=704, cache_read_input_tokens=200493,
                       cache_creation_input_tokens=2992))
    usage = turn.snapshot()
    assert usage["total_cost_usd"] == pytest.approx(0.0345813)  # what Claude Code reported for these counts
    assert usage["cost_kind"] == "billed"


def test_the_hour_long_part_of_a_cache_write_pays_its_own_rate():
    usage = bs.normalize_usage(answer(input_tokens=0, output_tokens=0, cache_creation_input_tokens=1000,
                                      cache_creation={"ephemeral_5m_input_tokens": 400,
                                                      "ephemeral_1h_input_tokens": 600}))
    assert bs.catalog_cost(usage, bs.rates_for(CLAUDE)) == Decimal("0.00340000")
    assert bs.catalog_cost(usage, {"input": 2, "output": 10, "cache_write": 2.5}) is None


def test_the_endpoints_own_rates_win():
    assert bs.rates_for({**CLAUDE, "pricing": {"input": 9}}) == {"input": 9}


def test_a_reply_never_waits_for_a_slow_list(monkeypatch):
    fetching, release = threading.Event(), threading.Event()

    def slow(*_args, **_kwargs):
        fetching.set()
        release.wait(10)
        raise OSError

    monkeypatch.setattr(openrouter_models.httpx, "get", slow)
    monkeypatch.setattr(openrouter_models, "_refresh_at", float("-inf"))
    try:
        turn = DirectTurnUsage(CLAUDE)
        assert fetching.wait(5)
        turn.record(answer(input_tokens=1_000_000, output_tokens=0))  # the held list still answers
        assert turn.snapshot()["total_cost_usd"] == 2.0
    finally:
        release.set()


def test_no_list_leaves_the_turn_unpriced(monkeypatch):
    monkeypatch.setattr(openrouter_models, "_models", {})
    turn = DirectTurnUsage(CLAUDE)
    turn.record(answer(input_tokens=10, output_tokens=10))
    assert turn.snapshot()["total_cost_usd"] is None


@pytest.mark.parametrize(("prompt", "cost"), [(100_000, "0.01000000"), (100_001, "0.05000050")])
def test_a_long_prompt_pays_the_long_prompt_rate(prompt, cost):
    rates = openrouter_models.list_rates("anthropic", "api-key", "claude-haiku-5-5")
    assert bs.catalog_cost({"input_tokens": prompt, "output_tokens": 0}, rates) == Decimal(cost)


def test_openai_cache_writes_inside_the_input_pay_the_write_rate():
    usage = bs.normalize_usage({"usage": {"input_tokens": 1000, "output_tokens": 0, "input_tokens_details": {
        "cached_tokens": 200, "cache_write_tokens": 400}}})
    rates = openrouter_models.list_rates("openai", "api-key", "gpt-6.2-sol")
    # 400 plain at $2, 400 written at $2.50, 200 read at $0.10
    assert bs.catalog_cost(usage, rates) == Decimal("0.00182000")
    assert bs.catalog_cost(usage, {"input": 2, "output": 10, "cache_read": 0.1}) == Decimal("0.00162000")


def bridge_turn(ttl="5m", peak=1000, model="claude-sonnet-5-6", **rates):
    endpoint = NS(pricing=rates or None, upstream_model_id=model, model=NS(pricing_threshold=None), access_path=NS(
        key="anthropic-api", vendor="anthropic", protocol="anthropic-messages", auth_mechanism="api-key",
        engine_kind=None))
    usage = {"prompt_cache": {"sdk_ttl": ttl}, "turn_request_totals": {
        "unmeasured_requests": 0, "input_tokens": 1000, "cache_read_tokens": 0, "cache_creation_tokens": 1000,
        "output_tokens": 0, "max_request_input_tokens": peak}}
    return json.loads(encode_token_usage(
        usage, catalog=NS(endpoint_by_ref=lambda _ref: endpoint), model_ref="x@anthropic-api"))["total_cost_usd"]


def test_an_interrupted_agent_turn_on_the_key_is_priced_without_waiting_for_the_list(monkeypatch):
    started = []
    monkeypatch.setattr(openrouter_models, "_models", {})
    monkeypatch.setattr(openrouter_models, "_refresh_at", float("-inf"))
    monkeypatch.setattr(openrouter_models.threading, "Thread",
                        lambda **kwargs: NS(start=lambda: started.append(kwargs["target"])))
    assert bridge_turn() is None  # nothing held yet: fetched off-thread, never inside the transaction
    started[0]()
    assert bridge_turn() == pytest.approx(0.0025)
    assert bridge_turn(ttl="1h") == pytest.approx(0.004)
    assert bridge_turn(peak=300_000) == pytest.approx(0.0025)  # one flat published price
    assert bridge_turn(peak=300_000, input=2, output=10, cache_write=2.5) is None


def test_a_turn_with_a_long_request_is_not_priced_from_its_sums():
    assert bridge_turn(model="claude-haiku-5-5", peak=100_001) is None
