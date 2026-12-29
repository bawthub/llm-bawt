"""A turn that runs out on one account and finishes on another is counted on both (TASK-4798)."""
from __future__ import annotations

import asyncio
import contextlib
import json
from types import SimpleNamespace

import pytest
from claude_agent_sdk import ResultMessage, StreamEvent

from agent_bridge.events import AgentEventKind
from claude_code_bridge.secondary_fallback import FlipPlan, TranscriptMark
from llm_bawt.model_catalog import AccessPath, ModelCatalog, ModelEndpoint, ModelIdentity
from llm_bawt.service.usage.route_switch import finishing_ref
from llm_bawt.service.task_retro_accounting import earlier_usage_facts, usage_facts
from llm_bawt.service.turn_usage import encode_token_usage
from tests.test_claude_code_send_boundaries import MODEL, _SDKStream, _SendHarness

FIRST, SECOND = "anthropic-oauth", "anthropic-oauth-2"
LIMIT = "You've hit your weekly limit · resets 7pm (UTC)"


def _request(fresh, cached, output):
    yield StreamEvent(uuid="start", session_id="sdk-session", event={
        "type": "message_start",
        "message": {"usage": {"input_tokens": fresh, "cache_read_input_tokens": cached}}})
    yield StreamEvent(uuid="delta", session_id="sdk-session", event={
        "type": "message_delta", "usage": {"output_tokens": output}})


def _result(cost, *, error=None):
    return ResultMessage(
        subtype="success", duration_ms=1, duration_api_ms=1, is_error=error is not None, num_turns=1,
        session_id="sdk-session", result=error, api_error_status=429 if error else None,
        total_cost_usd=cost, usage={"input_tokens": 1, "output_tokens": 30})


def _send(monkeypatch, runs, *, harness=None,
          plan=lambda **_: FlipPlan(resume_id="sdk-session", nudge=True), **fields):
    """Play one scripted CLI run after another; the terminal event of the turn."""
    monkeypatch.setattr("claude_code_bridge.send_retry.mark_transcript",
                        lambda session: TranscriptMark(session, 0))
    monkeypatch.setattr("claude_code_bridge.send_retry.plan_flip", plan)
    # The CLI's own total runs on over the whole session.
    spent = iter([1.0, 1.25])
    monkeypatch.setattr("claude_code_bridge.send_attempt.turn_session_ledger",
                        lambda _: SimpleNamespace(cost_baseline_usd=next(spent), first_turn_start=None))
    scripts = iter(runs)

    class Scripted(_SDKStream):
        async def receive_messages(self):
            for item in next(scripts):
                if isinstance(item, Exception):
                    raise item
                yield item

    monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **_: Scripted())
    harness = harness or _SendHarness()
    harness._uses_claude_oauth_gateway = lambda: True

    async def run():
        await harness.send(access_path=FIRST, secondary_route=json.dumps(
            {"model": MODEL, "access_path": SECOND, "endpoint_id": 2}), **fields)

    with contextlib.suppress(asyncio.CancelledError):
        asyncio.run(run())
    return [e for e in harness.events
            if e.kind in (AgentEventKind.ASSISTANT_DONE, AgentEventKind.ERROR)][-1]


def _catalog():
    return ModelCatalog([
        ModelEndpoint(id=number, model=ModelIdentity(1, "sample", "anthropic", "Sample"),
                      access_path=AccessPath(number, key, "anthropic", "anthropic-messages",
                                             "https://example.test", "oauth"),
                      upstream_model_id=MODEL)
        for number, key in ((1, FIRST), (2, SECOND))])


def test_a_limit_halfway_splits_the_turn_between_both_accounts(monkeypatch):
    done = _send(monkeypatch, [
        [*_request(100, 900, 20), *_request(50, 1000, 10), _result(1.25, error=LIMIT)],
        [*_request(10, 1990, 30), _result(1.35)],
    ])

    usage = done.token_usage
    assert done.kind == AgentEventKind.ASSISTANT_DONE
    before, after = usage["route_switch"]["from"], usage["route_switch"]["to"]
    assert (before["access_path"], after["access_path"]) == (FIRST, SECOND)
    assert before["total_cost_usd"] == pytest.approx(0.25) and usage["total_cost_usd"] == pytest.approx(0.1)
    assert [part["turn_request_totals"]["requests"] for part in (before, after)] == [2, 1]
    whole = usage["turn_request_totals"]
    assert (whole["requests"], whole["input_tokens"], whole["output_tokens"]) == (3, 4050, 60)
    assert whole["max_request_input_tokens"] == 2000  # the largest request, not a sum

    stored = encode_token_usage(usage, model_ref=f"sample@{FIRST}", catalog=_catalog())
    assert finishing_ref(stored, f"sample@{FIRST}") == f"sample@{SECOND}"
    assert json.loads(stored)["access_path"]["key"] == SECOND
    late, early = usage_facts(stored), earlier_usage_facts(stored)
    assert early["model"] == f"sample@{FIRST}"
    assert [(f["model_requests"], f["fresh_input_tokens"], f["output_tokens"], float(f["cost_usd"]))
            for f in (early, late)] == [(2, 150, 30, pytest.approx(0.25)), (1, 10, 30, pytest.approx(0.1))]


def test_a_limit_on_the_first_request_leaves_nothing_on_the_first_account(monkeypatch):
    done = _send(monkeypatch, [[_result(1.0, error=LIMIT)], [*_request(10, 0, 30), _result(1.35)]])

    stored = encode_token_usage(done.token_usage, model_ref=f"sample@{FIRST}", catalog=_catalog())
    before = json.loads(stored)["route_switch"]["from"]
    assert before["ref"] == f"sample@{FIRST}" and before["turn_request_totals"]["requests"] == 0
    assert earlier_usage_facts(stored) is None and usage_facts(stored)["model_requests"] == 1


def test_a_failure_on_the_second_account_is_recorded_there(monkeypatch):
    failed = _send(monkeypatch, [
        [*_request(100, 0, 20), _result(1.25, error=LIMIT)], [*_request(10, 0, 5), RuntimeError("gone")]])

    assert failed.kind == AgentEventKind.ERROR
    switch = failed.token_usage["route_switch"]
    assert [switch[side]["turn_request_totals"]["requests"] for side in ("from", "to")] == [1, 1]


@pytest.mark.parametrize("ending, kind", [
    (RuntimeError("no credential"), AgentEventKind.ERROR),
    (asyncio.CancelledError(), AgentEventKind.ASSISTANT_DONE),
])
def test_a_turn_that_ends_while_the_second_account_is_set_up_keeps_the_first(monkeypatch, ending, kind):
    harness = _SendHarness()
    harness._build_sdk_env.side_effect = [{}, ending]
    seqs = []
    publish = harness._publish_event
    harness._publish_event = lambda run, session, seq, **fields: (
        seqs.append(seq), publish(run, session, seq, **fields))[1]

    ended = _send(monkeypatch, [[*_request(100, 900, 20), _result(1.25, error=LIMIT)]], harness=harness)

    assert ended.kind == kind
    assert seqs[-1] == max(seqs) and seqs.count(seqs[-1]) == 1
    stored = encode_token_usage(ended.token_usage, model_ref=f"sample@{FIRST}", catalog=_catalog())
    late, early = usage_facts(stored), earlier_usage_facts(stored)
    assert (early["model_requests"], early["output_tokens"], float(early["cost_usd"])) == (1, 20, 0.25)
    assert (late["model_requests"], late["output_tokens"], float(late["cost_usd"])) == (0, 0, 0)


def test_a_move_that_is_refused_keeps_what_the_turn_used(monkeypatch):
    def refuse(**_):
        raise asyncio.CancelledError

    ended = _send(monkeypatch, [[*_request(100, 900, 20), _result(1.25, error=LIMIT)]], plan=refuse)

    assert "route_switch" not in ended.token_usage
    assert ended.token_usage["turn_request_totals"]["requests"] == 1
    assert ended.token_usage["output_tokens"]


def test_an_ordinary_turn_has_no_split(monkeypatch):
    done = _send(monkeypatch, [[*_request(100, 0, 20), _result(1.25)]])

    assert "route_switch" not in done.token_usage
    stored = encode_token_usage(done.token_usage, model_ref=f"sample@{FIRST}", catalog=_catalog())
    assert finishing_ref(stored, f"sample@{FIRST}") == f"sample@{FIRST}"
    assert earlier_usage_facts(stored) is None


def test_the_providers_own_bill_is_split_too(monkeypatch):
    harness = _SendHarness()
    costs = harness.proxy.reported_costs

    def run(cost, *messages):
        for message in messages:
            costs["turn-request"] = costs.get("turn-request", 0) + cost
            yield message

    done = _send(monkeypatch, [
        run(0.5, _result(1.25, error=LIMIT)), run(0.2, _result(1.35))], harness=harness)

    assert done.token_usage["total_cost_usd"] == 0.2
    before = done.token_usage["route_switch"]["from"]
    assert (before["total_cost_usd"], before["cost_source"]) == (0.5, "provider_reported")


def test_a_deleted_fallback_endpoint_still_names_its_account():
    usage = {"route_switch": {"at_ms": 1, "from": {"model": MODEL, "access_path": FIRST},
                              "to": {"model": MODEL, "access_path": SECOND, "endpoint_id": 99}}}
    stored = encode_token_usage(usage, model_ref=f"sample@{FIRST}", catalog=_catalog())
    assert finishing_ref(stored, None) == f"{MODEL}@{SECOND}"
    assert json.loads(stored)["access_path"] == {"key": SECOND}
