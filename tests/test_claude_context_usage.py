"""Claude native context-health extraction and result merging."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent_bridge.events import AgentEventKind
from claude_code_bridge.context_breakdown import compact_context_breakdown
from claude_code_bridge.send_result import ClaudeResultMixin
from claude_code_bridge.send_usage import ClaudeUsageMixin, LiveUsagePublisher
import claude_code_bridge.send_result as send_result_module
from tests.claude_bridge_parts import proxy_runs


class _Harness(ClaudeResultMixin, ClaudeUsageMixin):
    def __init__(self):
        self.events = []
        self.proxy = proxy_runs()

    @staticmethod
    def _model_provider_prefix(_model):
        return "openai_chatgpt"

    def _publish_event(self, request_id, session_key, seq, **kwargs):
        self.events.append((request_id, session_key, seq, kwargs))


def test_proxy_iteration_usage_reports_total_resident_prompt():
    harness = _Harness()
    msg = SimpleNamespace(
        usage={
            "input_tokens": 100_000,
            "cache_read_input_tokens": 900_000,
            "cache_creation_input_tokens": 0,
            "output_tokens": 20,
        },
        model_usage={"openai_chatgpt/gpt": {
            "contextWindow": 372000,
            "maxOutputTokens": 4096,
        }},
        total_cost_usd=1.25,
    )

    usage, _, _ = harness._compute_result_usage(
        msg,
        actual_model="openai_chatgpt/gpt",
        model="openai_chatgpt/gpt",
        bot_context_window=372000,
        latest_assistant_usage=None,
        latest_stream_usage={
            "input_tokens": 22_968,
            "cache_read_input_tokens": 9_728,
            "cache_creation_input_tokens": 0,
            "output_tokens": 5,
        },
        cost_baseline_usd=0.0,
    )

    assert usage["resident_tokens"] == 32_696
    assert usage["resident_source"] == "final_iteration_total_input"
    assert usage["input_tokens"] == 22_968
    assert usage["cache_read_tokens"] == 9_728


def test_interrupted_usage_preserves_latest_iteration_snapshot():
    harness = _Harness()

    usage = harness._compute_interrupted_usage(
        actual_model="openai_chatgpt/gpt",
        model="openai_chatgpt/gpt",
        bot_context_window=372000,
        latest_assistant_usage={
            "input_tokens": 1885,
            "cache_read_input_tokens": 137728,
            "cache_creation_input_tokens": 0,
            "output_tokens": 14479,
        },
        latest_stream_usage=None,
    )

    assert usage == {
        "input_tokens": 1885,
        "cache_read_tokens": 137728,
        "cache_creation_tokens": 0,
        "output_tokens": 14479,
        "resident_tokens": 139613,
        "resident_source": "interrupted_iteration_total_input",
        "context_window": 372000,
        "total_cost_usd": usage["total_cost_usd"],
        "usage_status": "partial",
    }
    assert usage["total_cost_usd"] is None


def test_interrupted_usage_without_provider_snapshot_stays_empty():
    harness = _Harness()

    assert harness._compute_interrupted_usage(
        actual_model="openai_chatgpt/gpt",
        model="openai_chatgpt/gpt",
        bot_context_window=372000,
        latest_assistant_usage=None,
        latest_stream_usage=None,
    ) is None


def test_cumulative_only_usage_does_not_claim_resident_context():
    harness = _Harness()
    msg = SimpleNamespace(
        usage={
            "input_tokens": 623_465,
            "cache_read_input_tokens": 18_359_296,
            "cache_creation_input_tokens": 0,
            "output_tokens": 44_650,
        },
        model_usage={"openai_chatgpt/gpt": {
            "contextWindow": 372000,
            "maxOutputTokens": 4096,
        }},
        total_cost_usd=1.25,
    )

    usage, _, _ = harness._compute_result_usage(
        msg,
        actual_model="openai_chatgpt/gpt",
        model="openai_chatgpt/gpt",
        bot_context_window=372000,
        latest_assistant_usage=None,
        latest_stream_usage=None,
        cost_baseline_usd=0.0,
    )

    assert "resident_tokens" not in usage
    assert "resident_source" not in usage


def test_interrupted_usage_carries_partial_snapshot():
    harness = _Harness()

    usage = harness._compute_interrupted_usage(
        actual_model="openai_chatgpt/gpt",
        model="openai_chatgpt/gpt",
        bot_context_window=372000,
        compact_threshold=None,
        latest_assistant_usage={
            "input_tokens": 10,
            "cache_read_input_tokens": 90,
            "output_tokens": 4,
        },
        latest_stream_usage=None,
    )

    assert usage["resident_tokens"] == 100
    assert usage["usage_status"] == "partial"


def test_result_usage_keeps_cost_accounting_and_turn_totals():
    harness = _Harness()
    msg = SimpleNamespace(
        usage={
            "input_tokens": 1000,
            "cache_read_input_tokens": 500000,
            "cache_creation_input_tokens": 0,
            "output_tokens": 20,
        },
        model_usage={"openai_chatgpt/gpt": {
            "contextWindow": 372000,
            "maxOutputTokens": 4096,
        }},
        total_cost_usd=1.25,
        text="done",
        content=[],
    )
    seq = asyncio.run(harness._finalize_result_message(
        msg,
        request_id="req-1",
        session_key="snark:operator",
        seq=0,
        text_parts=["done"],
        assistant_snapshot_text="",
        api_retry_count=0,
        api_last_error=None,
        actual_model="openai_chatgpt/gpt",
        model="openai_chatgpt/gpt",
        bot_context_window=372000,
        latest_assistant_usage={
            "input_tokens": 1000,
            "cache_read_input_tokens": 2000,
            "cache_creation_input_tokens": 0,
            "output_tokens": 2,
        },
        latest_stream_usage=None,
        cost_baseline_usd=0.0,
        compact_status=None,
        compact_error_msg=None,
        turn_session_id="sdk-1",
        turn_screenshot_assets=[],
        request_record={"turn_request_totals": {"requests": 3, "input_tokens": 9000,
                             "cache_read_tokens": 2000, "cache_creation_tokens": 0,
                             "requests_with_cache_read": 1}},
    ))
    assert seq == 1
    event = harness.events[-1][3]
    assert event["kind"] == AgentEventKind.ASSISTANT_DONE
    usage = event["token_usage"]
    assert usage["cache_read_tokens"] == 2000
    assert usage["total_cost_usd"] is None  # unpriced proxy, not CLI fallback pricing
    assert usage["session_cost_usd"] == 1.25  # raw ledger preserved for audit
    # TASK-1961: whole-turn totals ride beside the final-request numbers.
    assert usage["turn_request_totals"]["requests"] == 3
    assert usage["input_tokens"] == 1000


def test_successful_compact_persists_lifecycle_in_usage(monkeypatch):
    harness = _Harness()
    monkeypatch.setattr(
        send_result_module,
        "_read_latest_compact_metadata",
        lambda _session: {"preTokens": 1000, "postTokens": 250},
    )
    msg = SimpleNamespace(
        usage={}, model_usage={}, total_cost_usd=0.0, text="", content=[]
    )
    asyncio.run(harness._finalize_result_message(
        msg,
        request_id="req-compact",
        session_key="snark:operator",
        seq=0,
        text_parts=[],
        assistant_snapshot_text="",
        api_retry_count=0,
        api_last_error=None,
        actual_model="openai_chatgpt/gpt",
        model="openai_chatgpt/gpt",
        bot_context_window=372000,
        latest_assistant_usage=None,
        latest_stream_usage=None,
        cost_baseline_usd=0.0,
        compact_status="success",
        compact_error_msg=None,
        turn_session_id="sdk-compact",
        turn_screenshot_assets=[],
    ))
    usage = harness.events[-1][3]["token_usage"]
    assert usage["context_action"] == "compact"
    assert usage["context_action_outcome"] == "success"
    assert usage["context_action_pre_tokens"] == 1000
    assert usage["context_action_post_tokens"] == 250
    assert usage["resident_tokens"] == 250
    assert usage["resident_source"] == "claude_compact_metadata"


def test_successful_compact_without_metadata_still_records_the_boundary(monkeypatch):
    """TASK-1318: the session prompt pin moves only on a recorded success."""
    harness = _Harness()
    monkeypatch.setattr(send_result_module, "_read_latest_compact_metadata", lambda _session: None)
    msg = SimpleNamespace(usage={}, model_usage={}, total_cost_usd=0.0, text="", content=[])
    asyncio.run(harness._finalize_result_message(
        msg,
        request_id="req-compact",
        session_key="snark:operator",
        seq=0,
        text_parts=[],
        assistant_snapshot_text="",
        api_retry_count=0,
        api_last_error=None,
        actual_model="openai_chatgpt/gpt",
        model="openai_chatgpt/gpt",
        bot_context_window=372000,
        latest_assistant_usage=None,
        latest_stream_usage=None,
        cost_baseline_usd=0.0,
        compact_status="success",
        compact_error_msg=None,
        turn_session_id="sdk-compact",
        turn_screenshot_assets=[],
    ))
    usage = harness.events[-1][3]["token_usage"]
    assert usage["context_action"] == "compact"
    assert usage["context_action_outcome"] == "success"
    assert "context_action_post_tokens" not in usage


def _call(live, seq, message_id, input_tokens, cache_read):
    """One main-thread model call as the stream reports it."""
    usage = {"input_tokens": input_tokens, "cache_read_input_tokens": cache_read,
             "cache_creation_input_tokens": 0, "output_tokens": 1}
    live.observe_stream_event({"type": "message_start", "message": {"id": message_id, "usage": usage}})
    seq = live.publish(seq, assistant_usage=usage, stream_usage=usage)
    return seq, usage


def _compacted_turn(monkeypatch, *, text, calls_before=(), calls_after=(), failed=None):
    """Finish a turn that compacted between the given calls."""
    harness = _Harness()
    monkeypatch.setattr(harness, "_model_provider_prefix", lambda _model: None, raising=False)
    monkeypatch.setattr(send_result_module, "_read_latest_compact_metadata",
                        lambda _session: {"preTokens": 234_500, "postTokens": 21_100})
    live = LiveUsagePublisher(
        bridge=harness, request_id="req", session_key="session", actual_model="claude-direct",
        requested_model="claude-direct", context_window=200_000,
    )
    seq, usage = 0, None
    for index, (fresh, cached) in enumerate(calls_before):
        seq, usage = _call(live, seq, f"before-{index}", fresh, cached)
    live.on_compacted()
    for index, (fresh, cached) in enumerate(calls_after):
        seq, usage = _call(live, seq, f"after-{index}", fresh, cached)
    harness.events.clear()
    asyncio.run(harness._finalize_result_message(
        SimpleNamespace(
            usage={"input_tokens": 900_000, "output_tokens": 70}, total_cost_usd=0.0, text="", content=[],
            model_usage={"claude-direct": {"contextWindow": 200_000, "maxOutputTokens": 32_000}},
        ),
        request_id="req", session_key="session", seq=seq,
        text_parts=[text] if text else [], assistant_snapshot_text="",
        api_retry_count=0, api_last_error=None,
        actual_model="claude-direct", model="claude-direct", bot_context_window=200_000,
        latest_assistant_usage=usage, latest_stream_usage=live.stream_usage,
        cost_baseline_usd=0.0, compact_status="failed" if failed else "success", compact_error_msg=failed,
        continued_after_compaction=live.continued_after_compaction,
        turn_session_id="sdk", turn_screenshot_assets=[],
    ))
    done = harness.events[-1][3]
    deltas = [e[3]["text"] for e in harness.events if e[3]["kind"] == AgentEventKind.ASSISTANT_DELTA]
    assert done["kind"] == AgentEventKind.ASSISTANT_DONE
    if failed:
        return live, done, deltas
    for key, value in {"context_action": "compact", "context_action_outcome": "success",
                       "context_action_pre_tokens": 234_500, "context_action_post_tokens": 21_100}.items():
        assert done["token_usage"][key] == value
    return live, done, deltas


def test_manual_compact_replies_with_the_note_and_the_compacted_size(monkeypatch):
    live, done, deltas = _compacted_turn(monkeypatch, text="")
    assert not live.continued_after_compaction
    assert "Compacted: 234.5k → 21.1k tokens (91% freed)." in done["text"]
    assert done["token_usage"]["context_action_is_reply"] is True
    assert len(deltas) == 1
    assert done["token_usage"]["resident_tokens"] == 21_100
    assert done["token_usage"]["resident_source"] == "claude_compact_metadata"


@pytest.mark.parametrize("text, alone", [("", True), ("Nothing to do here.", None)])
def test_a_compaction_that_did_nothing_says_whether_its_line_is_the_whole_reply(monkeypatch, text, alone):
    _, done, _ = _compacted_turn(monkeypatch, text=text, failed="too_few_groups")
    assert done["text"].endswith("Nothing to compact — too_few_groups")
    assert done["token_usage"].get("context_action_is_reply") is alone


def test_mid_turn_compaction_reports_the_last_call_and_adds_no_text(monkeypatch):
    live, done, deltas = _compacted_turn(
        monkeypatch, text="All files read.",
        calls_before=[(9_000, 210_000)], calls_after=[(30_000, 6_100), (31_600, 28_000)],
    )
    assert live.continued_after_compaction
    assert done["text"] == "All files read."
    assert deltas == []
    usage = done["token_usage"]
    assert "context_action_is_reply" not in usage
    assert (usage["input_tokens"], usage["cache_read_tokens"]) == (31_600, 28_000)
    assert usage["resident_tokens"] == 59_600
    assert usage["resident_source"] == "final_iteration_total_input"
    assert usage["output_tokens"] == 70


def test_compaction_at_the_end_of_a_turn_keeps_the_compacted_size(monkeypatch):
    live, done, deltas = _compacted_turn(
        monkeypatch, text="Done.", calls_before=[(9_000, 210_000)],
    )
    assert not live.continued_after_compaction
    assert done["text"] == "Done."
    assert deltas == []
    assert done["token_usage"]["resident_tokens"] == 21_100
    assert done["token_usage"]["resident_source"] == "claude_compact_metadata"


def test_first_call_after_compaction_drops_older_stream_counts():
    """A sparse frame must not inherit the larger pre-compaction cache count."""
    live = LiveUsagePublisher(
        bridge=_Harness(), request_id="req", session_key="session", actual_model="openai_chatgpt/gpt",
        requested_model="openai_chatgpt/gpt", context_window=200_000,
    )
    _call(live, 0, "before", 9_000, 210_000)
    live.on_compacted()
    # A worker's call neither counts as the turn carrying on nor resets anything.
    live.observe_stream_event(
        {"type": "message_start", "message": {"usage": {"input_tokens": 50}}}, "toolu_worker")
    assert not live.continued_after_compaction
    live.observe_stream_event({"type": "message_start", "message": {"id": "after", "usage": {"input_tokens": 0}}})
    assert not live.continued_after_compaction
    delta = {"input_tokens": 30_000, "output_tokens": 5}
    live.observe_stream_event({"type": "message_delta", "usage": delta})
    live.publish(1, assistant_usage=None, stream_usage=delta)
    assert live.continued_after_compaction
    assert live.resident_tokens == 30_000


def test_context_breakdown_keeps_bounded_facts_not_raw_payloads():
    raw = {
        "totalTokens": 53000,
        "categories": [{"name": "Skills", "tokens": 22000, "color": "red"},
                       {"name": "Deferred", "tokens": 100, "isDeferred": True}],
        "skills": {"totalSkills": 30, "includedSkills": 12, "tokens": 22000,
                   "skillFrontmatter": [
                       {"name": f"skill-{i:02}", "source": "/private/work", "tokens": i}
                       for i in range(15)
                   ]},
        "mcpTools": [{"name": f"tool-{i:02}", "serverName": "api",
                      "input_schema": {"secret": "never persist"}, "tokens": 100 + i}
                     for i in range(15)],
        "memoryFiles": [{"path": "/private/work", "type": "project", "tokens": 100}],
        "messageBreakdown": {"toolResultTokens": 900, "userMessageTokens": 42,
                             "toolCallsByType": [{"name": "private", "resultTokens": 900}]},
        "gridRows": [[{"content": "never persist"}]],
    }
    result = compact_context_breakdown(raw, read_ms=45.26)
    assert result["read_ms"] == 45.3
    assert result["cli_total_tokens"] == 53000
    assert result["categories"][1]["isDeferred"] is True
    assert result["skills"]["top"][0] == {"name": "skill-14", "tokens": 14}
    assert len(result["skills"]["top"]) == len(result["mcp_tools"]["top"]) == 10
    assert result["mcp_tools"]["total"] == 15
    assert result["memory_files"] == {"total": 1, "tokens": 100}
    assert result["message_breakdown"]["toolResultTokens"] == 900
    assert "/private/work" not in str(result)
    assert "never persist" not in str(result)
    assert compact_context_breakdown({}, read_ms=1) is None


def test_context_breakdown_excludes_non_wire_attachment_bookkeeping_from_mix():
    raw = {
        "totalTokens": 50000,
        "categories": [{"name": "Messages", "tokens": 26000}],
        "messageBreakdown": {
            "toolCallTokens": 1000, "toolResultTokens": 2000,
            "attachmentTokens": 40000, "assistantMessageTokens": 3000,
            "userMessageTokens": 12000,
            "attachmentsByType": [
                {"name": "prompt_snapshot", "tokens": 26600},
                {"name": "prompt_render_point", "tokens": 100},
                {"name": "deferred_tools_record", "tokens": 500},
                {"name": "hook_success", "tokens": 50},
                {"name": "skill_listing", "tokens": 9000},
                {"name": "other_wire_attachment", "tokens": 3750},
            ],
        },
    }
    result = compact_context_breakdown(raw, read_ms=1)
    assert result["message_breakdown"]["attachmentTokens"] == 40000
    assert result["message_breakdown"]["wireAttachmentTokens"] == 12800
    assert "attachmentsByType" not in result["message_breakdown"]
    assert "prompt_snapshot" not in str(result)

    missing_types = {**raw, "messageBreakdown": {
        key: value for key, value in raw["messageBreakdown"].items()
        if key != "attachmentsByType"
    }}
    assert "wireAttachmentTokens" not in compact_context_breakdown(
        missing_types, read_ms=1)["message_breakdown"]
    for incomplete_types in ([], [{"name": "skill_listing", "tokens": 9000}]):
        incomplete = {**raw, "messageBreakdown": {
            **raw["messageBreakdown"], "attachmentsByType": incomplete_types,
        }}
        assert "wireAttachmentTokens" not in compact_context_breakdown(
            incomplete, read_ms=1)["message_breakdown"]
    fractional = {**raw, "messageBreakdown": {
        **raw["messageBreakdown"], "attachmentTokens": 2,
        "attachmentsByType": [
            {"name": "prompt_snapshot", "tokens": 1.9},
            {"name": "skill_listing", "tokens": 1.9},
        ],
    }}
    assert "wireAttachmentTokens" not in compact_context_breakdown(
        fractional, read_ms=1)["message_breakdown"]
    fractional_total = {**raw, "messageBreakdown": {
        **raw["messageBreakdown"], "attachmentTokens": 40000.5,
    }}
    assert "wireAttachmentTokens" not in compact_context_breakdown(
        fractional_total, read_ms=1)["message_breakdown"]


def test_post_done_usage_keeps_cost_and_publishes_full_final_snapshot():
    harness = _Harness()
    final = {"input_tokens": 20, "output_tokens": 7, "total_cost_usd": 0.3,
             "resident_tokens": 50, "resident_source": "final_iteration_total_input"}

    async def read(_client):
        return {"totalTokens": 55, "maxTokens": 200, "percentage": 27.5,
                "categories": [{"name": "System prompt", "tokens": 50}],
                "mcpTools": [], "skills": {"totalSkills": 0, "includedSkills": 0,
                                         "tokens": 0, "skillFrontmatter": []}}

    harness._read_native_context_usage = read
    seq = asyncio.run(harness._publish_post_done_context(
        object(), request_id="req", session_key="session", seq=1,
        model="claude-direct", final_usage=final,
    ))
    assert seq == 2
    event = harness.events[-1][3]
    assert event["kind"] is AgentEventKind.USAGE_UPDATE
    usage = event["token_usage"]
    assert usage["usage_status"] == "final"
    assert usage["resident_tokens"] == 55
    assert usage["resident_source"] == "claude_sdk_context"
    assert usage["output_tokens"] == 7
    assert usage["total_cost_usd"] == 0.3
    assert usage["context_breakdown"]["read_ms"] >= 0
    assert "context_breakdown" not in final


def test_proxy_post_done_breakdown_preserves_provider_headline():
    harness = _Harness()
    final = {
        "input_tokens": 20, "cache_read_tokens": 80, "output_tokens": 7,
        "resident_tokens": 100, "resident_source": "final_iteration_total_input",
        "context_window": 128000, "total_cost_usd": 0.3,
    }

    async def read(_client):
        return {
            "totalTokens": 55, "maxTokens": 200, "percentage": 27.5,
            "isAutoCompactEnabled": True, "autoCompactThreshold": 95,
            "categories": [{"name": "System prompt", "tokens": 50}],
        }

    harness._read_native_context_usage = read
    seq = asyncio.run(harness._publish_post_done_context(
        object(), request_id="req", session_key="session", seq=1,
        model="openai_chatgpt/gpt", final_usage=final, use_proxy=True,
    ))
    assert seq == 2
    usage = harness.events[-1][3]["token_usage"]
    assert usage["context_breakdown"]["cli_total_tokens"] == 55
    assert usage["resident_tokens"] == 100
    assert usage["resident_source"] == "final_iteration_total_input"
    assert usage["context_window"] == 128000
    assert "context_percentage" not in usage
    assert "auto_compact_threshold" not in usage
    assert usage["output_tokens"] == 7
    assert usage["total_cost_usd"] == 0.3
    assert "context_breakdown" not in final


def test_small_window_usage_shows_the_real_window_not_the_padded_one():
    """TASK-4633: the CLI is told 40,033 for a 32,768 model; people see 32,768."""
    harness = _Harness()
    msg = SimpleNamespace(
        usage={"input_tokens": 15_350, "output_tokens": 20},
        model_usage={"local/m": {"contextWindow": 40_033, "maxOutputTokens": 4096}},
        total_cost_usd=0.0,
    )
    final, _, _ = harness._compute_result_usage(
        msg, actual_model="local/m", model="local/m", bot_context_window=32_768,
        latest_assistant_usage=None,
        latest_stream_usage={"input_tokens": 15_350, "output_tokens": 5}, cost_baseline_usd=0.0,
    )
    assert final["context_window"] == 32_768

    async def read(_client):
        return {"totalTokens": 15_350, "maxTokens": 40_033, "categories": [
            {"name": "System prompt", "tokens": 15_350},
            {"name": "Autocompact buffer", "tokens": 17_096},
            {"name": "Free space", "tokens": 7_587},
        ]}

    harness._read_native_context_usage = read
    asyncio.run(harness._publish_post_done_context(
        object(), request_id="req", session_key="session", seq=1,
        model="local/m", final_usage=final, use_proxy=True,
    ))
    categories = harness.events[-1][3]["token_usage"]["context_breakdown"]["categories"]
    assert sum(item["tokens"] for item in categories) == 32_768
    assert categories[2]["tokens"] == 7_587


def test_post_done_failed_read_marks_reason_and_compact_skips_read():
    harness = _Harness()
    calls = []

    async def read(_client):
        calls.append(True)
        return None

    harness._read_native_context_usage = read
    final = {"output_tokens": 7, "total_cost_usd": 0.3}
    assert asyncio.run(harness._publish_post_done_context(
        object(), request_id="req", session_key="session", seq=1,
        model="claude-direct", final_usage=final,
    )) == 2
    usage = harness.events[-1][3]["token_usage"]
    assert usage == {**final, "usage_status": "final", "context_breakdown_status": "unavailable"}
    assert "context_breakdown_status" not in final
    harness.events.clear()
    # No terminal usage means nothing to annotate.
    assert asyncio.run(harness._publish_post_done_context(
        object(), request_id="req", session_key="session", seq=1,
        model="claude-direct", final_usage=None,
    )) == 1
    assert not harness.events
    assert asyncio.run(harness._publish_post_done_context(
        object(), request_id="req", session_key="session", seq=1,
        model="claude-direct", final_usage={"context_action": "compact"},
    )) == 1
    assert not harness.events
    assert calls == [True, True]
    # A turn that carried on after compacting reads its breakdown like any other.
    asyncio.run(harness._publish_post_done_context(
        object(), request_id="req", session_key="session", seq=1,
        model="claude-direct", final_usage={"context_action": "compact"},
        continued_after_compaction=True,
    ))
    assert calls == [True, True, True]
    assert harness.events[-1][3]["token_usage"]["context_action"] == "compact"


def test_fully_cached_final_request_keeps_zero_fresh_input():
    """TASK-2272: fresh=0 with cached input is valid, not a placeholder."""
    harness = _Harness()
    msg = SimpleNamespace(
        usage={"input_tokens": 5_000, "cache_read_input_tokens": 30_000,
               "cache_creation_input_tokens": 0, "output_tokens": 20},
        model_usage={"openai_chatgpt/gpt": {"contextWindow": 372000, "maxOutputTokens": 4096}},
        total_cost_usd=0.1,
    )
    usage, _, _ = harness._compute_result_usage(
        msg, actual_model="openai_chatgpt/gpt", model="openai_chatgpt/gpt",
        bot_context_window=372000, latest_assistant_usage=None,
        latest_stream_usage={"input_tokens": 0, "cache_read_input_tokens": 10_000,
                             "cache_creation_input_tokens": 0, "output_tokens": 5},
        cost_baseline_usd=0.0,
    )
    assert usage["resident_tokens"] == 10_000
