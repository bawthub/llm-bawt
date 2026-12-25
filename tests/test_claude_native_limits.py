"""Live, interrupted and finished meters show the limits the CLI reports (TASK-3780)."""

import asyncio
from types import SimpleNamespace

from claude_code_bridge.native_limits import TurnNativeLimits, limits_from_native
from claude_code_bridge.send_result import ClaudeResultMixin
from claude_code_bridge.send_usage import ClaudeUsageMixin, LiveUsagePublisher
from tests.claude_bridge_parts import proxy_runs

MODEL = "claude-new-model"
NATIVE = {
    "totalTokens": 60_000, "maxTokens": 250_000, "percentage": 24,
    "isAutoCompactEnabled": True, "autoCompactThreshold": 217_000,
    "categories": [{"name": "System prompt", "tokens": 50}],
}
SNAPSHOT = {"input_tokens": 60_000, "output_tokens": 10}


class _Harness(ClaudeUsageMixin, ClaudeResultMixin):
    def __init__(self):
        self.events = []
        self.proxy = proxy_runs()

    def _model_provider_prefix(self, _model):
        return None

    def _publish_event(self, *_args, **kwargs):
        self.events.append(kwargs)


class _Client:
    def __init__(self, native):
        self.native = native
        self.reads = 0

    async def get_context_usage(self):
        self.reads += 1
        return self.native


def _shown(usage):
    return usage["context_window"], usage["auto_compact_threshold"]


def test_every_meter_of_a_turn_shows_the_reported_limits():
    """The catalog says 200k; the CLI says 250k, compacting at 217k."""
    harness, client, known = _Harness(), _Client(NATIVE), {}
    limits = TurnNativeLimits(known, MODEL, 250_000)
    live = LiveUsagePublisher(
        harness, "req", "bot:user", MODEL, MODEL, 200_000,
        compact_threshold=250_000, limits=limits,
    )

    async def turn():
        limits.start_read(lambda: harness._read_native_context_usage(client))
        limits.start_read(lambda: harness._read_native_context_usage(client))
        await asyncio.sleep(0.01)
        seq = live.publish(0, assistant_usage=SNAPSHOT)
        interrupted = harness._compute_interrupted_usage(
            actual_model=MODEL, model=MODEL, bot_context_window=200_000,
            compact_threshold=250_000, latest_assistant_usage=SNAPSHOT, latest_stream_usage=None,
        )
        assert _shown(live.with_totals(interrupted)) == (250_000, 217_000)
        final = []
        seq = await harness._finalize_result_message(
            SimpleNamespace(usage=SNAPSHOT, total_cost_usd=None, result="",
                            model_usage={MODEL: {"contextWindow": 200_000}}),
            request_id="req", session_key="bot:user", seq=seq, text_parts=["hi"],
            assistant_snapshot_text="", api_retry_count=0, api_last_error=None,
            actual_model=MODEL, model=MODEL, bot_context_window=200_000,
            compact_threshold=250_000, latest_assistant_usage=SNAPSHOT,
            latest_stream_usage=None, cost_baseline_usd=0.0, compact_status=None,
            compact_error_msg=None, turn_session_id=None, turn_screenshot_assets=[],
            capture_usage=final.append, limits=limits,
        )
        await harness._publish_post_done_context(
            client, request_id="req", session_key="bot:user", seq=seq,
            model=MODEL, final_usage=final[0], limits=limits,
        )

    asyncio.run(turn())
    assert [_shown(event["token_usage"]) for event in harness.events] == [(250_000, 217_000)] * 3
    assert client.reads == 2  # one at the start, one after the reply


def test_a_later_turn_reuses_the_answer_and_other_settings_do_not():
    known = {}
    TurnNativeLimits(known, MODEL, 250_000).record(NATIVE)
    client = _Client(NATIVE)

    async def turn():
        same = TurnNativeLimits(known, MODEL, 250_000)
        same.start_read(client.get_context_usage)
        await asyncio.sleep(0)
        return same.current, TurnNativeLimits(known, MODEL, 350_000).current

    same, other = asyncio.run(turn())
    assert same["context_window"] == 250_000 and other is None
    assert client.reads == 0


def test_an_unusable_report_changes_nothing():
    limits = TurnNativeLimits({}, MODEL, None)
    usage = {"input_tokens": 1, "context_window": 200_000}
    for native in (None, {}, {"maxTokens": 0}, {"maxTokens": True}, "x"):
        assert limits_from_native(native) is None
        limits.record(native)
    assert limits.apply(usage) == usage
    limits.record(NATIVE)
    limits.record(None)
    assert limits.current["context_window"] == 250_000
    # Accounting-only payloads never gain a context size.
    assert limits.apply({"input_tokens": 1}) == {"input_tokens": 1}
    assert limits.apply(None) is None


def test_stopping_a_turn_cancels_a_pending_read():
    async def turn():
        limits = TurnNativeLimits({}, MODEL, None)
        limits.start_read(lambda: asyncio.sleep(60))
        await asyncio.sleep(0)
        limits.stop_read()
        await asyncio.gather(limits._read, return_exceptions=True)
        return limits._read.cancelled()

    assert asyncio.run(turn())
