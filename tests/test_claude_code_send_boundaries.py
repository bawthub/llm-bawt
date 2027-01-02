import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, StreamEvent, SystemMessage, TextBlock

from agent_bridge.changed_file_lifecycle import ChangedFileLifecycleMixin
from agent_bridge.continuity import SeedFraming
from agent_bridge.events import AgentEventKind
from agent_bridge.run_contract import TeardownReport
from agent_bridge.session_queue import SessionQueue
from claude_code_bridge.command_ops import ClaudeCommandMixin
from claude_code_bridge.event_ops import ClaudeEventMixin
from claude_code_bridge.send_handler import ClaudeSendMixin
from claude_code_bridge.send_stream_events import StreamBlockState
from claude_code_bridge.send_usage import (
    NATIVE_CONTEXT_READ_ATTEMPTS,
    NATIVE_CONTEXT_READ_TIMEOUT_S,
    ClaudeUsageMixin,
)
from claude_code_bridge.session_ops import ClaudeSessionMixin
from tests.claude_sdk_fakes import MessageQuery
from tests.virtual_clock import run as run_virtual
from tests.virtual_clock import run_timing
from claude_code_bridge.send_boundaries import separator_before_new_block
from tests.claude_bridge_parts import proxy_runs


def test_stream_blocks_preserve_order_boundaries_and_side_effects() -> None:
    bridge = SimpleNamespace(_publish_event=Mock())
    text_parts: list[str] = []
    blocks = StreamBlockState(bridge, "req", SESSION, text_parts)
    frames = [
        ({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "First."}}, True),
        ({"type": "content_block_start", "content_block": {"type": "text"}}, False),
        ({"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "Thought"}}, True),
        ({"type": "content_block_start", "content_block": {"type": "thinking"}}, False),
        ({"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "{"}}, False),
        ({"type": "content_block_start", "content_block": {"type": "tool_use", "name": "Bash"}}, True),
        ({"type": "content_block_stop"}, False),
    ]
    seq = 0
    for frame, expected_side_effect in frames:
        seq, side_effect = blocks.on_event(frame, seq)
        assert side_effect is expected_side_effect

    assert seq == 4
    assert text_parts == ["First.", "\n\n"]
    assert blocks.reasoning_tail == "\n\n"
    assert blocks.current_tool_name is None
    assert blocks.current_tool_input == ""
    assert [call.kwargs["kind"] for call in bridge._publish_event.call_args_list] == [
        AgentEventKind.ASSISTANT_DELTA, AgentEventKind.ASSISTANT_DELTA,
        AgentEventKind.REASONING_DELTA, AgentEventKind.REASONING_DELTA,
    ]
    assert [call.args[2] for call in bridge._publish_event.call_args_list] == [1, 2, 3, 4]


def test_tool_args_stream_into_the_pending_row_throttled(monkeypatch) -> None:
    # TASK-3670: the box shows the command while the model is writing it.
    import agent_bridge.partial_json as sse

    clock = [100.0]
    monkeypatch.setattr(sse.time, "monotonic", lambda: clock[0])
    bridge = SimpleNamespace(_publish_event=Mock())
    blocks = StreamBlockState(bridge, "req", SESSION, [])
    blocks.on_event({"type": "content_block_start",
                     "content_block": {"type": "tool_use", "name": "Bash", "id": "tu1"}}, 0)

    def delta(text: str, dt: float) -> None:
        clock[0] += dt
        blocks.on_event({"type": "content_block_delta",
                         "delta": {"type": "input_json_delta", "partial_json": text}}, 0)

    delta('{"comm', 0.01)          # nothing usable yet beyond {}
    delta('and": "ech', 0.01)      # first usable args go out at once
    delta('o hi', 0.02)            # inside the 100 ms window: held
    delta(' there', 0.2)           # window passed: newest args
    delta('"}', 0.01)
    calls = bridge._publish_event.call_args_list
    assert [c.kwargs["kind"] for c in calls] == [AgentEventKind.TOOL_PENDING] * 3
    assert [c.kwargs.get("tool_arguments") for c in calls] == [
        None, {"command": "ech"}, {"command": "echo hi there"},
    ]
    assert {c.kwargs["tool_use_id"] for c in calls} == {"tu1"}


@pytest.mark.parametrize("text, expected", [
    ("", None),
    ("[1", None),
    ('{"command": "a\\', {"command": "a"}),
    ('{"command": "x\\u00', {"command": "x"}),
    ('{"command": "x", "desc', {"command": "x"}),
    ('{"command": "x", "timeout":', {"command": "x"}),
    ('{"edits": [{"old": "a"}, {"new', {"edits": [{"old": "a"}, {"new": None}]}),
    ('{"a": "b"}', {"a": "b"}),
])
def test_partial_tool_json_parses_best_effort(text, expected) -> None:
    from agent_bridge.partial_json import parse_partial_object

    assert parse_partial_object(text) == expected


def test_new_reasoning_block_gets_markdown_paragraph_boundary() -> None:
    assert separator_before_new_block("**first thought**") == "\n\n"


def test_first_or_already_separated_reasoning_block_gets_no_extra_boundary() -> None:
    assert separator_before_new_block("") == ""
    assert separator_before_new_block("**first thought**\n") == ""
    assert separator_before_new_block("**first thought**\n\n") == ""


class _SeedWriter(ClaudeSessionMixin):
    _cwd = "/home/bridge/dev"


def _write_transcript(kind):
    """Bare ``/new`` writes the seed in its own reset request; the next turn
    resumes it with no request-local seed provenance (TASK-1442)."""
    if kind is None:
        return
    path = _SeedWriter()._write_seed_transcript(
        "sdk-session", [{"role": "user", "content": "hi"}], SeedFraming(briefing="b", ack="a"),
    )
    if kind == "billed":
        with open(path, "a") as fh:
            fh.write(json.dumps({"type": "assistant", "message": {"model": MODEL}}) + "\n")


@pytest.mark.parametrize(
    ("resume_id", "seed", "transcript", "expected_start"),
    [
        ("sdk-session", None, None, None),
        (None, None, None, "clean"),
        (None, {"seeded": True, "session_id": "sdk-session"}, None, "seeded"),
        ("sdk-session", None, "seed", "seeded"),
        ("sdk-session", None, "billed", None),
    ],
    ids=["resumed-unknown", "clean", "cold-seeded", "resumed-bare-new-seed", "resumed-executed"],
)
def test_proxy_turn_publishes_post_done_context_breakdown(
    monkeypatch, tmp_path, resume_id, seed, transcript, expected_start,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _write_transcript(transcript)

    async def run():
        harness = _SendHarness()
        harness.proxy.base_url = "http://127.0.0.1:1"
        harness._model_provider_prefix = lambda _model: "test-provider"
        sdk = _SDKStream(result=True)

        async def read(_client):
            assert harness.terminal(), "DONE must precede the proxy control read"
            return {
                "totalTokens": 55, "maxTokens": 200,
                "categories": [{"name": "System prompt", "tokens": 50}],
            }

        harness._read_native_context_usage = read
        harness._seed_new_session = AsyncMock(return_value=seed)
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: sdk)
        send = harness.send(resume_id=resume_id)
        await sdk.waiting.wait()
        sdk.release_stream.set()
        await send
        updates = [event for event in harness.events if event.kind is AgentEventKind.USAGE_UPDATE
                   and event.token_usage and event.token_usage.get("context_breakdown")]
        assert len(updates) == 1
        assert updates[0].token_usage["context_breakdown"]["cli_total_tokens"] == 55
        assert updates[0].token_usage["context_breakdown"].get("session_start") == expected_start

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_abort_arms_proxy_gate_before_task_cancel_and_never_disconnects() -> None:
    # TASK-1232 P4: teardown belongs to the cancelled send, not the abort.
    async def run():
        harness = _SendHarness()
        order: list[str] = []

        class Client:
            request_id = "turn-request"

            async def disconnect(self):
                order.append("disconnect")

        harness.proxy.cancel = lambda request_id: order.append(
            f"gate:{request_id}"
        )
        harness.proxy.clear_cancel = lambda request_id: order.append(
            f"clear:{request_id}"
        )
        harness._session_queue.set_active_client(SESSION, Client())
        harness._session_queue.cancel_request = Mock(
            side_effect=lambda *_args: order.append("cancel") or True
        )

        await harness.abort()

        assert order == ["gate:turn-request", "cancel"]
        reply = harness._publisher.publish_rpc_result.call_args.args[1]
        assert (reply["state"], reply["detail"]) == ("cancelled", "task_cancelled")

    asyncio.run(run())


SESSION = "claude-code:test:thread"
MODEL = "claude-sonnet-4-6"
CANCELLED = {"end_reason": "aborted", "status": "cancelled"}


class _SendHarness(ClaudeSendMixin, ClaudeCommandMixin, ClaudeEventMixin, ChangedFileLifecycleMixin):
    def __init__(self):
        self._session_queue = SessionQueue()
        self._publisher = Mock()
        self._app_api_url = ""
        self.proxy = proxy_runs(publish_event=self._publish_event)
        self._native_limits = {}
        self._run_teardowns = {}
        self._run_terminals = {}
        self._trigger_message_ids = {}
        self._backend_name = "claude-code"
        self._request_timeout = 5
        self.events = []
        self.redis = SimpleNamespace(xack=AsyncMock())
        self._preprocess_new_command = AsyncMock(side_effect=lambda message, **kw: message)
        self._build_sdk_env = Mock(return_value={})
        self._build_agent_options = Mock(return_value=None)
        self._make_can_use_tool = Mock()
        self._make_pre_tool_use_hook = Mock()
        self._make_post_tool_use_hook = Mock()
        self._end_changed_file_request = AsyncMock()
        self._read_native_context_usage = AsyncMock(return_value=None)
        self.queued = asyncio.Event()

    @staticmethod
    def _model_provider_prefix(model):
        return None

    def _publish_run_event_with_changed_file(self, request_id, event):
        self.events.append(event)
        if event.raw.get("turn_health", {}).get("phase") == "queued":
            self.queued.set()

    def send(self, request_id="turn-request", resume_id="sdk-session", **fields):
        return asyncio.create_task(self._handle_send({
            "request_id": request_id,
            "session_key": SESSION,
            "model": MODEL,
            "message": "hello",
            "computer_open": "1",
            "thread_resume_id": resume_id,
            "trigger_message_id": f"message-{request_id}",
            **fields,
        }, f"send-{request_id}", self.redis))

    async def abort(self, request_id="turn-request"):
        await self._handle_rpc({
            "request_id": f"rpc-{request_id}",
            "backend": "claude-code",
            "method": "chat.abort",
            "params": {"sessionKey": SESSION, "requestId": request_id},
        }, f"abort-{request_id}", self.redis)

    def terminal(self, request_id="turn-request"):
        return [e for e in self.events
                if e.run_id == request_id and e.kind == AgentEventKind.ASSISTANT_DONE]


class _SDKStream:
    def __init__(self, *, result=False, delay_disconnect=False):
        self.result = result
        self.waiting = asyncio.Event()
        self.release_stream = asyncio.Event()
        self.disconnect_entered = asyncio.Event()
        self.release_disconnect = asyncio.Event()
        if not delay_disconnect:
            self.release_disconnect.set()
        self.disconnect_calls = 0
        self._query = MessageQuery(self)

    async def connect(self, prompt):
        pass

    async def receive_messages(self):
        yield StreamEvent(uuid="delta", session_id="sdk-session", event={
            "type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "partial answer"},
        })
        yield AssistantMessage(
            content=[TextBlock(text="partial answer")], model=MODEL,
            usage={"input_tokens": 23, "output_tokens": 7},
        )
        self.waiting.set()
        await self.release_stream.wait()
        if self.result:
            yield ResultMessage(
                subtype="success", duration_ms=1, duration_api_ms=1,
                is_error=False, num_turns=1, session_id="sdk-session",
                usage={"input_tokens": 23, "output_tokens": 11},
            )

    async def disconnect(self):
        self.disconnect_calls += 1
        self.disconnect_entered.set()
        self.release_stream.set()
        # Only the RPC disconnect is delayed; send cleanup may finish first.
        if self.disconnect_calls == 1:
            await self.release_disconnect.wait()


@pytest.mark.parametrize("replacement", [False, True])
def test_terminal_cache_ttl_uses_actual_options_and_sdk_session(monkeypatch, tmp_path, replacement):
    from claude_code_bridge.context_env import prompt_cache_ttl_env
    from claude_code_bridge.turn_prompt_cache import TurnPromptCache
    from llm_bawt.service.turn_usage import encode_token_usage

    monkeypatch.setenv("HOME", str(tmp_path))
    env = prompt_cache_ttl_env("1h")
    accepted_sid = "replacement-session" if replacement else "sdk-session"

    class SDK(_SDKStream):
        async def receive_messages(self):
            yield SystemMessage(subtype="init", data={"session_id": "sdk-session", "model": MODEL})
            yield StreamEvent(uuid="start", session_id="sdk-session", event={
                "type": "message_start", "message": {
                    "id": "msg_fixture", "model": MODEL, "usage": {
                        "input_tokens": 23, "output_tokens": 0, "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 5000,
                        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 5000},
                    },
                },
            })
            yield AssistantMessage(content=[TextBlock(text="done")], model=MODEL)
            yield ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1,
                                is_error=False, num_turns=1, session_id=accepted_sid)

    async def run():
        harness = _SendHarness()
        options = SimpleNamespace(env=env)
        harness._build_agent_options.return_value = options
        sdk_factory = Mock(return_value=SDK())
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", sdk_factory)
        await harness.send(access_path="anthropic-api")
        sdk_factory.assert_called_once_with(options=options)
        done, = harness.terminal()
        usage = done.token_usage
        expected = TurnPromptCache.from_sdk_env(env, use_proxy=False, access_path="anthropic-api",
                                                model=MODEL, resumed=True)
        expected.bind_session(accepted_sid)
        cache = usage["prompt_cache"]
        assert cache["sdk_ttl"] == "1h" and cache["route"] == "native"
        assert cache["sdk_session_ref"] == expected.snapshot()["sdk_session_ref"]
        assert ("estimated_reuse_until_ms" in cache) is not replacement
        assert ("actual_model" in cache) is not replacement
        assert json.loads(encode_token_usage(usage, catalog=None, model_ref=MODEL))["prompt_cache"] == cache

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def _run_dones(harness, request_id="turn-request"):
    return [call for call in harness._publisher.publish_run_done.call_args_list
            if call.args[0] == request_id]


def _assert_cancelled(harness, request_id="turn-request", *, partial=True, done=True):
    terminal, = harness.terminal(request_id)
    assert terminal.raw == CANCELLED
    assert terminal.session_key == SESSION
    assert terminal.run_id == request_id
    assert terminal.trigger_message_id == f"message-{request_id}"
    assert terminal.text == ("partial answer" if partial else "")
    if partial:
        assert terminal.token_usage["input_tokens"] == 23
        assert terminal.token_usage["output_tokens"] >= 7
    # TASK-1233: the run's done follows its teardown, so it can lag the
    # cancelled ASSISTANT_DONE.
    assert len(_run_dones(harness, request_id)) == (1 if done else 0)
    assert not [e for e in harness.events if e.kind == AgentEventKind.ERROR]


@pytest.mark.parametrize("result", [False, True], ids=["EOF", "ResultMessage"])
def test_disconnect_terminal_is_cancelled_not_success(monkeypatch, result):
    async def run():
        harness = _SendHarness()
        sdk = _SDKStream(result=result, delay_disconnect=True)
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: sdk)
        send = harness.send()
        await sdk.waiting.wait()
        # Exercise the cooperative path even if the SDK consumes task cancellation:
        # disconnect produces EOF/a ResultMessage before its await returns.
        harness._session_queue.signal_cancel(SESSION)
        disconnect = asyncio.create_task(sdk.disconnect())
        await sdk.disconnect_entered.wait()
        await send
        assert not disconnect.done()
        _assert_cancelled(harness)
        if result:
            assert harness.terminal()[0].token_usage["output_tokens"] == 11
        sdk.release_disconnect.set()
        await disconnect
    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_delayed_abort_never_cancels_successor_or_repeats_done(monkeypatch):
    async def run():
        harness = _SendHarness()
        first = _SDKStream(delay_disconnect=True)
        second = _SDKStream(result=True)
        clients = iter([first, second])
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: next(clients))
        first_send = harness.send()
        await first.waiting.wait()
        successor = harness.send("successor")
        await harness.queued.wait()
        abort = asyncio.create_task(harness.abort())
        await first.disconnect_entered.wait()
        # The cancelled terminal is out before the teardown (TASK-1232 P4);
        # the run's done waits for the teardown (TASK-1233).
        _assert_cancelled(harness, done=False)
        # Repeat while the teardown is pending: no second task.cancel
        # injection, and both replies wait for the same teardown.
        repeat = asyncio.create_task(harness.abort())
        for _ in range(5):
            await asyncio.sleep(0)
        assert not abort.done() and not repeat.done() and not first_send.done()
        # PE1: the session lock is held until the CLI is torn down.
        assert not second.waiting.is_set()
        first.release_disconnect.set()
        await asyncio.gather(first_send, abort, repeat, return_exceptions=True)
        assert first.disconnect_calls == 1
        _assert_cancelled(harness)
        replies = [c.args[1] for c in harness._publisher.publish_rpc_result.call_args_list]
        assert [r["detail"] for r in replies] == [
            "task_cancelled,teardown:disconnect=ok;signal=none;exited=unknown"
        ] * 2
        await second.waiting.wait()
        await harness.abort()  # stale target after the successor owns the session
        assert not successor.done()
        assert not harness._session_queue.cancel_event(SESSION).is_set()
        assert second.disconnect_calls == 0
        second.release_stream.set()
        await successor
        terminal, = harness.terminal("successor")
        assert terminal.raw == {}
        assert terminal.text == "partial answer"
        _assert_cancelled(harness)
    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_a_failed_attachment_save_ends_the_turn_with_its_reason(monkeypatch):
    monkeypatch.setattr("claude_code_bridge.send_turn.prepare_turn_files",
                        AsyncMock(side_effect=OSError("No space left on device")))

    async def run():
        harness = _SendHarness()
        await harness.send()
        error, = [e for e in harness.events if e.kind == AgentEventKind.ERROR]
        assert "No space left on device" in error.text
        harness.redis.xack.assert_awaited_once()

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_a_stop_goes_ahead_when_withdrawing_queued_steers_hangs(monkeypatch):
    monkeypatch.setattr("claude_code_bridge.command_ops.STOP_SWEEP_BOUND_S", 0.01)

    async def run():
        harness = _SendHarness()
        harness._session_queue.set_active_client(SESSION, SimpleNamespace(
            request_id="turn-request", sweep_for_stop=asyncio.Event().wait))
        await harness.abort()
        assert harness._session_queue.is_tombstoned(SESSION, "turn-request")

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_queued_cancellation_leaves_active_run_untouched(monkeypatch):
    async def run():
        harness = _SendHarness()
        sdk = _SDKStream(result=True)
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: sdk)
        active = harness.send()
        await sdk.waiting.wait()
        queued = harness.send("queued")
        await harness.queued.wait()
        await harness.abort("queued")
        await asyncio.gather(queued, return_exceptions=True)
        _assert_cancelled(harness, "queued", partial=False)
        assert not active.done()
        assert not harness._session_queue.cancel_event(SESSION).is_set()
        assert sdk.disconnect_calls == 0
        sdk.release_stream.set()
        await active
        assert harness.terminal()[0].raw == {}
    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_steer_defaults_to_next_and_requires_origin_for_user_lifecycle():
    async def run():
        harness = _SendHarness()
        active = SimpleNamespace(request_id="target-run", steer=AsyncMock(return_value=None),
                                 cancel_queued=AsyncMock())
        harness._session_queue.set_active_client(SESSION, active)
        await harness._handle_steer({
            "session_key": SESSION, "request_id": "steer-1",
            "target_request_id": "target-run", "message_id": "id-1",
            "message": "note", "origin": "user",
        }, "command-1", harness.redis)
        active.steer.assert_awaited_once_with(
            "note", priority="next", message_id="id-1", origin="user",
            framed_message=None, interrupt_item=None, steer_rpc_id="steer-1",
        )
        harness._publisher.publish_rpc_result.assert_called_once_with(
            "steer-1", {"ok": True, "detail": "steered", "active_request_id": "target-run", "can_escalate": False, "can_cancel": True},
        )
    asyncio.run(run())


def test_escalation_calls_active_run_without_resending_message():
    async def run():
        harness = _SendHarness()
        active = SimpleNamespace(request_id="target-run", steer=AsyncMock(),
                                 escalate=AsyncMock(return_value="escalated"))
        harness._session_queue.set_active_client(SESSION, active)
        fields = {
            "session_key": SESSION, "request_id": "escalate-1",
            "target_request_id": "target-run", "message_id": "id-1", "escalate": "1",
        }
        await harness._handle_steer(fields, "command-1", harness.redis)
        active.escalate.assert_awaited_once_with("id-1", interrupt_frame=None)
        active.steer.assert_not_awaited()
        harness._publisher.publish_rpc_result.assert_called_once_with(
            "escalate-1", {"ok": True, "detail": "escalated", "active_request_id": "target-run", "can_escalate": False, "can_cancel": False},
        )
    asyncio.run(run())


def test_steer_rpc_passes_app_rendered_framing_through():
    """TASK-1300: the bridge forwards registry text and the RPC id verbatim."""
    async def run():
        harness = _SendHarness()
        active = SimpleNamespace(request_id="target-run", steer=AsyncMock(return_value=None),
                                 escalate=AsyncMock(return_value="escalated"))
        harness._session_queue.set_active_client(SESSION, active)
        await harness._handle_steer({
            "session_key": SESSION, "request_id": "steer_delivery_d1_g2",
            "target_request_id": "target-run", "message_id": "id-1",
            "message": "note", "origin": "bot",
            "framed_message": "FRAMED note", "interrupt_item": "ITEM note",
        }, "command-1", harness.redis)
        active.steer.assert_awaited_once_with(
            "note", priority="next", message_id="id-1", origin="bot",
            framed_message="FRAMED note", interrupt_item="ITEM note",
            steer_rpc_id="steer_delivery_d1_g2",
        )
        await harness._handle_steer({
            "session_key": SESSION, "request_id": "escalate-1", "escalate": "1",
            "target_request_id": "target-run", "message_id": "id-1",
            "interrupt_frame": "FRAME <<steer_items>>",
        }, "command-2", harness.redis)
        active.escalate.assert_awaited_once_with("id-1", interrupt_frame="FRAME <<steer_items>>")
    asyncio.run(run())


def test_cancel_queued_targets_one_active_message_without_interrupting():
    async def run():
        harness = _SendHarness()
        active = SimpleNamespace(request_id="target-run", steer=AsyncMock(),
                                 cancel_queued=AsyncMock(return_value="cancelled"),
                                 taken_back={"id-1": "the whole message"}.get, joined_to={"id-1": "id-0"}.get)
        harness._session_queue.set_active_client(SESSION, active)
        await harness._handle_steer({
            "session_key": SESSION, "request_id": "cancel-1", "steer_action": "cancel",
            "target_request_id": "target-run", "message_id": "id-1",
        }, "command-1", harness.redis)
        active.cancel_queued.assert_awaited_once_with("id-1")
        active.steer.assert_not_awaited()
        harness._publisher.publish_rpc_result.assert_called_once_with(
            "cancel-1", {"ok": True, "detail": "cancelled", "active_request_id": "target-run", "can_escalate": False,
                         "can_cancel": False, "taken_back": "the whole message", "joined_to": "id-0"},
        )
    asyncio.run(run())


def test_escalation_validates_target_and_refuses_message_payload():
    async def run():
        harness = _SendHarness()
        active = SimpleNamespace(request_id="target-run", steer=AsyncMock())
        harness._session_queue.set_active_client(SESSION, active)
        base = {"session_key": SESSION, "request_id": "escalate-1", "escalate": "1"}
        cases = [
            ({"target_request_id": "other-run", "message_id": "id-1"}, "active_run_mismatch"),
            ({"target_request_id": "target-run", "message_id": "id-1", "message": "duplicate"}, "must not include message"),
            ({"target_request_id": "target-run"}, "requires message_id and target_request_id"),
            ({"message_id": "id-1"}, "requires message_id and target_request_id"),
        ]
        for i, (extra, error) in enumerate(cases):
            await harness._handle_steer(base | extra, f"command-{i}", harness.redis)
            assert error in harness._publisher.publish_rpc_result.call_args.args[1]["error"]
        active.steer.assert_not_awaited()
    asyncio.run(run())


@pytest.mark.parametrize("result", [False, True], ids=["EOF", "ResultMessage"])
def test_normal_completion_still_emits_one_success(monkeypatch, result):
    async def run():
        harness = _SendHarness()
        sdk = _SDKStream(result=result)
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: sdk)
        send = harness.send()
        await sdk.waiting.wait()
        sdk.release_stream.set()
        await send
        terminal, = harness.terminal()
        assert terminal.raw == {}
        assert terminal.text == "partial answer"
        assert terminal.trigger_message_id == "message-turn-request"
        # The fake SDK has no CLI process, so its reap is not proven.
        harness._publisher.publish_run_done.assert_called_once_with(
            "turn-request", teardown=TeardownReport("ok", "none", False))
    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_post_done_control_read_keeps_sdk_input_open(monkeypatch):
    async def run():
        harness = _SendHarness()

        class InputAwareSDK(_SDKStream):
            def __init__(self):
                super().__init__(result=True)
                self.input_closed = asyncio.Event()
                self.input_reader = None

            async def connect(self, prompt):
                async def read_input():
                    async for _ in prompt:
                        pass
                    self.input_closed.set()

                self.input_reader = asyncio.create_task(read_input())
                await asyncio.sleep(0)

            async def get_context_usage(self):
                await asyncio.sleep(0)  # Let a prematurely released input close.
                if self.input_closed.is_set():
                    raise RuntimeError("SDK control channel closed with input")
                assert harness.terminal(), "DONE must precede the control read"
                return {"totalTokens": 55, "maxTokens": 200,
                        "categories": [{"name": "System prompt", "tokens": 50}]}

            async def disconnect(self):
                await super().disconnect()
                await self.input_reader

        sdk = InputAwareSDK()
        harness._read_native_context_usage = ClaudeUsageMixin._read_native_context_usage
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: sdk)
        send = harness.send()
        await sdk.waiting.wait()
        sdk.release_stream.set()
        await send
        assert sdk.input_closed.is_set()
        assert harness.terminal()[0].kind is AgentEventKind.ASSISTANT_DONE
        updates = [event for event in harness.events if event.kind is AgentEventKind.USAGE_UPDATE
                   and event.token_usage and event.token_usage.get("context_breakdown")]
        assert len(updates) == 1
        assert updates[0].token_usage["resident_tokens"] == 55

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_abort_during_result_context_read_preserves_result_usage(monkeypatch):
    async def run():
        harness = _SendHarness()
        sdk = _SDKStream(result=True)
        reading_context = asyncio.Event()

        async def read_context(client):
            reading_context.set()
            await asyncio.Event().wait()

        harness._read_native_context_usage = read_context
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: sdk)
        send = harness.send()
        await sdk.waiting.wait()
        sdk.release_stream.set()
        await reading_context.wait()
        terminal, = harness.terminal()
        assert terminal.raw == {}, "DONE precedes the optional control read"
        await harness.abort()
        await asyncio.gather(send, return_exceptions=True)
        assert harness.terminal() == [terminal], "post-DONE abort cannot duplicate or relabel it"
        assert terminal.token_usage["output_tokens"] == 11
        assert not [event for event in harness.events if event.kind == AgentEventKind.USAGE_UPDATE
                    and event.token_usage and event.token_usage.get("usage_status") == "final"]
    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize(("replies", "breakdown", "elapsed"), [
    # beyond the old 0.9 s cap that dropped ~9% of breakdowns
    ([1.5], True, 1.5),
    # TASK-1700: a stuck first request is retried once and can recover
    ([NATIVE_CONTEXT_READ_TIMEOUT_S + 5, 0.4], True, NATIVE_CONTEXT_READ_TIMEOUT_S + 0.4),
    # both attempts stuck: the hold is bounded by attempts x cap
    ([NATIVE_CONTEXT_READ_TIMEOUT_S + 5] * 3, False,
     NATIVE_CONTEXT_READ_TIMEOUT_S * NATIVE_CONTEXT_READ_ATTEMPTS),
])
def test_native_context_read_retries_a_timeout_within_its_bound(replies, breakdown, elapsed):
    calls = []

    class Client:
        async def get_context_usage(self):
            calls.append(True)
            await asyncio.sleep(replies[len(calls) - 1])
            return {"totalTokens": 55}

    async def run():
        loop = asyncio.get_running_loop()
        started = loop.time()
        usage = await ClaudeUsageMixin._read_native_context_usage(Client())
        return usage, loop.time() - started

    usage, took = run_virtual(run())
    assert (usage == {"totalTokens": 55}) is breakdown
    assert took == pytest.approx(elapsed)
    assert len(calls) == min(len(replies), NATIVE_CONTEXT_READ_ATTEMPTS)


def test_native_context_read_error_is_not_retried():
    calls = []

    class Client:
        async def get_context_usage(self):
            calls.append(True)
            raise RuntimeError("control channel closed")

    assert asyncio.run(ClaudeUsageMixin._read_native_context_usage(Client())) is None
    assert len(calls) == 1


def test_queued_successor_waits_at_most_the_direct_context_bound(monkeypatch):
    async def run():
        harness = _SendHarness()
        first, second = _SDKStream(result=True), _SDKStream(result=True)
        clients = iter((first, second))
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: next(clients))
        reading = asyncio.Event()
        reads = []

        async def slow_context():
            reads.append(True)
            reading.set()
            await asyncio.Event().wait()

        first.get_context_usage = slow_context
        second.get_context_usage = AsyncMock(return_value=None)
        harness._read_native_context_usage = ClaudeUsageMixin._read_native_context_usage
        initial = harness.send()
        await first.waiting.wait()
        first.release_stream.set()
        await reading.wait()
        done, = harness.terminal()
        assert done.raw == {}
        loop = asyncio.get_running_loop()
        successor = harness.send("successor")
        await harness.queued.wait()
        assert not second.waiting.is_set()
        # Each SDK read attempt must time out at its virtual deadline, freeing
        # the lock for the queued turn without waiting for the stuck request.
        for attempt in range(1, NATIVE_CONTEXT_READ_ATTEMPTS + 1):
            assert not second.waiting.is_set()
            loop.advance(NATIVE_CONTEXT_READ_TIMEOUT_S)
            if attempt < NATIVE_CONTEXT_READ_ATTEMPTS:
                while len(reads) <= attempt:
                    await asyncio.sleep(0)
        await second.waiting.wait()
        assert len(reads) == NATIVE_CONTEXT_READ_ATTEMPTS
        assert first.disconnect_calls == 1
        second.release_stream.set()
        await asyncio.gather(initial, successor)
        assert len(harness.terminal("successor")) == 1
        finals = [event.token_usage for event in harness.events if event.run_id == "turn-request"
                  and event.kind == AgentEventKind.USAGE_UPDATE
                  and event.token_usage and event.token_usage.get("usage_status") == "final"]
        assert [usage.get("context_breakdown_status") for usage in finals] == ["unavailable"]
        assert not any("context_breakdown" in usage for usage in finals)

    run_timing(run())


def test_abort_after_terminal_during_cleanup_does_not_duplicate_done(monkeypatch):
    async def run():
        harness = _SendHarness()
        sdk = _SDKStream(result=True, delay_disconnect=True)
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: sdk)
        send = harness.send()
        await sdk.waiting.wait()
        sdk.release_stream.set()
        await sdk.disconnect_entered.wait()
        terminal, = harness.terminal()
        assert terminal.raw == {}
        # The abort lands mid-teardown: it must neither cut the teardown short
        # (PE1) nor publish a second terminal; its reply waits for the outcome.
        abort = asyncio.create_task(harness.abort())
        for _ in range(5):
            await asyncio.sleep(0)
        assert not send.done() and not abort.done()
        sdk.release_disconnect.set()
        await abort
        await asyncio.gather(send, return_exceptions=True)
        assert sdk.disconnect_calls == 1
        assert harness.terminal() == [terminal]
        harness._publisher.publish_run_done.assert_called_once_with(
            "turn-request", teardown=TeardownReport("ok", "none", False))
    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_abort_during_sdk_setup_emits_cancelled_terminal(monkeypatch):
    async def run():
        harness = _SendHarness()
        sdk = _SDKStream()
        connecting = asyncio.Event()

        async def connect(prompt):
            connecting.set()
            await asyncio.Event().wait()

        sdk.connect = connect
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: sdk)
        send = harness.send()
        await connecting.wait()
        await harness.abort()
        await asyncio.gather(send, return_exceptions=True)
        _assert_cancelled(harness, partial=False)
    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_session_only_abort_is_rejected(monkeypatch):
    async def run():
        harness = _SendHarness()
        sdk = _SDKStream(result=True)
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: sdk)
        send = harness.send()
        await sdk.waiting.wait()
        await harness._handle_rpc({
            "request_id": "rpc", "backend": "claude-code", "method": "chat.abort", "params": {"sessionKey": SESSION},
        }, "abort", harness.redis)
        reply = harness._publisher.publish_rpc_result.call_args.args[1]
        assert (reply["state"], reply["request_id"]) == ("error", "unknown")
        assert not send.done()
        assert sdk.disconnect_calls == 0
        sdk.release_stream.set()
        await send
    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_tool_use_block_start_publishes_pending_row_before_args() -> None:
    # TASK-3378: the row shows while the model is still writing long args.
    bridge = SimpleNamespace(_publish_event=Mock())
    blocks = StreamBlockState(bridge, "req", SESSION, [])
    seq, _ = blocks.on_event(
        {"type": "content_block_start", "content_block": {"type": "tool_use", "id": "tu1", "name": "Write"}}, 0,
    )
    assert seq == 1
    call = bridge._publish_event.call_args
    assert call.kwargs["kind"] == AgentEventKind.TOOL_PENDING
    assert call.kwargs["tool_name"] == "Write" and call.kwargs["tool_use_id"] == "tu1"


def test_pending_rows_name_the_response_that_asks_for_them() -> None:
    # TASK-3873: the UI draws a response's divider with the early row.
    bridge = SimpleNamespace(_publish_event=Mock())
    blocks = StreamBlockState(bridge, "req", SESSION, [])
    tool = {"type": "content_block_start", "content_block": {"type": "tool_use", "id": "tu1", "name": "Bash"}}
    args = {"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": '{"command": "ls'}}
    for frame in ({"type": "message_start", "message": {"id": "msg_1"}}, tool, args,
                  {"type": "message_start", "message": {}}, tool):
        blocks.on_event(frame, 0)
    assert [c.kwargs["extra_raw"] for c in bridge._publish_event.call_args_list] == [
        {"response_id": "msg_1"}, {"response_id": "msg_1"}, None,
    ]
