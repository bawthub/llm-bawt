"""TASK-4102: a line Claude says between tool calls is reply text, not thinking."""

import base64
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent_bridge.events import AgentEventKind
from claude_code_bridge.narration import is_narration
from claude_code_bridge.send_stream_events import StreamBlockState

TEXT, THINKING = AgentEventKind.ASSISTANT_DELTA, AgentEventKind.REASONING_DELTA


def _field(number: int, data: bytes) -> bytes:
    assert len(data) < 128
    return bytes([number << 3 | 2, len(data)]) + data


def _signature(kind: bytes) -> str:
    # The envelope seen on real blocks: version, {header{..., kind}, sealed bytes}, flag.
    header = b"\x08\x24\x18\x02\x38\x01" + _field(8, kind)
    body = _field(1, header) + _field(2, b"\x00" * 12) + _field(5, b"narration thinking")
    return base64.b64encode(b"\x08\x04" + _field(2, body) + b"\x18\x01").decode()


NARRATION, REASONING = _signature(b"narration"), _signature(b"thinking")


@pytest.mark.parametrize("signature, expected", [
    (NARRATION, True),
    (REASONING, False),
    (_signature(b"narration2"), False),
    (base64.b64encode(b"narration").decode(), False),
    (base64.b64encode(base64.b64decode(NARRATION)[:12]).decode(), False),
    ("reasoning:msg_1", False),
    ("not base64 \u2713", False),
    ("", False),
])
def test_only_a_narration_signature_counts(signature, expected) -> None:
    assert is_narration(signature) is expected


def _run(*blocks, model="claude-test"):
    """Stream one response; return (published events, reply text, side effects)."""
    bridge = SimpleNamespace(_publish_event=Mock())
    text_parts: list[str] = []
    state = StreamBlockState(bridge, "req", "session", text_parts)
    frames = [{"type": "message_start", "message": {"id": "msg_1", "model": model}}]
    for kind, *rest in blocks:
        start = {"type": kind}
        if kind == "tool_use":
            start |= {"name": "Bash", "id": "tu1"}
        frames.append({"type": "content_block_start", "content_block": start})
        if kind == "text":
            frames.append({"type": "content_block_delta",
                           "delta": {"type": "text_delta", "text": rest[0]}})
        elif kind == "thinking":
            chunks, signature = rest
            frames += [{"type": "content_block_delta",
                        "delta": {"type": "thinking_delta", "thinking": c}} for c in chunks]
            frames.append({"type": "content_block_delta",
                           "delta": {"type": "signature_delta", "signature": signature}})
        frames.append({"type": "content_block_stop"})
    seq, progressed = 0, False
    for frame in frames:
        seq, side_effect = state.on_event(frame, seq)
        progressed |= side_effect
    calls = bridge._publish_event.call_args_list
    assert [c.args[2] for c in calls] == list(range(1, seq + 1))
    return [(c.kwargs["kind"], c.kwargs.get("text")) for c in calls], "".join(text_parts), progressed


def test_narration_is_reply_text_before_its_tool() -> None:
    events, reply, progressed = _run(
        ("thinking", ["Found it. ", "Fixing now."], NARRATION), ("tool_use",),
    )
    assert events == [(TEXT, "Found it. Fixing now."), (AgentEventKind.TOOL_PENDING, None)]
    assert reply == "Found it. Fixing now."
    assert progressed


def test_real_thinking_stays_thinking() -> None:
    events, reply, progressed = _run(("thinking", ["Compare ", "both."], REASONING))
    assert events == [(THINKING, "Compare both.")]
    assert reply == ""
    assert progressed


def test_thinking_narration_and_text_each_land_once_in_their_lane() -> None:
    events, reply, _ = _run(
        ("thinking", ["Plan A."], REASONING),
        ("thinking", ["Plan B."], REASONING),
        ("text", "Hello."),
        ("thinking", ["Checking the log."], NARRATION),
        ("text", "Done."),
    )
    assert events == [
        (THINKING, "Plan A."), (THINKING, "\n\n"), (THINKING, "Plan B."),
        (TEXT, "Hello."), (TEXT, "\n\n"), (TEXT, "Checking the log."),
        (TEXT, "\n\n"), (TEXT, "Done."),
    ]
    assert reply == "Hello.\n\nChecking the log.\n\nDone."


def test_empty_narration_publishes_nothing() -> None:
    assert _run(("thinking", [""], NARRATION)) == ([], "", False)


@pytest.mark.parametrize("model", [
    "openai/some-model",
    "claude-sonnet-5", "claude-opus-5[1m]", "claude-fable-5-1", "claude-haiku-4-5-20251001",
    "claude-opus-4-20250514", "claude-3-5-haiku-20241022",
])
def test_a_model_that_never_narrates_streams_its_thinking_live(model) -> None:
    events, reply, _ = _run(("thinking", ["one ", "two"], REASONING), model=model)
    assert events == [(THINKING, "one "), (THINKING, "two")]
    assert reply == ""


@pytest.mark.parametrize("model", [
    "claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5-20261101", "claude-opus-5-6[1m]",
    "claude-opus-6", "claude-new-name",
])
def test_a_model_that_can_narrate_has_its_line_shown_as_reply_text(model) -> None:
    events, reply, _ = _run(("thinking", ["On ", "it."], NARRATION), model=model)
    assert events == [(TEXT, "On it.")]
    assert reply == "On it."
