"""AnthropicChatClient: chat bots on key-reached Messages routes (TASK-3175).

Runs the real anthropic SDK against an in-memory SSE transport, so stream
parsing, request shape and tool-loop replay are checked end to end.
"""

from __future__ import annotations

import json

import pytest

anthropic = pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")

from llm_bawt.clients.anthropic_chat_client import AnthropicChatClient  # noqa: E402
from llm_bawt.models.message import Message  # noqa: E402
from llm_bawt.utils.config import Config  # noqa: E402

TOOLS = [{
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look a thing up",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
}]


def _sse(events: list[dict]) -> bytes:
    return "".join(
        f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events
    ).encode()


def _reply(blocks: list[dict], stop_reason: str) -> bytes:
    """A streamed message whose content is ``blocks``, delta by delta."""
    events: list[dict] = [{
        "type": "message_start",
        "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 0},
        },
    }]
    for i, block in enumerate(blocks):
        kind = block["type"]
        if kind == "thinking":
            start = {"type": "thinking", "thinking": "", "signature": ""}
            deltas = [
                {"type": "thinking_delta", "thinking": block["thinking"]},
                {"type": "signature_delta", "signature": block["signature"]},
            ]
        elif kind == "text":
            start = {"type": "text", "text": ""}
            deltas = [{"type": "text_delta", "text": block["text"]}]
        else:
            start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            deltas = [{"type": "input_json_delta", "partial_json": json.dumps(block["input"])}]
        events.append({"type": "content_block_start", "index": i, "content_block": start})
        events += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
        events.append({"type": "content_block_stop", "index": i})
    events.append({
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": 7},
    })
    events.append({"type": "message_stop"})
    return _sse(events)


def _client(*bodies: bytes) -> tuple[AnthropicChatClient, list[dict]]:
    sent: list[dict] = []
    queue = list(bodies)

    def record(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200, content=queue.pop(0), headers={"content-type": "text/event-stream"},
        )

    client = AnthropicChatClient("m", Config(), base_url="https://a.example", api_key="k")
    client.client = anthropic.Anthropic(
        api_key="k", base_url="https://a.example", max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(record)),
    )
    return client, sent


THINK = {"type": "thinking", "thinking": "need data", "signature": "sig-1"}
CALL = {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}}


def test_streams_reasoning_then_tool_call_with_messages_request_shape():
    client, sent = _client(_reply([THINK, {"type": "text", "text": "Checking."}, CALL], "tool_use"))
    out = list(client.stream_with_tools(
        [Message(role="system", content="be brief"), Message(role="user", content="hi")],
        tools_schema=TOOLS, temperature=0.4,
    ))

    assert out[0] == {"event": "reasoning", "text": "need data"}
    assert out[1] == "Checking."
    assert out[2] == {
        "tool_calls": [{
            "id": "toolu_1", "type": "function",
            "function": {"name": "lookup", "arguments": json.dumps({"q": "x"})},
        }],
        "content": "Checking.",
    }
    body = sent[0]
    assert body["stream"] is True
    assert body["system"] == "be brief"
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["max_tokens"] >= 16000
    assert body["tools"] == [{
        "name": "lookup", "description": "Look a thing up",
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
    }]
    assert body["tool_choice"] == {"type": "auto"}
    assert body["temperature"] == 0.4


def test_a_limit_the_catalog_sets_is_not_raised(monkeypatch):
    client, sent = _client(_reply([{"type": "text", "text": "ok"}], "end_turn"))
    monkeypatch.setattr(Config, "resolve_model", lambda self, ref, **_: {"max_tokens": 8192})
    list(client.stream_with_tools([Message(role="user", content="hi")]))
    assert sent[0]["max_tokens"] == 8192


def test_tool_loop_replays_thinking_blocks_and_sends_results_as_user_turn():
    client, sent = _client(
        _reply([THINK, CALL], "tool_use"),
        _reply([{"type": "text", "text": "Done."}], "end_turn"),
    )
    history = [Message(role="user", content="hi")]
    first = list(client.stream_with_tools(history, tools_schema=TOOLS))
    calls = first[-1]["tool_calls"]

    history += [
        Message(
            role="assistant", content="",
            tool_calls=[{"id": c["id"], "name": c["function"]["name"],
                         "arguments": c["function"]["arguments"]} for c in calls],
        ),
        Message(role="tool", content="found it", tool_call_id="toolu_1"),
        Message(role="system", content="use the result"),
    ]
    second = list(client.stream_with_tools(history, tools_schema=TOOLS))

    assert second == ["Done."]
    turns = sent[1]["messages"]
    assert turns[1] == {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "need data", "signature": "sig-1"},
        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}},
    ]}
    assert turns[2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "found it"},
        {"type": "text", "text": "[System note]\nuse the result"},
    ]}
    assert "system" not in sent[1]


def test_rejected_optional_field_is_dropped_and_retried_once():
    sent: list[dict] = []
    replies = [
        httpx2.Response(400, json={"type": "error", "error": {
            "type": "invalid_request_error",
            "message": "temperature is not supported for this model",
        }}),
        httpx2.Response(200, content=_reply([{"type": "text", "text": "ok"}], "end_turn"),
                        headers={"content-type": "text/event-stream"}),
    ]

    def record(request):
        sent.append(json.loads(request.content))
        return replies.pop(0)

    client = AnthropicChatClient("m", Config(), base_url="https://a.example", api_key="k")
    client.client = anthropic.Anthropic(
        api_key="k", base_url="https://a.example", max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(record)),
    )
    assert client.query([Message(role="user", content="hi")], temperature=0.2) == "ok"
    assert "temperature" in sent[0]
    assert "temperature" not in sent[1]


def test_rejection_naming_thinking_in_passing_drops_only_temperature():
    """Opus 5.5's real 400 names thinking while rejecting temperature; the
    client must keep thinking (visible reasoning) and drop temperature."""
    sent: list[dict] = []
    replies = [
        httpx2.Response(400, json={"type": "error", "error": {
            "type": "invalid_request_error",
            "message": "`temperature` may only be set to 1 when thinking is enabled or in adaptive mode.",
        }}),
        httpx2.Response(200, content=_reply([{"type": "text", "text": "ok"}], "end_turn"),
                        headers={"content-type": "text/event-stream"}),
    ]

    def record(request):
        sent.append(json.loads(request.content))
        return replies.pop(0)

    client = AnthropicChatClient("m", Config(), base_url="https://a.example", api_key="k")
    client.client = anthropic.Anthropic(
        api_key="k", base_url="https://a.example", max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(record)),
    )
    assert client.query([Message(role="user", content="hi")], temperature=0.2) == "ok"
    assert "temperature" not in sent[1]
    assert sent[1]["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert client._rejected_fields == {"temperature"}


def test_failed_tool_result_carries_is_error():
    """TASK-3482: a failed call reaches Anthropic as tool_result is_error."""
    client = AnthropicChatClient("m", Config(), base_url="https://a.example", api_key="k")
    _, turns = client._chat_turns([
        Message(role="user", content="go"),
        Message(role="assistant", content="", tool_calls=[
            {"id": "t1", "name": "a", "arguments": "{}"}, {"id": "t2", "name": "b", "arguments": "{}"}]),
        Message(role="tool", content="bad id", tool_call_id="t1", tool_error=True),
        Message(role="tool", content="ok", tool_call_id="t2"),
    ])
    assert turns[-1]["content"] == [
        {"type": "tool_result", "tool_use_id": "t1", "content": "bad id", "is_error": True},
        {"type": "tool_result", "tool_use_id": "t2", "content": "ok"},
    ]


def _prefix_checking_client(*bodies: bytes) -> tuple[AnthropicChatClient, list[dict]]:
    """A server that, like current Claude models, returns 400 for a thinking
    block replayed with a different system prompt or tools list than it was
    created with. Signatures in ``bodies`` must be unique."""
    sent: list[dict] = []
    queue = list(bodies)
    made_with: dict[str, str] = {}

    def record(request):
        body = json.loads(request.content)
        sent.append(body)
        prefix = json.dumps([body.get("system"), body.get("tools")])
        for i, turn in enumerate(body["messages"]):
            for j, block in enumerate(turn["content"] if isinstance(turn["content"], list) else []):
                if block["type"] == "thinking" and made_with[block["signature"]] != prefix:
                    return httpx2.Response(400, json={"type": "error", "error": {
                        "type": "invalid_request_error",
                        "message": f"messages.{i}.content.{j}: Invalid `signature` in `thinking` block. "
                                   "The block is bound to a different conversation. Remove the block, or set "
                                   "`thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\".",
                    }})
        reply = queue.pop(0)
        for line in reply.decode().splitlines():
            if line.startswith("data: ") and "signature_delta" in line:
                made_with[json.loads(line[6:])["delta"]["signature"]] = prefix
        return httpx2.Response(200, content=reply, headers={"content-type": "text/event-stream"})

    client = AnthropicChatClient("m", Config(), base_url="https://a.example", api_key="k")
    client.client = anthropic.Anthropic(
        api_key="k", base_url="https://a.example", max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(record)),
    )
    return client, sent


def _tool(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}}


def _signatures(body: dict) -> list[str]:
    return [b["signature"] for t in body["messages"] if isinstance(t["content"], list)
            for b in t["content"] if b["type"] == "thinking"]


def test_tools_loaded_mid_reply_drop_stale_thinking_and_keep_going():
    """TASK-3952: two tool loads in one reply, then a follow-up turn."""
    def step(n):
        return _reply([{**THINK, "signature": f"sig-{n}"}, {**CALL, "id": f"toolu_{n}"}], "tool_use")

    client, sent = _prefix_checking_client(
        step(1), step(2), step(3), step(4),
        _reply([{"type": "text", "text": "Done."}], "end_turn"),
        _reply([{"type": "text", "text": "Again."}], "end_turn"),
    )
    history = [Message(role="user", content="hi")]
    # A tool loads before rounds 2 and 4; rounds 3 and 5 keep the same list.
    a, ab, abc = [_tool("a")], [_tool("a"), _tool("b")], [_tool("a"), _tool("b"), _tool("c")]
    for tools in (a, ab, ab, abc):
        call = list(client.stream_with_tools(history, tools_schema=tools))[-1]["tool_calls"][0]
        history += [
            Message(role="assistant", content="", tool_calls=[
                {"id": call["id"], "name": "lookup", "arguments": call["function"]["arguments"]}]),
            Message(role="tool", content="ok", tool_call_id=call["id"]),
        ]
    assert list(client.stream_with_tools(history, tools_schema=abc)) == ["Done."]

    # One refused request per load; thinking made since the load is replayed.
    assert [_signatures(b) for b in sent] == [
        [], ["sig-1"], [], ["sig-2"], ["sig-2", "sig-3"], [], ["sig-4"]]
    assert [b["type"] for b in sent[2]["messages"][1]["content"]] == ["tool_use"]
    assert all(b["thinking"] == {"type": "adaptive", "display": "summarized"} for b in sent)
    assert client._rejected_fields == set()

    history += [Message(role="assistant", content="Done."), Message(role="user", content="more")]
    follow_up = [Message(role="system", content="new prompt"), *history]
    assert list(client.stream_with_tools(follow_up, tools_schema=abc)) == ["Again."]


def test_stale_thinking_error_is_retried_only_once():
    sent: list[dict] = []

    def refuse(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(400, json={"type": "error", "error": {
            "type": "invalid_request_error", "message": "The block is bound to a different conversation."}})

    client, _ = _client()
    client.client = anthropic.Anthropic(
        api_key="k", base_url="https://a.example", max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(refuse)),
    )
    with pytest.raises(anthropic.BadRequestError):
        list(client.stream_with_tools([Message(role="user", content="hi")]))
    assert len(sent) == 2
