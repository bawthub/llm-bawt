"""DB-free public completion adapter tests: observation is not submission."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.service import chat_response_adapter as adapter
from llm_bawt.service.routes import botchat, chat
from tests.service_stub import ServiceStub

RECEIPT = {
    "object": "chat.completion.queued", "status": "QUEUED",
    "delivery_id": "delivery-1", "user_message_id": "00000000-0000-4000-8000-000000000001",
}
BODY = {"model": "test-model", "messages": [{"role": "user", "content": "hello"}]}


def _client(monkeypatch, *, botchat_route=False, stream_events=None):
    async def stream(_request):
        for event in stream_events or []:
            yield event

    service = ServiceStub(chat_completion=AsyncMock(return_value=dict(RECEIPT)),
                              chat_completion_stream=stream)
    route = botchat if botchat_route else chat
    monkeypatch.setattr(route, "get_service", lambda: service)
    app = FastAPI()
    app.include_router(route.router)
    path = ("/v1/botchat/test-bot/operator/chat/completions" if botchat_route
            else "/v1/chat/completions")
    return TestClient(app), service, path


def test_nonstream_receipt_waits_on_exact_original(monkeypatch):
    observer = AsyncMock(return_value={"status": "DELIVERED", "response_text": "hello back"})
    monkeypatch.setattr(adapter, "observe_receipt", observer)
    client, service, path = _client(monkeypatch)
    with client:
        response = client.post(path, json={**BODY, "stream": False})
    assert response.status_code == 200
    assert response.json()["object"] == "chat.completion"
    assert response.json()["choices"][0]["message"]["content"] == "hello back"
    assert response.json()["usage"] is None  # Unknown is not zero measured tokens.
    observer.assert_awaited_once()
    assert observer.await_args.args[0] is service
    assert observer.await_args.args[2] == RECEIPT
    service.chat_completion.assert_awaited_once()


@pytest.mark.parametrize("headers", [
    {},
    {"X-LLM-Bawt-Response-Mode": "openai"},  # retired opt-in, now ignored
    {"X-LLM-Bawt-Response-Mode": "legacy"},  # no value brings receipts back
    {"X-LLM-Bawt-Admission-Events": "comment"},
])
@pytest.mark.parametrize("stream", [False, True])
def test_no_caller_receives_a_queued_receipt(monkeypatch, headers, stream):
    """TASK-1144: the 202 / receipt-frame shortcut is gone for every caller."""
    events = [f"data: {json.dumps(RECEIPT)}\n\n", "data: [DONE]\n\n"]
    observer = AsyncMock(return_value={"status": "DELIVERED", "response_text": "hello back"})
    monkeypatch.setattr(adapter, "observe_receipt", observer)
    client, service, path = _client(monkeypatch, stream_events=events)
    with client:
        response = client.post(path, json={**BODY, "stream": stream}, headers=headers)
    assert response.status_code == 200
    if stream:
        frames = [line[6:] for line in response.text.split("\n\n") if line.startswith("data: ")]
        assert all("chat.completion.queued" not in frame for frame in frames)
        assert json.loads(frames[0])["choices"][0]["delta"]["content"] == "hello back"
        assert frames[-1] == "[DONE]"
        service.chat_completion.assert_not_awaited()
    else:
        assert response.json()["object"] == "chat.completion"
        assert response.json()["choices"][0]["message"]["content"] == "hello back"
        service.chat_completion.assert_awaited_once()
    observer.assert_awaited_once()


def test_botchat_stream_preserves_legacy_pending_receipt_failure_shape(monkeypatch):
    events = [f"data: {json.dumps(RECEIPT)}\n\n", "data: [DONE]\n\n"]
    client, service, path = _client(monkeypatch, botchat_route=True, stream_events=events)
    with client:
        response = client.post(path, json={**BODY, "stream": True})
    chunks = [line[6:] for line in response.text.split("\n\n") if line.startswith("data: ")]
    assert chunks[-1] == "[DONE]"
    assert json.loads(chunks[0])["object"] == "service.warning"
    assert json.loads(chunks[-2])["choices"][0]["finish_reason"] == "stop"
    service.chat_completion.assert_not_awaited()


@pytest.mark.parametrize("reply,code", [
    ({"status": "FAILED", "error": "bridge rejected"}, 502),
    ({"status": "UNRESOLVED"}, 502),
    ({"status": "IN_FLIGHT"}, 504),
])
def test_nonstream_failure_never_returns_receipt(monkeypatch, reply, code):
    monkeypatch.setattr(adapter, "observe_receipt", AsyncMock(return_value=reply))
    client, service, path = _client(monkeypatch)
    with client:
        response = client.post(path, json=BODY)
    assert response.status_code == code
    assert "choices" not in response.json()
    service.chat_completion.assert_awaited_once()


@pytest.mark.parametrize("reply,text", [
    # TASK-2295: early Stop (no output) and late Stop (partial saved).
    ({"status": "FAILED", "stopped": True, "response_text": ""}, ""),
    ({"status": "FAILED", "stopped": True, "response_text": "partial"}, "partial"),
    ({"status": "CANCELLED", "stopped": True, "response_text": ""}, ""),
])
@pytest.mark.parametrize("stream", [False, True])
def test_stopped_agent_turn_answers_like_a_stopped_chat_turn(monkeypatch, reply, text, stream):
    events = [": connected\n\n", f"data: {json.dumps(RECEIPT)}\n\n", "data: [DONE]\n\n"]
    monkeypatch.setattr(adapter, "observe_receipt", AsyncMock(return_value=reply))
    client, _service, path = _client(monkeypatch, stream_events=events)
    with client:
        response = client.post(path, json={**BODY, "stream": stream})
    assert response.status_code == 200
    if stream:
        chunks = [line[6:] for line in response.text.split("\n\n") if line.startswith("data: ")]
        assert chunks[-1] == "[DONE]"
        assert all("error" not in json.loads(item) for item in chunks[:-1])
        assert json.loads(chunks[0])["choices"][0]["delta"]["content"] == text
        assert json.loads(chunks[1])["choices"][0]["finish_reason"] == "stop"
    else:
        choice = response.json()["choices"][0]
        assert choice["finish_reason"] == "stop"
        assert choice["message"]["content"] == text


@pytest.mark.parametrize("reply,status", [
    ({"status": "DELIVERED", "response_text": "the answer"}, 200),
    ({"status": "IN_FLIGHT"}, 504),
    ({"status": "FAILED", "error": "bridge rejected"}, 502),
])
def test_stream_receipt_exact_reply_or_error(monkeypatch, reply, status):
    events = [": connected\n\n", f"data: {json.dumps(RECEIPT)}\n\n", "data: [DONE]\n\n"]
    observer = AsyncMock(return_value=reply)
    monkeypatch.setattr(adapter, "observe_receipt", observer)
    client, service, path = _client(monkeypatch, stream_events=events)
    with client:
        response = client.post(path, json={**BODY, "stream": True})
    # TASK-1418: a reply failure before any output is the real HTTP status,
    # with the same status the non-stream route gives it.
    assert response.status_code == status
    if status == 200:
        chunks = [line[6:] for line in response.text.split("\n\n") if line.startswith("data: ")]
        assert all("chat.completion.queued" not in item for item in chunks)
        assert chunks[-1] == "[DONE]"
        assert json.loads(chunks[0])["choices"][0]["delta"]["content"] == "the answer"
        assert json.loads(chunks[1])["choices"][0]["finish_reason"] == "stop"
    else:
        assert "choices" not in response.json()
    observer.assert_awaited_once()
    service.chat_completion.assert_not_awaited()


@pytest.mark.parametrize("warning", ["request_failed: denied", "stream_interrupted: dropped"])
def test_stream_failure_never_emits_success_trailer(monkeypatch, warning):
    events = ["data: " + json.dumps({"object": "service.warning", "warnings": [warning]}) + "\n\n",
              'data: {"object":"chat.completion.chunk","choices":[{"finish_reason":"stop"}]}\n\n',
              "data: [DONE]\n\n"]
    client, service, path = _client(monkeypatch, stream_events=events)
    with client:
        response = client.post(path, json={**BODY, "stream": True})
    assert "[DONE]" not in response.text
    assert "finish_reason" not in response.text
    # TASK-1418: the failure precedes any output, so it is an HTTP error.
    assert response.status_code == 502
    assert response.json()["detail"] == warning
    service.chat_completion.assert_not_awaited()


@pytest.mark.parametrize(("warning", "status"), [
    ("request_failed: system_frozen: maintenance", 503),
    ("request_failed: system_held: restart", 409),
])
def test_gate_refusal_keeps_its_typed_status(monkeypatch, warning, status):
    # TASK-3295: a freeze refusal was a bare 502, so no refusal card showed.
    events = ["data: " + json.dumps({"object": "service.warning", "warnings": [warning]}) + "\n\n"]
    client, _service, path = _client(monkeypatch, stream_events=events)
    with client:
        response = client.post(path, json={**BODY, "stream": True})
    assert response.status_code == status
    assert response.json()["detail"] == warning


@pytest.mark.parametrize("warning", ["request_failed: denied", "stream_interrupted: dropped"])
def test_stream_failure_after_output_stays_in_band(monkeypatch, warning):
    events = ['data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n',
              "data: " + json.dumps({"object": "service.warning", "warnings": [warning]}) + "\n\n",
              "data: [DONE]\n\n"]
    client, _service, path = _client(monkeypatch, stream_events=events)
    with client:
        response = client.post(path, json={**BODY, "stream": True})
    assert response.status_code == 200
    assert "[DONE]" not in response.text
    assert json.loads(response.text.strip().split("\n\n")[-1][6:])["error"]["message"] == warning


def test_negotiated_admission_comment_is_not_an_openai_data_frame(monkeypatch):
    events = [f"data: {json.dumps(RECEIPT)}\n\n", "data: [DONE]\n\n"]
    monkeypatch.setattr(adapter, "observe_receipt", AsyncMock(
        return_value={"status": "DELIVERED", "response_text": "answer"},
    ))
    client, _service, path = _client(monkeypatch, stream_events=events)
    with client:
        response = client.post(
            path, json={**BODY, "stream": True},
            headers={"X-LLM-Bawt-Admission-Events": "comment"},
        )
    assert f": llm-bawt-admission {json.dumps(RECEIPT)}\n\n" in response.text
    assert f"data: {json.dumps(RECEIPT)}\n\n" not in response.text
    assert response.text.endswith("data: [DONE]\n\n")


def test_comment_consumer_can_disconnect_before_observer_starts(monkeypatch):
    from llm_bawt.service.schemas import ChatCompletionRequest, ChatMessage

    observer = AsyncMock(side_effect=AssertionError("observer started after consumer left"))
    monkeypatch.setattr(adapter, "observe_receipt", observer)

    async def stream(_request):
        yield f"data: {json.dumps(RECEIPT)}\n\n"
        yield "data: [DONE]\n\n"

    request = ChatCompletionRequest(
        model="test-model", bot_id="test-bot", user="operator", stream=True,
        messages=[ChatMessage(role="user", content="hello")],
    )
    service = SimpleNamespace(chat_completion_stream=stream)

    async def consume_comment_only():
        events = adapter.completion_stream(service, request, admission_comment=True)
        first = await anext(events)
        assert first.startswith(": llm-bawt-admission ")
        await events.aclose()

    asyncio.run(consume_comment_only())
    observer.assert_not_awaited()


def test_delivery_in_flight_is_observed_until_terminal(monkeypatch):
    from llm_bawt.service.delivery_reply import wait_for_delivery_reply

    record = SimpleNamespace(id="delivery-1", status="IN_FLIGHT", last_error=None,
                             target_bot_id="test-bot", author_entity_type="user",
                             author_entity_id="operator", user_message_id=RECEIPT["user_message_id"],
                             turn_id="turn-1", delivery_mode="turn",
                             metadata={"ordinary_chat": {"digest": "test"}})
    delivery = SimpleNamespace(get=lambda _id: record)
    polled = asyncio.Event()
    resume = asyncio.Event()

    async def wait_for_next_poll(_delay):
        polled.set()
        await resume.wait()

    monkeypatch.setattr("llm_bawt.service.delivery_reply.asyncio.sleep", wait_for_next_poll)
    turn = SimpleNamespace(ended_at=1, status="ok", error_text=None,
                           bot_id="test-bot", user_id="operator",
                           trigger_message_id=RECEIPT["user_message_id"], response_text="done")
    turns = SimpleNamespace(get_turn=lambda _id: turn)

    async def wait():
        task = asyncio.create_task(wait_for_delivery_reply(
            delivery, turns, "delivery-1", bot_id="test-bot", user_id="operator",
            user_message_id=RECEIPT["user_message_id"], timeout_seconds=2,
        ))
        await asyncio.wait_for(polled.wait(), timeout=1)
        assert not task.done()
        record.status = "DELIVERED"
        resume.set()
        return await task

    assert asyncio.run(wait())["response_text"] == "done"


def _sse(payload):
    return f"data: {json.dumps(payload)}\n\n"


def _chunk(delta, finish_reason=None):
    return _sse({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]})


TEXT = _chunk({"content": "hi"})
STOP = _chunk({}, "stop")
EXTENSIONS = [
    _sse({"object": "service.warning", "model": "m", "warnings": ["model fallback"]}),
    _chunk({"reasoning_content": "thinking"}),  # chunk-shaped, but no standard field
    _chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "text_offset": 0,
                            "function": {"name": "time", "arguments": "{}"}}]}),
    _chunk({}, "tool_calls"),
    _sse({"object": "chat.completion.usage", "turn_id": "t", "token_usage": {}}),
    _sse({"object": "service.animation", "animation": "wave"}),
    _sse({"object": "tool.await_result", "tool_use_id": "q1"}),
]
DIRECT = [": connected\n\n", TEXT, *EXTENSIONS, STOP, "data: [DONE]\n\n"]


@pytest.mark.parametrize("headers,expected_extensions", [
    # Stock OpenAI client: server-run tools and sidecars never reach it.
    ({}, []),
    # BawtHub proxy that predates extension negotiation: frames unchanged.
    ({"X-LLM-Bawt-Admission-Events": "comment"}, EXTENSIONS),
    # Negotiated: the exact legacy JSON, carried as an SSE comment.
    ({"X-LLM-Bawt-Admission-Events": "comment", "X-LLM-Bawt-Extension-Events": "comment"},
     [": llm-bawt-event " + frame[6:] for frame in EXTENSIONS]),
    ({"X-LLM-Bawt-Extension-Events": "comment"},
     [": llm-bawt-event " + frame[6:] for frame in EXTENSIONS]),
])
def test_openai_stream_extension_frames_follow_negotiation(monkeypatch, headers, expected_extensions):
    client, service, path = _client(monkeypatch, stream_events=DIRECT)
    with client:
        response = client.post(path, json={**BODY, "stream": True}, headers=headers)
    assert response.text == "".join([": connected\n\n", TEXT, *expected_extensions,
                                     STOP, "data: [DONE]\n\n"])
    service.chat_completion.assert_not_awaited()


def test_comment_mode_translates_back_to_the_frames_bawthub_renders(monkeypatch):
    """BawtHub's proxy rewrites ': llm-bawt-event ' to 'data: '. For what
    chat_streaming emits (reasoning, tools, sidecars, content in between), the
    result must equal the legacy frames, so reasoning keeps its chunk shape and
    its order relative to content."""
    stream = [": connected\n\n", _chunk({"role": "assistant", "content": "a"}),
              _chunk({"reasoning_content": "r1"}), TEXT, *EXTENSIONS,
              _chunk({"reasoning_content": "r2"}), _chunk({"content": "b"}), STOP, "data: [DONE]\n\n"]
    outputs = {}
    for mode, headers in {"data": {"X-LLM-Bawt-Admission-Events": "comment"},
                          "comment": {"X-LLM-Bawt-Extension-Events": "comment"}}.items():
        client, _service, path = _client(monkeypatch, stream_events=stream)
        with client:
            outputs[mode] = client.post(path, json={**BODY, "stream": True},
                                        headers=headers).text
    assert outputs["data"] == "".join(stream)
    assert ": llm-bawt-event " in outputs["comment"]
    assert outputs["comment"].replace(": llm-bawt-event ", "data: ") == outputs["data"]


MIXED = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m", "turn_id": "t",
         "choices": [{"index": 0, "delta": {"content": "hi", "reasoning_content": "r"},
                      "finish_reason": None, "text_offset": 3}]}
MIXED_STANDARD = _sse({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
                       "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]})
MIXED_EXTENSION = ": llm-bawt-event " + json.dumps({
    "id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m", "turn_id": "t",
    "choices": [{"index": 0, "text_offset": 3, "delta": {"reasoning_content": "r"},
                 "finish_reason": None}],
}) + "\n\n"


@pytest.mark.parametrize("headers,expected", [
    ({}, [MIXED_STANDARD]),
    ({"X-LLM-Bawt-Admission-Events": "comment"}, [_sse(MIXED)]),
    ({"X-LLM-Bawt-Extension-Events": "comment"}, [MIXED_STANDARD, MIXED_EXTENSION]),
])
def test_mixed_chunk_splits_standard_fields_from_extensions(monkeypatch, headers, expected):
    client, _service, path = _client(monkeypatch, stream_events=[_sse(MIXED), STOP, "data: [DONE]\n\n"])
    with client:
        response = client.post(path, json={**BODY, "stream": True}, headers=headers)
    assert response.text == "".join([*expected, STOP, "data: [DONE]\n\n"])


@pytest.mark.parametrize("extra", [
    {"busy": True, "steer_capable": False, "wait_reason": {"kind": "turn_running"}},
    {"busy": True, "wait_reason": {"kind": "system_hold"}},
    {"busy": False, "steer_capable": False, "wait_reason": {"kind": "system_hold"}},
])
def test_busy_voice_receipt_waits_for_the_exact_reply(monkeypatch, extra):
    # TASK-3212: a voice turn queued behind a busy or held bot is observed to
    # its exact reply, never ended with voice_step_unavailable.
    receipt = {**RECEIPT, **extra}
    events = [f"data: {json.dumps(receipt)}\n\n", "data: [DONE]\n\n"]
    observer = AsyncMock(return_value={"status": "DELIVERED", "response_text": "late answer"})
    monkeypatch.setattr(adapter, "observe_receipt", observer)
    from llm_bawt.service import voice_step

    step = AsyncMock(return_value=None)
    monkeypatch.setattr(voice_step, "observe_voice_step", step)
    client, service, path = _client(monkeypatch, stream_events=events)
    with client:
        response = client.post(
            path, json={**BODY, "stream": True, "voice_input": True},
            headers={"X-LLM-Bawt-Admission-Events": "comment"},
        )
    assert response.status_code == 200
    assert "voice_step_unavailable" not in response.text
    chunks = [line[6:] for line in response.text.split("\n\n") if line.startswith("data: ")]
    assert json.loads(chunks[0])["choices"][0]["delta"]["content"] == "late answer"
    assert chunks[-1] == "[DONE]"
    observer.assert_awaited_once()
    step.assert_not_awaited()
    service.chat_completion.assert_not_awaited()


@pytest.mark.parametrize("text", ["", "Once upon"])
@pytest.mark.parametrize("own_client", [True, False])
def test_a_reply_replaced_by_a_newer_message_is_never_a_blank_answer(monkeypatch, text, own_client):
    """TASK-4140: other programs get an error they won't retry; BawtHub's own chat stays quiet."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from llm_bawt.service.openai_stream import ChunkFormat
    from llm_bawt.service.routes import botchat, chat
    from llm_bawt.utils.provider_errors import ReplyReplaced

    async def stream(_request):
        fmt = ChunkFormat("model")
        for part in text.split():
            yield fmt.text(part)
        for event in fmt.stop(finish="cancelled"):
            yield event

    async def complete(_request):
        raise ReplyReplaced()

    service = SimpleNamespace(chat_completion_stream=stream, chat_completion=complete)
    app = FastAPI()
    for module in (chat, botchat):
        monkeypatch.setattr(module, "get_service", lambda: service)
        app.include_router(module.router)
    monkeypatch.setattr(chat, "_reject_unknown_bot", lambda *_a: None)
    client = TestClient(app)
    body = {"bot_id": "helper", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    headers = {"X-LLM-Bawt-Extension-Events": "comment"} if own_client else {}
    reply = client.post("/v1/chat/completions", json=body, headers=headers)
    if own_client or text:
        finish = "cancelled" if own_client else "length"
        assert reply.status_code == 200 and f'"finish_reason": "{finish}"' in reply.text
        assert "[DONE]" in reply.text and "error" not in reply.text
        return
    assert reply.status_code == 499 and "newer message" in reply.text
    streamed = client.post("/v1/botchat/helper/user/chat/completions", json=body)
    assert '"code": 499' in streamed.text and "[DONE]" not in streamed.text
    for path in ("/v1/chat/completions", "/v1/botchat/helper/user/chat/completions"):
        whole = client.post(path, json={**body, "stream": False})
        assert whole.status_code == 499 and "newer message" in whole.text
