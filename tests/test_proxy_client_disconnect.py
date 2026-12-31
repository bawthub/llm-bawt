"""TASK-4042: when the caller goes away, the request to the model is closed.

A real proxy sits between a raw client socket and a fake model server, because
the bug lives in how a dropped connection reaches the upstream request.
"""
import asyncio
import json

import httpx
import pytest

from claude_code_bridge.proxy import claude_oauth
from claude_code_bridge.proxy.adapters import openai as openai_adapter
from claude_code_bridge.proxy.app import ProxyServer
from claude_code_bridge.proxy.request_context import LOCAL_BASE_URL_HEADER, REQUEST_HEADER
from claude_code_bridge.proxy.turn_pass import TurnPass

#: Only bounds a hang; a passing run is woken by the event itself.
LIMIT_S = 10

START = {"type": "message_start", "message": {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
    "stop_reason": None, "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 0},
}}
BLOCK = {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
DELTA = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}

HEADERS = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n"
FIRST_TOKENS = b"".join(
    f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in (START, BLOCK, DELTA)
)
STAGES = {
    "before_headers": b"",
    "before_first_token": HEADERS,
    "mid_stream": HEADERS + FIRST_TOKENS,
    "mid_send": HEADERS + FIRST_TOKENS,
}


class SlowModel:
    """Sends ``opening``, then goes quiet and records when the caller hangs up."""

    def __init__(self, opening):
        self.opening = opening
        self.requests = 0
        self.serving = asyncio.Event()
        self.hung_up = asyncio.Event()

    async def handle(self, reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        length = next(int(line.split(b":")[1]) for line in head.split(b"\r\n")
                      if line.lower().startswith(b"content-length:"))
        await reader.readexactly(length)
        self.requests += 1
        writer.write(self.opening)
        await writer.drain()
        self.serving.set()
        try:
            await reader.read()
        except ConnectionError:
            pass
        self.hung_up.set()
        writer.close()


def _stuck_sending(app, stuck):
    """``app`` for a caller too slow to take any of the reply: its first chunk never finishes sending."""
    async def wrapped(scope, receive, send):
        async def send_until_body(message):
            if message.get("body"):
                stuck.set()
                await asyncio.Event().wait()
            await send(message)

        await app(scope, receive, send_until_body if scope["type"] == "http" else send)

    return wrapped


async def _hang_up(monkeypatch, stage, *, model_name="local/m", path="/v1/messages", stream=True):
    model = SlowModel(STAGES[stage])
    upstream = await asyncio.start_server(model.handle, "127.0.0.1", 0)
    upstream_url = f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
    monkeypatch.setenv(openai_adapter.BASE_URL_ENV, upstream_url)
    monkeypatch.setattr(openai_adapter, "provider_api_key", lambda *_, **_kw: "test-key")
    monkeypatch.setattr(claude_oauth, "_fetch_broker_token", lambda **_: ("test-token", None))
    build_request = httpx.AsyncClient.build_request

    def to_the_fake(client, method, url, **kwargs):
        if httpx.URL(url).host == "api.anthropic.com":
            url = f"{upstream_url}/v1/messages"
        return build_request(client, method, url, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "build_request", to_the_fake)
    proxy = ProxyServer()
    stuck = asyncio.Event()
    if stage == "mid_send":
        proxy.passes._app = _stuck_sending(proxy.passes._app, stuck)
    given = TurnPass(path.removesuffix("/v1/messages"), frozenset({model_name.partition("/")[0]}),
                     {REQUEST_HEADER: "turn-1", LOCAL_BASE_URL_HEADER: upstream_url})
    await proxy.start()
    turn = proxy.passes.issue(given)
    try:
        path = turn.__enter__() + path
        body = json.dumps({
            "model": model_name, "max_tokens": 16, "stream": stream,
            "messages": [{"role": "user", "content": "hello"}],
        }).encode()
        reader, writer = await asyncio.open_connection("127.0.0.1", proxy.port)
        writer.write((
            f"POST {path} HTTP/1.1\r\nhost: proxy\r\ncontent-type: application/json\r\n"
            f"content-length: {len(body)}\r\n\r\n"
        ).encode() + body)
        await asyncio.wait_for(model.serving.wait(), LIMIT_S)
        if stream and stage == "mid_stream":
            await asyncio.wait_for(reader.readuntil(b"text_delta"), LIMIT_S)
        elif stream and stage == "mid_send":
            await asyncio.wait_for(stuck.wait(), LIMIT_S)
        writer.close()
        await asyncio.wait_for(model.hung_up.wait(), LIMIT_S)
        assert model.requests == 1
    finally:
        await proxy.stop()
        upstream.close()


@pytest.mark.parametrize(("stage", "stream"), [
    *((stage, True) for stage in STAGES),
    *((stage, False) for stage in STAGES if stage != "mid_send"),  # sends nothing until the end
])
def test_a_passed_through_model_request_closes(monkeypatch, stage, stream):
    asyncio.run(_hang_up(monkeypatch, stage, stream=stream))


@pytest.mark.parametrize("stream", [True, False], ids=["streaming", "buffered"])
@pytest.mark.parametrize("stage", ["before_headers", "before_first_token"])
def test_a_translated_model_request_closes(monkeypatch, stage, stream):
    asyncio.run(_hang_up(monkeypatch, stage, model_name="openai/m", stream=stream))


@pytest.mark.parametrize("stage", STAGES)
def test_a_claude_subscription_request_closes(monkeypatch, stage):
    asyncio.run(_hang_up(
        monkeypatch, stage, model_name="claude-test", path="/claude-oauth/v1/messages",
    ))
