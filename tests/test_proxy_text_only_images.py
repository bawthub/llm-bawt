"""TASK-3748: images never reach a text-only model, and a permanent 400 is final."""

from __future__ import annotations

import asyncio
import json
import threading
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from claude_code_bridge.proxy import routes
from claude_code_bridge.proxy.adapters.local import LocalAdapter
from claude_code_bridge.proxy.request_context import ProxyRequestContext
from claude_code_bridge.proxy.retry import RetryBudgetRegistry
from claude_code_bridge.proxy.text_only_images import IMAGE_PLACEHOLDER

NOTE = {"type": "text", "text": IMAGE_PLACEHOLDER}
IMAGE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}
REASON = "Multimodal data provided, but model does not support multimodal requests."
SSE = (
    b'event: message_start\ndata: {"type":"message_start","message":{"id":"m","model":"m",'
    b'"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)


class _Server:
    """A model server: Ollama's /api/show, or llama-server's /props."""

    def __init__(self) -> None:
        self.capabilities: list[str] | None = ["completion", "tools"]
        self.props: dict | None = None
        self.status = 200
        self.sent: list[dict] = []
        self.lookups = 0


@pytest.fixture
def server():
    state = _Server()

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, payload: bytes, kind: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):  # noqa: N802
            if state.props is None:
                return self._reply(404, b"404 page not found", "text/plain")
            self._reply(200, json.dumps(state.props).encode())

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if self.path == "/api/show":
                state.lookups += 1
                if state.capabilities is None:
                    return self._reply(500, b"broken", "text/plain")
                return self._reply(200, json.dumps({"capabilities": state.capabilities}).encode())
            state.sent.append(body)
            if state.status != 200:
                error = {"type": "invalid_request_error", "message": REASON}
                return self._reply(state.status, json.dumps({"type": "error", "error": error}).encode())
            self._reply(200, SSE, "text/event-stream")

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield state
    httpd.shutdown()
    httpd.server_close()


def _body(messages: list[dict]) -> dict:
    return {"model": "local/m", "max_tokens": 8, "messages": messages}


def _send(server, *bodies: dict) -> list[bytes]:
    """Send bodies as one bridge turn, through the route's admission and retry layer."""
    async def go() -> list[bytes]:
        adapter, budgets, out = LocalAdapter(), RetryBudgetRegistry(), []
        for body in bodies:
            context = ProxyRequestContext(
                request_id="turn", provider="local", local_base_url=server.url)
            out.append(b"".join([chunk async for chunk in routes._proxy_iter(
                adapter, body, "m", provider="local", context=context, budgets=budgets,
                fingerprint=budgets.fingerprint(body, "local", "m"))]))
        await adapter.close()
        return out

    return asyncio.run(go())


TOOL_USE = {"role": "assistant", "content": [
    {"type": "tool_use", "id": "t1", "name": "Shot", "input": {}}]}


def _tool_result(*content: dict) -> dict:
    return {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": list(content)}]}


SAVED = {"type": "text", "text": "Saved."}
LOOK = {"type": "text", "text": "Look at this"}
LATER = [{"role": "assistant", "content": "Done."}, {"role": "user", "content": "hi"}]
CASES = {
    "tool result": ([TOOL_USE, _tool_result(SAVED, IMAGE)], [TOOL_USE, _tool_result(SAVED, NOTE)]),
    "attachment": ([{"role": "user", "content": [LOOK, IMAGE]}],
                   [{"role": "user", "content": [LOOK, NOTE]}]),
    "history": ([TOOL_USE, _tool_result(IMAGE), *LATER], [TOOL_USE, _tool_result(NOTE), *LATER]),
}


@pytest.mark.parametrize("messages, expected", CASES.values(), ids=CASES)
def test_text_only_model_gets_a_note_in_place_of_each_image(server, messages, expected):
    body = _body(messages)
    original = deepcopy(body)
    assert b"message_stop" in _send(server, body)[0]
    assert server.sent[0]["messages"] == expected
    assert body == original


@pytest.mark.parametrize("messages", [case[0] for case in CASES.values()], ids=CASES)
def test_image_capable_model_gets_the_request_unchanged(server, messages):
    server.capabilities = ["completion", "vision", "tools"]
    _send(server, _body(messages))
    assert server.sent[0]["messages"] == messages


@pytest.mark.parametrize("vision", [True, False])
def test_llama_server_props_decide(server, vision):
    server.props = {"modalities": {"vision": vision}}
    messages, expected = CASES["attachment"]
    _send(server, _body(messages))
    assert server.sent[0]["messages"] == (messages if vision else expected)
    assert server.lookups == 0


def test_unknown_support_sends_images_and_is_asked_again(server):
    server.capabilities = None
    messages = CASES["attachment"][0]
    _send(server, _body(messages), _body([*messages, *LATER]))
    assert server.sent[0]["messages"] == messages
    assert server.lookups == 2


def test_support_is_looked_up_once_and_only_for_images(server):
    messages = CASES["attachment"][0]
    _send(server, _body(LATER))
    assert server.lookups == 0
    _send(server, _body(messages), _body([*messages, *LATER]))
    assert server.lookups == 1


def _error(frame: bytes) -> dict:
    return json.loads(frame.decode().split("data: ", 1)[1])["error"]


def test_permanent_400_is_sent_once_and_keeps_its_reason(server):
    server.status = 400
    body = _body(LATER)
    first, resend = _send(server, body, body)
    assert len(server.sent) == 1
    for frame in (first, resend):
        error = _error(frame)
        assert error["type"] == "invalid_request_error"
        assert REASON in error["message"] and "{" not in error["message"]


def test_server_fault_can_still_be_retried(server):
    server.status = 503
    body = _body(LATER)
    first, _ = _send(server, body, body)
    assert len(server.sent) == 2
    assert _error(first)["type"] == "overloaded_error"
