"""Hermetic tests for the Anthropic-passthrough proxy adapters (Z.AI, Moonshot).

These pin the contract of
``claude_code_bridge.proxy.adapters.anthropic_passthrough`` — the shared base
extracted so Moonshot didn't have to copy ``ZaiAdapter`` wholesale (TASK-654).

The proxy provider adapters had **no** coverage before this file, which made
refactoring the working Z.AI path risky. The Z.AI cases here exist specifically
as regression guards: Z.AI must keep authenticating with ``x-api-key`` and must
never grow a Bearer header, and the namespaced-model rewrite must survive.

No network: a throwaway ``HTTPServer`` on 127.0.0.1 impersonates the upstream
Anthropic Messages endpoint and records exactly what the adapter sent.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import AsyncMock

import httpx
import pytest

from claude_code_bridge.proxy.adapters import lookup
from claude_code_bridge.proxy.adapters.moonshot import MoonshotAdapter
from claude_code_bridge.proxy.adapters.zai import ZaiAdapter
from claude_code_bridge import provider_key_broker
from claude_code_bridge.provider_key_broker import BrokerKeyNotInstalled


@pytest.fixture(autouse=True)
def _no_broker_key(monkeypatch):
    """The app broker has no stored key, so the legacy env keys apply (TASK-1476).

    Broker-first behaviour itself is covered in test_bridge_provider_keys.py.
    """

    def fake_fetch(provider_id):
        raise BrokerKeyNotInstalled(f"no {provider_id} key")

    monkeypatch.setattr(provider_key_broker, "fetch_provider_api_key", fake_fetch)

# One message_start (carrying a usage block the tap parses) + a stop event.
def _sse(model: str) -> bytes:
    return (
        b"event: message_start\n"
        b'data: {"type":"message_start","message":{"id":"m","model": "'
        + model.encode()
        + b'","usage":{"input_tokens":50,"cache_read_input_tokens":150,'
        b'"cache_creation_input_tokens":0,"output_tokens":2}}}\n\n'
        b"event: content_block_delta\n"
        b'data: {"type":"content_block_delta","delta":{"text":"OK"}}\n\n'
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    )


@pytest.fixture
def fake_upstream():
    """Spin up a fake Anthropic endpoint; yields (base_url, captured)."""
    captured: dict = {}
    holder: dict = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 — BaseHTTPRequestHandler API
            length = int(self.headers.get("content-length", 0))
            captured["path"] = self.path
            captured["headers"] = {k.lower(): v for k, v in self.headers.items()}
            captured["body"] = json.loads(self.rfile.read(length) or b"{}")
            status = holder.get("status", 200)
            if status >= 400:
                payload = json.dumps(
                    {"error": {"message": "Invalid Authentication"}}
                ).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()
                return
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            self.wfile.write(_sse(holder["echo_model"]))
            self.wfile.flush()

        def log_message(self, *args):  # silence stderr noise
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    holder["echo_model"] = ""
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", captured, holder
    finally:
        srv.shutdown()
        srv.server_close()


def _run(adapter, body: dict, upstream_model: str) -> bytes:
    async def go() -> bytes:
        return b"".join([chunk async for chunk in adapter.call(body, upstream_model)])

    return asyncio.run(go())


# --- registry -----------------------------------------------------------


def test_both_providers_registered():
    assert isinstance(lookup("moonshot"), MoonshotAdapter)
    assert isinstance(lookup("zai"), ZaiAdapter)


def test_endpoints_are_the_documented_ones(monkeypatch):
    monkeypatch.delenv("MOONSHOT_BASE_URL", raising=False)
    monkeypatch.delenv("ZAI_BASE_URL", raising=False)
    # Moonshot's Claude Code guide documents this exact ANTHROPIC_BASE_URL.
    assert MoonshotAdapter._base_url() == "https://api.moonshot.ai/anthropic"
    assert ZaiAdapter._base_url() == "https://api.z.ai/api/anthropic"


# --- auth: the one thing that differs between the two ------------------


def test_zai_uses_x_api_key_only():
    """Regression: Z.AI authenticated with x-api-key before the refactor."""
    headers = ZaiAdapter()._auth_headers("K")
    assert headers == {"x-api-key": "K"}


def test_moonshot_sends_bearer():
    """Moonshot documents the ANTHROPIC_AUTH_TOKEN (Bearer) style."""
    headers = MoonshotAdapter()._auth_headers("K")
    assert headers["Authorization"] == "Bearer K"
    assert headers["x-api-key"] == "K"  # harmless compatibility mirror


def test_missing_key_error_points_at_the_models_page(monkeypatch):
    for env in ("ZAI_API_KEY", "Z_AI_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    with pytest.raises(RuntimeError) as exc:
        ZaiAdapter()._api_key()
    assert str(exc.value) == (
        "Z.AI API key required: connect it in Settings → Models (/settings/models)."
    )


# --- the shared passthrough round-trip ---------------------------------


@pytest.mark.parametrize(
    "provider,model_field,upstream_model,key_env,url_env",
    [
        (
            "moonshot",
            "moonshot/kimi-k3[1m]",   # bracket suffix must survive intact
            "kimi-k3[1m]",
            "MOONSHOT_API_KEY",
            "MOONSHOT_BASE_URL",
        ),
        ("zai", "zai/glm-5.2", "glm-5.2", "ZAI_API_KEY", "ZAI_BASE_URL"),
    ],
)
def test_passthrough_round_trip(
    fake_upstream, monkeypatch, provider, model_field, upstream_model, key_env, url_env
):
    base_url, captured, holder = fake_upstream
    holder["echo_model"] = upstream_model  # upstream echoes the BARE name
    monkeypatch.setenv(url_env, base_url)
    monkeypatch.setenv(key_env, "secret-key")

    body = {
        "model": model_field,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,  # adapter must force this True
    }
    out = _run(lookup(provider), body, upstream_model)

    # ...hit the messages path with the negotiated API version
    assert captured["path"] == "/v1/messages"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"

    # ...send the BARE model upstream, and always stream
    assert captured["body"]["model"] == upstream_model
    assert captured["body"]["stream"] is True

    # ...rewrite the model back to the namespaced value, or the SDK CLI
    # rejects the response as malformed.
    assert f'"model": "{model_field}"'.encode() in out
    assert f'"model": "{upstream_model}"'.encode() not in out

    # ...and relay the rest of the stream untouched.
    assert b'"text":"OK"' in out
    assert b"message_stop" in out


def test_upstream_401_raises_a_labeled_error_with_its_status(fake_upstream, monkeypatch):
    """The status classifies the failure for the CLI; the label names the provider."""
    base_url, _captured, holder = fake_upstream
    holder["echo_model"] = "kimi-k3"
    holder["status"] = 401
    monkeypatch.setenv("MOONSHOT_BASE_URL", base_url)
    monkeypatch.setenv("MOONSHOT_API_KEY", "revoked-key")
    with pytest.raises(RuntimeError, match=r"Moonshot upstream 401") as exc:
        _run(lookup("moonshot"), {"model": "moonshot/kimi-k3"}, "kimi-k3")
    # Upstream detail is preserved for the operator, and routes.py will map
    # this to authentication_error rather than a generic api_error.
    assert "Invalid Authentication" in str(exc.value)
    assert "401" in str(exc.value)


# --- openrouter (TASK-822): broker-backed key, nested-slash models ------


def test_openrouter_registered_with_documented_endpoint(monkeypatch):
    from claude_code_bridge.proxy.adapters.openrouter import OpenRouterAdapter

    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    assert isinstance(lookup("openrouter"), OpenRouterAdapter)
    assert OpenRouterAdapter._base_url() == "https://openrouter.ai/api"


def test_openrouter_sends_bearer():
    from claude_code_bridge.proxy.adapters.openrouter import OpenRouterAdapter

    headers = OpenRouterAdapter()._auth_headers("K")
    assert headers["Authorization"] == "Bearer K"
    assert headers["x-api-key"] == "K"  # harmless compatibility mirror


def test_openrouter_key_is_broker_only(monkeypatch):
    """The DB-driven key is the whole point (TASK-822): no env-var fallback."""
    from claude_code_bridge.proxy.adapters.openrouter import OpenRouterAdapter

    monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
    with pytest.raises(RuntimeError, match="OpenRouter API key required"):
        OpenRouterAdapter()._api_key()


def test_openrouter_uses_a_replaced_key_at_once(monkeypatch):
    """F124: a cached key kept failing for up to 5 minutes after a change."""
    from claude_code_bridge.proxy.adapters.openrouter import OpenRouterAdapter

    keys = iter(("old", "new"))
    monkeypatch.setattr(provider_key_broker, "fetch_provider_api_key", lambda _id: next(keys))
    adapter = OpenRouterAdapter()
    assert [adapter._api_key(), adapter._api_key()] == ["old", "new"]


def test_silent_passthrough_stream_is_cut(monkeypatch):
    """F124: a started stream that goes silent no longer hangs for 10 minutes."""
    from claude_code_bridge.proxy.stream_idle import UpstreamStreamIdle

    class Stalled(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'event: ping\ndata: {"type":"ping"}\n\n'
            await asyncio.sleep(3600)

    async def run():
        monkeypatch.setenv("ZAI_API_KEY", "k")
        monkeypatch.setattr(ZaiAdapter, "stream_idle_timeout", 0.05)
        adapter = ZaiAdapter()
        async with httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, stream=Stalled())
        )) as client:
            adapter.http_client = AsyncMock(return_value=client)
            frames = adapter.call({"model": "zai/glm", "messages": []}, "glm")
            assert b"ping" in await anext(frames)
            with pytest.raises(UpstreamStreamIdle):
                await asyncio.wait_for(anext(frames), 5)

    asyncio.run(run())


def test_openrouter_round_trip_preserves_nested_slashes(fake_upstream, monkeypatch):
    """OpenRouter upstream ids contain slashes (``qwen/qwen3-coder``); the
    proxy splits provider on the FIRST slash only, so the bare upstream model
    must keep its inner slash both upstream and in the rewritten response."""
    from claude_code_bridge.proxy.adapters.openrouter import OpenRouterAdapter

    base_url, captured, holder = fake_upstream
    upstream_model = "qwen/qwen3-coder"
    holder["echo_model"] = upstream_model
    monkeypatch.setenv("OPENROUTER_BASE_URL", base_url)

    adapter = OpenRouterAdapter()
    monkeypatch.setattr(adapter, "_api_key", lambda _path=None: "sk-or-test")

    body = {
        "model": "openrouter/qwen/qwen3-coder",
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,
    }
    out = _run(adapter, body, upstream_model)

    assert captured["path"] == "/v1/messages"
    assert captured["headers"]["authorization"] == "Bearer sk-or-test"
    assert captured["body"]["model"] == upstream_model
    assert captured["body"]["stream"] is True
    assert b'"model": "openrouter/qwen/qwen3-coder"' in out
    assert b"message_stop" in out


# --- decoded and structurally rewritten SSE (no sockets) ----------------


@pytest.mark.parametrize("compressed", [False, True], ids=["plain", "gzip"])
@pytest.mark.parametrize("chunk_size", [1, 7, 65536])
@pytest.mark.parametrize("compact", [False, True])
def test_passthrough_decodes_and_rewrites_only_start_model(
    monkeypatch, compressed, chunk_size, compact,
):
    from claude_code_bridge.proxy.request_context import ProxyRequestContext

    upstream = "glm-5.2"
    original = 'zai/glm-5.2-"alias"'
    newline = b"\r\n" if compact else b"\n"
    start = {
        "type": "message_start",
        "model": upstream,  # Not message.model: must remain untouched.
        "message": {
            "id": "m", "model": upstream,
            "metadata": {"model": upstream},
            "content": [{"type": "text", "text": '模型: "model": "glm-5.2"'}],
            "usage": {"input_tokens": 50, "cache_read_input_tokens": 150},
        },
    }
    data = json.dumps(start, ensure_ascii=False, separators=(",", ":") if compact else None)
    # Exercise multiline SSE data as well as compact one-line JSON.
    if not compact:
        data = data.replace(', "message":', ',\ndata: "message":', 1)
    start_frame = (
        b": upstream comment" + newline + b"id: first" + newline
        + b"event: message_start" + newline + b"data: " + data.encode()
        + newline * 2
    )
    tool_frame = (
        b"event: content_block_start\ndata: "
        + json.dumps({"type": "content_block_start", "content_block": {
            "type": "tool_use", "input": {"model": upstream},
        }}).encode() + b"\n\n"
    )
    text_frame = (
        b'event: content_block_delta\ndata: {"type":"content_block_delta",'
        b'"delta":{"type":"text_delta","text":"glm-5.2"}, "model": "glm-5.2"}\n\n'
    )
    suffix = (
        tool_frame + text_frame
        + b'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":7}}\n\n'
        + b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    )
    wire = start_frame + suffix
    if compressed:
        wire = gzip.compress(wire)

    class Chunks(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            for offset in range(0, len(wire), chunk_size):
                yield wire[offset:offset + chunk_size]

        async def aclose(self):
            self.closed = True

    stream = Chunks()
    captured = []

    def respond(request):
        captured.append(json.loads(request.content))
        headers = {"content-type": "text/event-stream"}
        if compressed:
            headers["content-encoding"] = "gzip"
        return httpx.Response(200, headers=headers, stream=stream)

    context = ProxyRequestContext(request_id="offline", provider="zai")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            adapter = ZaiAdapter()
            monkeypatch.setattr(adapter, "_api_key", lambda _path=None: "offline-test-key")

            async def http_client():
                return client

            monkeypatch.setattr(adapter, "http_client", http_client)
            return b"".join([chunk async for chunk in adapter.call(
                {"model": original}, upstream, context,
            )])

    output = asyncio.run(run())
    assert captured == [{"model": upstream, "stream": True}]
    assert output.endswith(suffix)  # All non-start frames byte-identical.
    rewritten_start = output[:-len(suffix)]
    decoded = json.loads(b"\n".join(
        line[5:].strip() for line in rewritten_start.splitlines()
        if line.startswith(b"data:")
    ))
    start["message"]["model"] = original
    assert decoded == start  # No other JSON path changed, even within start.
    assert rewritten_start.startswith(b": upstream comment" + newline + b"id: first" + newline)
    assert context.input_tokens == 200
    assert context.cached_tokens == 150
    assert context.output_tokens == 7
    assert stream.closed


# --- usage tap ----------------------------------------------------------


def test_usage_tap_computes_cache_hit(caplog):
    """cache_read / (input + cache_read + cache_create) — 150/200 = 75%."""
    from claude_code_bridge.proxy.passthrough_telemetry import PassthroughTelemetry

    telemetry = PassthroughTelemetry()
    telemetry.feed(_sse("glm-5.2"), 12.0)
    with caplog.at_level("INFO"):
        ZaiAdapter._log_usage(telemetry, "glm-5.2")
    assert "cache_hit=75.0%" in caplog.text
    assert "Z.AI usage" in caplog.text  # label preserved from pre-refactor


def test_usage_tap_is_idempotent_and_bounded():
    from claude_code_bridge.proxy.passthrough_telemetry import PassthroughTelemetry

    telemetry = PassthroughTelemetry()
    telemetry.feed(_sse("m"), 12.0)
    telemetry.feed(_sse("m"), 20.0)
    assert telemetry.total_input == 200  # snapshots, not increments
    telemetry.feed(b"x" * 70000, 30.0)
    assert len(telemetry._line) <= 4096
    assert not telemetry._data


# --- local (Ollama / llama-server): keyless passthrough ------------------


def test_local_registered_with_keyless_default(monkeypatch):
    from claude_code_bridge.proxy.adapters.local import LocalAdapter, PLACEHOLDER_KEY

    monkeypatch.delenv("LOCAL_ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("LOCAL_ANTHROPIC_API_KEY", raising=False)
    adapter = lookup("local")
    assert isinstance(adapter, LocalAdapter)
    assert LocalAdapter._base_url() == "http://localhost:11434"
    # A missing key must NOT raise — local servers don't validate it.
    assert adapter._api_key() == PLACEHOLDER_KEY
    monkeypatch.setenv("LOCAL_ANTHROPIC_API_KEY", "real")
    assert adapter._api_key() == "real"


def test_local_round_trip_strips_tool_deferral(fake_upstream, monkeypatch):
    """Ollama/llama.cpp lack the tool-search beta: inline deferred tools."""
    base_url, captured, holder = fake_upstream
    holder["echo_model"] = "qwen3.8:27b"
    monkeypatch.setenv("LOCAL_ANTHROPIC_BASE_URL", base_url)
    monkeypatch.delenv("LOCAL_ANTHROPIC_API_KEY", raising=False)
    body = {
        "model": "local/qwen3.8:27b",
        "max_tokens": 32,
        "messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
            {"type": "tool_reference", "tool_name": "a"}]}]}],
        "tools": [
            {"name": "a", "input_schema": {"type": "object"}, "defer_loading": True},
            {"type": "tool_search_tool_regex_20251119", "name": "tool_search"},
        ],
    }
    out = _run(lookup("local"), body, "qwen3.8:27b")
    assert captured["path"] == "/v1/messages"
    assert captured["headers"]["x-api-key"] == "local"
    assert captured["body"]["model"] == "qwen3.8:27b"
    assert captured["body"]["tools"] == [{"name": "a", "input_schema": {"type": "object"}}]
    (found,) = captured["body"]["messages"][0]["content"][0]["content"]
    assert found["type"] == "text" and "list now: a." in found["text"]
    assert b'"model": "local/qwen3.8:27b"' in out
    assert b"message_stop" in out


def test_local_sends_no_system_message_after_the_first_user_one(fake_upstream, monkeypatch):
    """TASK-5064: Qwen 3.5's own template refuses one, and every reply failed."""
    base_url, captured, _ = fake_upstream
    monkeypatch.setenv("LOCAL_ANTHROPIC_BASE_URL", base_url)
    result = {"type": "tool_result", "tool_use_id": "t1", "content": "done"}
    call = {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "a", "input": {}}]}
    sent = [
        {"role": "user", "content": "Hi"},
        {"role": "system", "content": "skills"},
        {"role": "system", "content": [{"type": "text", "text": "date"}]},
        call,
        {"role": "user", "content": [result]},
        {"role": "system", "content": "steer"},
        {"role": "system", "content": ""},
    ]
    before = json.dumps(sent)
    _run(lookup("local"), {"model": "local/m", "system": "Be brief.", "messages": sent}, "m")

    def note(text: str) -> dict:
        return {"type": "text", "text": f"<system-reminder>\n{text}\n</system-reminder>"}

    assert captured["body"]["system"] == "Be brief."
    assert captured["body"]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Hi"}, note("skills"), note("date")]},
        call,
        {"role": "user", "content": [result]},
        {"role": "user", "content": [note("steer")]},
    ]
    assert json.dumps(sent) == before


def test_local_catalog_base_url_wins_over_env(monkeypatch):
    """TASK-3052: the access path's base_url, carried on the request context."""
    from claude_code_bridge.proxy.request_context import (
        LOCAL_BASE_URL_HEADER,
        ProxyRequestContext,
        custom_header_env,
        normalize_local_base_url,
    )

    monkeypatch.setenv("LOCAL_ANTHROPIC_BASE_URL", "http://env-host:11434")
    adapter = lookup("local")
    assert adapter._request_base_url(None) == "http://env-host:11434"
    context = ProxyRequestContext(request_id="r", provider="local", local_base_url="http://ollama.lan:11434/")
    assert adapter._request_base_url(context) == "http://ollama.lan:11434"
    assert f"{LOCAL_BASE_URL_HEADER}: http://ollama.lan:11434" in custom_header_env(context)
    for bad in ("ftp://x", "http://x/a b", "http://x\nX-Evil: 1", "http://x?q=1", None, 5):
        assert normalize_local_base_url(bad) is None


def test_init_bot_threads_the_local_access_path_base_url(monkeypatch):
    """TASK-3052: the catalog base_url reaches the bot config the dispatch reads."""
    from types import SimpleNamespace as NS

    from tests.test_model_consolidation import _run_init_bot

    bot = NS(agent_backend="claude-code", agent_backend_config={}, default_model="oss")
    model = {"type": "claude-code", "model_id": "local/gpt-oss:20b", "access_path": "ollama-anthropic",
             "access_path_provider": "local", "base_url": "http://ollama.lan:11434"}
    service = _run_init_bot(monkeypatch, bot, {"oss": model})
    assert service.client._bot_config["base_url"] == "http://ollama.lan:11434"
    without = _run_init_bot(monkeypatch, bot, {"oss": {**model, "base_url": None}})
    assert "base_url" not in without.client._bot_config
