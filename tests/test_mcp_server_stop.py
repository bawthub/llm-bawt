"""Stopping the MCP server with clients attached (TASK-4470).

Claude clients hold a ``subscriptions/listen`` stream open for as long as they
run. Nothing ended it at shutdown, so every restart waited until server.sh
killed the process.
"""
from __future__ import annotations

import http.client
import json
import threading
import time

import uvicorn

_META = "io.modelcontextprotocol/"
_VERSION = "2026-07-28"


def _open_listen_stream(port: int) -> http.client.HTTPResponse:
    body = {"jsonrpc": "2.0", "id": 1, "method": "subscriptions/listen", "params": {
        "notifications": {"toolsListChanged": True},
        "_meta": {f"{_META}protocolVersion": _VERSION, f"{_META}clientCapabilities": {},
                  f"{_META}clientInfo": {"name": "fixture", "version": "1"}},
    }}
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    connection.request("POST", "/mcp", json.dumps(body), {
        "Accept": "application/json, text/event-stream", "Content-Type": "application/json",
        "MCP-Protocol-Version": _VERSION, "Mcp-Method": "subscriptions/listen",
    })
    return connection.getresponse()


def test_stop_ends_open_listen_streams_instead_of_waiting_for_them(monkeypatch):
    from llm_bawt.mcp_server import server

    monkeypatch.setattr("llm_bawt.api_auth.outbound.install", lambda: None)
    monkeypatch.setattr("llm_bawt.api_auth.mcp.ensure_store", lambda: None)
    monkeypatch.setattr("llm_bawt.inspection_attestation.export_inspection_key", lambda: None)
    monkeypatch.setattr("llm_bawt.api_auth.mcp.wrap", lambda app: app)
    started, running = threading.Event(), []
    original_startup = uvicorn.Server.startup

    async def startup(self, sockets=None):
        await original_startup(self, sockets)
        running.append((self, sockets[0].getsockname()[1]))
        started.set()

    monkeypatch.setattr(uvicorn.Server, "startup", startup)
    serving = threading.Thread(
        target=server.serve, kwargs={"host": "127.0.0.1", "port": 0}, daemon=True)
    serving.start()
    assert started.wait(30)
    instance, port = running[0]

    stream = _open_listen_stream(port)
    assert (stream.status, stream.getheader("content-type")) == (200, "text/event-stream")
    assert b"acknowledged" in stream.fp.readline() + stream.fp.readline() + stream.fp.readline()

    assert instance.config.timeout_graceful_shutdown == 3  # bounds a slow tool call
    instance.config.timeout_graceful_shutdown = None  # so only the ended stream can explain the exit
    instance.should_exit = True
    begun = time.monotonic()
    serving.join(20)
    assert not serving.is_alive(), f"still serving {time.monotonic() - begun:.0f}s after the stop"
