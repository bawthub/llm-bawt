"""TASK-3694: the service waits for server.sh's MCP server instead of starting its own."""

from types import SimpleNamespace

from llm_bawt.service import background_service as bs


def _config():
    return SimpleNamespace(MCP_SERVER_URL="http://127.0.0.1:8001")


def test_external_mcp_is_awaited_not_started(monkeypatch):
    checks = iter([False, False, True])
    monkeypatch.setenv("LLM_BAWT_MCP_EXTERNAL", "1")
    monkeypatch.setattr(bs, "_is_tcp_listening", lambda host, port: next(checks))
    monkeypatch.setattr(bs.time, "sleep", lambda _s: None)
    started = []
    monkeypatch.setattr(bs.threading, "Thread", lambda *a, **k: started.append(k) or SimpleNamespace(start=lambda: None))
    bs._ensure_mcp_server(_config())
    assert started == []


def test_external_mcp_that_never_listens_still_starts_no_second_server(monkeypatch):
    clock = iter(range(0, 1000, 5))
    monkeypatch.setenv("LLM_BAWT_MCP_EXTERNAL", "1")
    monkeypatch.setattr(bs, "_is_tcp_listening", lambda host, port: False)
    monkeypatch.setattr(bs.time, "sleep", lambda _s: None)
    monkeypatch.setattr(bs.time, "monotonic", lambda: next(clock))
    started = []
    monkeypatch.setattr(bs.threading, "Thread", lambda *a, **k: started.append(k) or SimpleNamespace(start=lambda: None))
    bs._ensure_mcp_server(_config())
    assert started == []


def test_without_external_mcp_the_service_starts_its_own(monkeypatch):
    monkeypatch.delenv("LLM_BAWT_MCP_EXTERNAL", raising=False)
    monkeypatch.setattr(bs, "_is_tcp_listening", lambda host, port: False)
    started = []
    monkeypatch.setattr(bs.threading, "Thread", lambda *a, **k: started.append(k) or SimpleNamespace(start=lambda: None))
    bs._ensure_mcp_server(_config())
    assert len(started) == 1
