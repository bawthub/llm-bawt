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


def test_a_slow_external_mcp_keeps_its_port(monkeypatch):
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


def test_the_in_process_server_ignores_the_apps_own_command_line(monkeypatch):
    from llm_bawt.mcp_server import server

    monkeypatch.delenv("LLM_BAWT_MCP_EXTERNAL", raising=False)
    monkeypatch.setattr("sys.argv", ["llm-service", "--host", "0.0.0.0", "--port", "8642"])
    monkeypatch.setattr(bs, "_is_tcp_listening", lambda host, port: False)
    monkeypatch.setattr(bs.threading, "Thread", lambda target, **k: SimpleNamespace(start=target))
    served = []
    monkeypatch.setattr(server, "serve", lambda **k: served.append(k))
    bs._ensure_mcp_server(_config())
    assert served == [{"host": "127.0.0.1", "port": 8001}]


def test_the_command_line_entry_point_passes_its_arguments(monkeypatch):
    from llm_bawt.mcp_server import server

    monkeypatch.setattr("sys.argv", ["llm-mcp-server", "--transport", "stdio", "--host", "127.0.0.1", "--port", "9001"])
    served = []
    monkeypatch.setattr(server, "serve", lambda **k: served.append(k))
    server.run_server()
    assert served == [{"transport": "stdio", "host": "127.0.0.1", "port": 9001}]
