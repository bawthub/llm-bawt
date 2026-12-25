"""The background recheck, not a request, pays for a switched-off model server (TASK-3902)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from llm_bawt.service.ollama import routes as ollama_routes
from llm_bawt.providers import llama_server, ollama

ROOT = "http://box:1234"


@pytest.fixture
def servers(monkeypatch):
    """Both servers configured but switched off, on a clock the test moves."""
    state = {"now": 1000.0, "probes": []}

    def off(name, result):
        def probe(*_args, **_kwargs):
            state["now"] += 2.0  # a switched-off server costs the full timeout
            state["probes"].append(name)
            return result
        return probe

    monkeypatch.setattr(ollama.OllamaAdapter, "__init__", lambda self, _config: None)
    monkeypatch.setattr(ollama.OllamaAdapter, "probe_target", lambda _self: (ROOT, None))
    monkeypatch.setattr(ollama, "_probe", off("ollama", (None, "off", True)))
    monkeypatch.setattr(llama_server.LlamaServerAdapter, "__init__", lambda self, _config: None)
    monkeypatch.setattr(llama_server.LlamaServerAdapter, "store", SimpleNamespace(load=lambda _id: None), raising=False)
    monkeypatch.setattr(llama_server.LlamaServerAdapter, "_root", lambda _self, _record: ROOT)
    monkeypatch.setattr(llama_server, "_probe", off("llama", ("off", True)))
    clock = SimpleNamespace(monotonic=lambda: state["now"])
    monkeypatch.setattr(ollama, "time", clock)
    monkeypatch.setattr(llama_server, "time", clock)
    monkeypatch.setattr(ollama_routes, "settle_windows", lambda _config: None)
    ollama.clear_health_cache()
    llama_server.clear_health_cache()
    yield state
    ollama.clear_health_cache()
    llama_server.clear_health_cache()


def test_requests_never_wait_while_the_background_recheck_runs(servers):
    waits = []

    class Stop(threading.Event):
        def wait(self, timeout=None):
            # Read just before the next tick, when the last result is oldest.
            waits.append(timeout)
            servers["now"] += timeout
            before = list(servers["probes"])
            assert ollama.OllamaAdapter(None).health()["state"] == "offline"
            assert llama_server.LlamaServerAdapter(None).health()["state"] == "offline"
            assert servers["probes"] == before
            if len(waits) == 3:
                self.set()
            return self.is_set()

    ollama.reachability_loop(None, Stop())
    assert waits == [ollama.REACHABILITY_INTERVAL_SECONDS] * 3
    assert sorted(servers["probes"]) == ["llama"] * 3 + ["ollama"] * 3


def test_one_server_failing_does_not_skip_the_other(servers, monkeypatch):
    def boom(_config):
        stop.set()
        raise RuntimeError("db down")

    stop = threading.Event()
    monkeypatch.setattr(llama_server, "recheck_reachability", boom)
    ollama.reachability_loop(None, stop)
    assert servers["probes"] == ["ollama"]
