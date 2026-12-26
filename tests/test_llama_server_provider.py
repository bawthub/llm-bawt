"""A running llama.cpp server as a provider (TASK-3847). Payloads match a real llama-server."""

from contextlib import nullcontext
from types import SimpleNamespace

import httpx
import pytest

from llm_bawt.model_catalog import ModelCatalog
from llm_bawt.service import background_clients, model_discovery
from llm_bawt.providers import llama_server, ollama
from tests.test_model_catalog import _endpoint
from tests.test_ollama_provider import _Store

MODEL = {"id": "/models/tiny.gguf", "owned_by": "llamacpp", "meta": {"n_ctx": 8192, "n_params": 1_235_814_432}}


@pytest.fixture
def server(monkeypatch):
    """A llama-server at ``state['host']``; anything else refuses the connection."""
    state = {"host": "http://box:8080", "url": None, "status": 200, "messages": 500,
             "headers": {"server": "llama.cpp"}, "models": [MODEL], "slot": 2048, "calls": 0}

    def answer(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if not str(request.url).startswith(state["host"] + "/"):
            raise httpx.ConnectError("refused")
        path = request.url.path
        if path == "/v1/models":
            return httpx.Response(state["status"], json={"data": state["models"]}, headers=state["headers"])
        if path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": state["slot"]}})
        return httpx.Response(state["messages"], json={})

    client = httpx.Client(transport=httpx.MockTransport(answer))
    monkeypatch.setattr(llama_server.httpx, "get", client.get)
    monkeypatch.setattr(llama_server.httpx, "post", client.post)
    monkeypatch.setattr(llama_server, "_stored_url", lambda _config: state["url"])
    monkeypatch.setattr(llama_server, "_write_url", lambda _conn, url: state.__setitem__("url", url))
    monkeypatch.setattr(ollama, "_catalog_engine", lambda _c: SimpleNamespace(begin=lambda: nullcontext(None)))
    monkeypatch.setattr(ollama, "_in_container", lambda: True)
    monkeypatch.setattr(ollama.platform, "release", lambda: "6.8.0-generic")
    monkeypatch.setattr(ollama, "_behind_relay", lambda _port: None)
    llama_server.clear_health_cache()
    yield state
    llama_server.clear_health_cache()


def _adapter():
    adapter = llama_server.LlamaServerAdapter.__new__(llama_server.LlamaServerAdapter)
    adapter.config = SimpleNamespace(OLLAMA_URL="")
    adapter.store = _Store()
    return adapter


def test_connects_and_reports_healthy(server):
    adapter = _adapter()
    assert adapter.health()["state"] == "unconfigured"
    assert adapter.connect_endpoint("box:8080/v1").ok
    assert server["url"] == "http://box:8080"
    assert adapter.health()["state"] == "ok"
    calls = server["calls"]
    adapter.health()
    assert server["calls"] == calls
    adapter.disconnect()
    assert adapter.health()["state"] == "unconfigured" and adapter.server_root() is None


def test_localhost_means_the_computer_running_the_containers(server):
    server["host"] = "http://host.docker.internal:8080"
    assert _adapter().connect_endpoint("http://localhost:8080").ok
    assert server["url"] == "http://host.docker.internal:8080"


@pytest.mark.parametrize("release", ["6.6.87.2-microsoft-standard-WSL2", "6.8.0-generic"])
def test_connects_through_the_installers_relay(server, monkeypatch, release):
    monkeypatch.setattr(ollama.platform, "release", lambda: release)
    server["host"] = "http://host.docker.internal:28080"
    assert _adapter().connect_endpoint("http://localhost:8080").ok
    assert server["url"] == "http://host.docker.internal:28080"


@pytest.mark.parametrize(("address", "command"), [("172.17.0.1", "--host 172.17.0.1"), ("192.0.2.5", None)])
def test_linux_failure_never_opens_the_server_to_the_network(server, monkeypatch, address, command):
    monkeypatch.setattr(ollama.socket, "gethostbyname", lambda _host: address)
    server["host"] = "http://elsewhere:1"
    result = _adapter().connect_endpoint("http://localhost:8080")
    assert not result.ok and server["url"] is None
    assert result.detail.endswith(f":\n\n{command}") if command else "--host" not in result.detail


def test_a_firewall_gets_the_command_for_llama_cpps_relay(server, monkeypatch):
    monkeypatch.setattr(ollama, "_behind_relay", lambda _port: "blocked")
    monkeypatch.setattr(ollama, "_containers_range", lambda: "172.18.0.0/16")
    server["host"] = "http://elsewhere:1"
    detail = _adapter().connect_endpoint("http://localhost:8080").detail
    assert "llama.cpp" in detail and "port 28080 proto tcp" in detail and "--host" not in detail


@pytest.mark.parametrize(("change", "words"), [
    ({"status": 401}, "Keep this server protected"),
    ({"status": 403}, "Keep this server protected"),
    ({"status": 503}, "still loading"),
    ({"messages": 404}, "Update llama.cpp"),
    ({"headers": {}, "models": [{"id": "gpt"}]}, "not like a llama.cpp server"),
])
def test_unusable_servers_say_why_and_save_nothing(server, change, words):
    server.update(change)
    result = _adapter().connect_endpoint("http://box:8080")
    assert not result.ok and words in result.detail and server["url"] is None


def test_switched_off_server_is_offline(server):
    adapter = _adapter()
    adapter.connect_endpoint("http://box:8080")
    llama_server.clear_health_cache()
    server["host"] = "http://elsewhere:1"
    assert adapter.health()["state"] == "offline"


def test_lists_the_file_name_and_the_window_one_chat_gets(server):
    [model] = llama_server.list_models("http://box:8080")
    assert model["id"] == "tiny.gguf" and model["context_length"] == 2048
    assert model["parameters"] == 1_235_814_432


@pytest.mark.parametrize(("raw", "name"), [
    ("C:\\models\\a.gguf", "a.gguf"), ("./a.gguf", "a.gguf"), ("ggml-org/gemma-GGUF:Q4", "ggml-org/gemma-GGUF:Q4"),
])
def test_only_file_paths_are_shortened(raw, name):
    assert llama_server._model_name(raw) == name


def test_discovery_needs_a_connection():
    with pytest.raises(model_discovery.ModelDiscoveryError, match="Connect your llama.cpp"):
        model_discovery.LlamaServerDiscoveryProvider(None).fetch()


def test_one_route_serves_agents_chat_and_background():
    endpoint = _endpoint(9, "tiny", "llama-server", "local", "anthropic-messages", "tiny.gguf", auth="configured")
    catalog = ModelCatalog([endpoint])
    agent = catalog.resolve("tiny", harness="claude-proxy")
    assert (agent["type"], agent["model_id"]) == ("claude-code", "local/tiny.gguf")
    chat = catalog.resolve("tiny", harness="chat")
    assert (chat["type"], chat["model_id"]) == ("anthropic-messages", "tiny.gguf")
    background = catalog.resolve("tiny", harness="background")
    assert background_clients.factory_for(background).name == "anthropic-messages"


def test_ollama_box_points_to_the_llama_cpp_card(monkeypatch):
    monkeypatch.setattr(ollama.httpx, "get", lambda *_a, **_k: httpx.Response(404, headers={"server": "llama.cpp"}))
    _version, detail = ollama.probe("http://box:8080", None)
    assert "Connect it under llama.cpp server" in detail
