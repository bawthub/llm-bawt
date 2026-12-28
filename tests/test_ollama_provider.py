"""TASK-2047: Ollama server connection, model discovery and key use."""

from __future__ import annotations

import io
import socket
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import httpx
import pytest

from llm_bawt.service import model_discovery
from llm_bawt.service.model_discovery import ModelDiscoveryError, OllamaDiscoveryProvider
from llm_bawt.providers import ollama
from llm_bawt.providers.base import STATUS_CONNECTED, ConnectionRecord
from llm_bawt.providers.registry import _ACCESS_PATH_OWNERS, _ADAPTER_CLASSES


class _Store:
    def __init__(self):
        self.records: dict[str, ConnectionRecord] = {}

    def load(self, provider):
        return self.records.get(provider)

    def save(self, record):
        self.records[record.provider] = record

    def save_in(self, conn, record):
        self.save(record)

    def delete(self, provider):
        return self.records.pop(provider, None) is not None


class _Response:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload
        self.is_error = status >= 400
        self.headers = {}

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload

    def raise_for_status(self):
        if self.is_error:
            request = httpx.Request("GET", "http://x")
            raise httpx.HTTPStatusError("err", request=request, response=httpx.Response(self.status_code, request=request))


@pytest.fixture(autouse=True)
def _fresh_health_cache():
    ollama.clear_health_cache()
    yield
    ollama.clear_health_cache()


@pytest.fixture
def path_url(monkeypatch):
    state = {"url": None}
    monkeypatch.setattr(ollama, "_stored_path_url", lambda _config: state["url"])
    monkeypatch.setattr(ollama, "_write_path_url", lambda _conn, url: state.__setitem__("url", url))
    monkeypatch.setattr(ollama, "_catalog_engine", lambda _config: SimpleNamespace(begin=lambda: nullcontext(None)))
    return state


def _adapter():
    adapter = ollama.OllamaAdapter.__new__(ollama.OllamaAdapter)
    adapter.config = SimpleNamespace(OLLAMA_URL="http://localhost:11434")
    adapter.store = _Store()
    return adapter


@pytest.fixture
def transactional_adapter(monkeypatch):
    """Real transactions, but only an isolated in-memory SQLite database."""
    from sqlalchemy import create_engine, text

    from llm_bawt.runtime_settings import RuntimeSetting
    from llm_bawt.providers import base

    engine = create_engine("sqlite://")
    RuntimeSetting.__table__.create(engine)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE access_paths (key TEXT PRIMARY KEY, base_url TEXT, updated_at TEXT)"))
        conn.execute(text("INSERT INTO access_paths (key, base_url) VALUES ('ollama', 'http://old:11434/v1')"))
        conn.execute(text("INSERT INTO access_paths (key, base_url) VALUES ('ollama-anthropic', 'http://old:11434')"))
    monkeypatch.setattr(base.crypto, "encrypt", lambda value: value)
    monkeypatch.setattr(base.crypto, "decrypt", lambda value: value)
    monkeypatch.setattr("llm_bawt.utils.health_changes.publish", lambda *_: None)
    monkeypatch.setattr(ollama, "_catalog_engine", lambda _config: engine)
    monkeypatch.setattr(ollama, "_probe", lambda *_a, **_k: ("1", None, False))
    adapter = _adapter()
    adapter.store = object.__new__(base.CredentialStore)
    adapter.store._store = SimpleNamespace(engine=engine)
    with engine.begin() as conn:
        adapter.store.save_in(conn, ConnectionRecord(
            provider="ollama", status=STATUS_CONNECTED, auth_method=ollama.AUTH_ENDPOINT,
            meta={"base_url": "http://old:11434"}, secret={"api_key": "old-key"},
        ))
    yield adapter, engine
    engine.dispose()


@pytest.mark.parametrize("failure", ["encryption", "upsert"])
def test_connect_failure_rolls_back_url_and_key(monkeypatch, transactional_adapter, failure):
    from sqlalchemy import text

    from llm_bawt.providers import base

    adapter, engine = transactional_adapter
    save_in = adapter.store.save_in

    def fail(*_args):
        raise RuntimeError("offline persistence failure")

    def fail_after_upsert(conn, record):
        save_in(conn, record)
        fail()

    if failure == "encryption":
        monkeypatch.setattr(base.crypto, "encrypt", fail)
    else:
        monkeypatch.setattr(adapter.store, "save_in", fail_after_upsert)
    cleared = []
    monkeypatch.setattr(ollama, "clear_health_cache", lambda: cleared.append(True))
    with pytest.raises(RuntimeError, match="offline persistence failure"):
        adapter.connect_endpoint("http://new:11434", "new-key")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT base_url FROM access_paths WHERE key = 'ollama'")).scalar_one() == "http://old:11434/v1"
        record = adapter.store.load_in(conn, "ollama")
        assert record.secret == {"api_key": "old-key"}
        assert record.meta == {"base_url": "http://old:11434"}
    assert not cleared


@pytest.mark.parametrize("key", ["new-key", None])
def test_connect_commits_url_and_optional_key_together(transactional_adapter, key):
    from sqlalchemy import text

    adapter, engine = transactional_adapter
    assert adapter.connect_endpoint("http://new:11434", key).ok
    with engine.connect() as conn:
        urls = dict(conn.execute(text("SELECT key, base_url FROM access_paths")).all())
        assert urls == {"ollama": "http://new:11434/v1", "ollama-anthropic": "http://new:11434"}
        record = adapter.store.load_in(conn, "ollama")
        assert record.meta["base_url"] == "http://new:11434"
        assert record.secret == ({"api_key": key} if key else {})


def test_missing_access_path_does_not_replace_key(transactional_adapter):
    from sqlalchemy import text

    adapter, engine = transactional_adapter
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM access_paths"))
    with pytest.raises(RuntimeError, match="ollama access path is missing"):
        adapter.connect_endpoint("http://new:11434", "new-key")
    with engine.connect() as conn:
        assert adapter.store.load_in(conn, "ollama").secret == {"api_key": "old-key"}


def test_registered_without_owning_route_eligibility():
    assert _ADAPTER_CLASSES["ollama"] is ollama.OllamaAdapter
    assert "ollama" not in _ACCESS_PATH_OWNERS


@pytest.mark.parametrize(("raw", "expected"), [
    ("http://box:11434", "http://box:11434"),
    ("box:11434/", "http://box:11434"),
    ("https://proxy.example/ollama/v1", "https://proxy.example/ollama"),
    ("http://box:11434/api", "http://box:11434"),
])
def test_normalize_server_url(raw, expected):
    assert ollama.normalize_server_url(raw) == expected


@pytest.mark.parametrize("raw", ["", "ftp://box", "http://box:11434?x=1"])
def test_normalize_rejects_unusable_urls(raw):
    with pytest.raises(ollama.OllamaUrlError):
        ollama.normalize_server_url(raw)


def test_a_login_in_a_new_address_is_refused_but_a_saved_one_still_works():
    for raw in ("http://me:pw@box:11434", "me@box:11434"):
        with pytest.raises(ollama.OllamaUrlError, match="user name or password"):
            ollama.submitted_server_url(raw)
    assert ollama.submitted_server_url("http://box:11434") == "http://box:11434"
    assert ollama.normalize_server_url("http://me:pw@box:11434") == "http://me:pw@box:11434"


def test_server_url_prefers_the_access_path_then_config(path_url):
    config = SimpleNamespace(OLLAMA_URL="http://fallback:11434")
    assert ollama.server_url(config) == "http://fallback:11434"
    path_url["url"] = "http://box:11434/v1"
    assert ollama.server_url(config) == "http://box:11434"


def test_connect_saves_url_and_key_only_after_a_successful_probe(monkeypatch, path_url):
    calls = []

    def fake_get(url, headers=None, timeout=None):
        calls.append((url, headers))
        return _Response(payload={"version": "0.40.14"})

    monkeypatch.setattr(ollama.httpx, "get", fake_get)
    adapter = _adapter()
    result = adapter.connect_endpoint("box:11434", "k-1")
    assert result.ok and result.account == "Ollama 0.40.14 · http://box:11434"
    assert calls == [("http://box:11434/api/version", {"Authorization": "Bearer k-1"})]
    assert path_url["url"] == "http://box:11434/v1"
    record = adapter.store.load("ollama")
    assert record.status == STATUS_CONNECTED
    assert record.secret == {"api_key": "k-1"}
    assert adapter.api_key() == "k-1"


def test_unreachable_server_saves_nothing(monkeypatch, path_url):
    def boom(*_a, **_k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(ollama.httpx, "get", boom)
    adapter = _adapter()
    result = adapter.connect_endpoint("http://nowhere:11434")
    assert not result.ok
    assert "Couldn't reach Ollama at http://nowhere:11434" in result.detail
    assert path_url["url"] is None and adapter.store.load("ollama") is None


def _host_only(monkeypatch, *, answers, release="6.8.0-generic", container=True, port=11434, alias="172.17.0.1",
               relay=None):
    """Only the computer's address answers (or nothing does), as seen from the app container."""
    def fake_get(url, headers=None, timeout=None):
        if answers and url.startswith(f"http://host.docker.internal:{port}/"):
            return _Response(payload={"version": "0.40"})
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(ollama.httpx, "get", fake_get)
    monkeypatch.setattr(ollama, "_in_container", lambda: container)
    monkeypatch.setattr(ollama.platform, "release", lambda: release)
    monkeypatch.setattr(ollama.socket, "gethostbyname", lambda _host: alias)
    monkeypatch.setattr(ollama, "_behind_relay", lambda _port: relay)


@pytest.mark.parametrize("raw", ["http://localhost:11434", "127.0.0.1:11434", "http://[::1]:11434", "0.0.0.0:11434"])
def test_localhost_connects_to_the_computer_running_the_containers(monkeypatch, path_url, raw):
    _host_only(monkeypatch, answers=True)
    result = _adapter().connect_endpoint(raw)
    assert result.ok and result.account == "Ollama 0.40 · http://host.docker.internal:11434"
    assert path_url["url"] == "http://host.docker.internal:11434/v1"


@pytest.mark.parametrize("raw", ["http://localhost:11434", "http://host.docker.internal:11434"])
def test_linux_failure_gives_the_exact_step(monkeypatch, path_url, raw):
    _host_only(monkeypatch, answers=False)
    result = _adapter().connect_endpoint(raw)
    assert not result.ok and path_url["url"] is None
    # The warning comes first; the command stands alone at the end, easy to copy.
    before, command = result.detail.rsplit("\n\n", 1)
    assert "without a password" in before and "restarts Ollama" in before
    assert "run the BawtHub installer again" in before and before.endswith(":")
    assert command.startswith("sudo mkdir") and command.endswith("sudo systemctl restart ollama")
    assert "\n" not in command
    assert "printf '[Service]\\nEnvironment=\"OLLAMA_HOST=0.0.0.0\"\\n'" in result.detail


@pytest.mark.parametrize("release", ["6.10.14-linuxkit", "5.15.167.4-microsoft-standard-WSL2"])
def test_docker_desktop_failure_only_asks_if_ollama_runs(monkeypatch, path_url, release):
    _host_only(monkeypatch, answers=False, release=release, alias="192.168.65.254")
    detail = _adapter().connect_endpoint("http://localhost:11434").detail
    assert detail.endswith("Check that it's running.")


_WSL = "6.6.87.2-microsoft-standard-WSL2"


@pytest.mark.parametrize("release", [_WSL, "6.8.0-generic"])
@pytest.mark.parametrize("raw", ["http://localhost:11434", "http://host.docker.internal:11434"])
def test_connects_through_the_installers_relay(monkeypatch, path_url, raw, release):
    # A default Ollama listens on localhost only, so its own port stays closed (TASK-4043, TASK-4370).
    _host_only(monkeypatch, answers=True, release=release, port=21434)
    result = _adapter().connect_endpoint(raw)
    assert result.ok and path_url["url"] == "http://host.docker.internal:21434/v1"


@pytest.mark.parametrize("release", [_WSL, "6.8.0-generic"])
def test_a_relay_without_a_server_says_ollama_is_off(monkeypatch, path_url, release):
    _host_only(monkeypatch, answers=False, release=release, relay="off")
    detail = _adapter().connect_endpoint("http://localhost:11434").detail
    assert detail.startswith("Nothing is running on port 11434") and "sudo" not in detail


def test_a_slow_server_behind_the_relay_is_not_called_off(monkeypatch, path_url):
    _host_only(monkeypatch, answers=False, relay="slow")
    detail = _adapter().connect_endpoint("http://localhost:11434").detail
    assert "didn't answer in time" in detail and "Nothing is running" not in detail and "sudo" not in detail


@pytest.mark.parametrize("release", [_WSL, "6.8.0-generic"])
@pytest.mark.parametrize(("raw", "port"), [
    ("http://localhost:11434", 21434),
    ("http://host.docker.internal:21434", 21434),  # what a saved connection holds
    ("http://localhost:11500", 11500),
])
def test_a_firewall_gets_the_one_command_that_opens_it(monkeypatch, path_url, raw, port, release):
    _host_only(monkeypatch, answers=False, relay="blocked", release=release)
    monkeypatch.setattr(ollama, "_containers_range", lambda: "172.18.0.0/16")
    detail = _adapter().connect_endpoint(raw).detail
    about, command = detail.split("\n\n")
    assert "firewall" in about and about.endswith(":") and "OLLAMA_HOST" not in detail
    assert command == f"sudo ufw allow from 172.18.0.0/16 to any port {port} proto tcp"


def test_docker_desktop_is_not_told_to_run_a_linux_firewall_command(monkeypatch, path_url):
    _host_only(monkeypatch, answers=False, relay="blocked", release="6.10.14-linuxkit", alias="192.168.65.254")
    assert "ufw" not in _adapter().connect_endpoint("http://localhost:11434").detail


@pytest.mark.parametrize("port", [11434, 11500])
def test_a_silent_port_means_a_firewall(monkeypatch, port):
    def silent(*_a, **_k):
        raise TimeoutError("timed out")

    monkeypatch.setattr(ollama.socket, "create_connection", silent)
    assert ollama._behind_relay(port) == "blocked"


@pytest.mark.parametrize(("own", "expected"), [
    ("172.18.0.5", "172.18.0.0/16"), ("192.168.32.5", "192.168.32.0/20"), ("10.9.0.5", "10.9.0.5"),
])
def test_the_firewall_rule_covers_the_containers_real_addresses(monkeypatch, own, expected):
    class Socket:
        def __init__(self, *_a): pass
        def __enter__(self): return self
        def __exit__(self, *_a): pass
        def connect(self, _address): pass
        def getsockname(self): return (own, 1)

    routes = (
        "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\n"
        "eth0\t00000000\t0120A8C0\t0003\t0\t0\t0\t00000000\n"
        "eth1\t000012AC\t00000000\t0001\t0\t0\t0\t0000FFFF\n"
        "eth0\t0020A8C0\t00000000\t0001\t0\t0\t0\t00F0FFFF\n"
    )
    monkeypatch.setattr(ollama.socket, "socket", Socket)
    monkeypatch.setattr("builtins.open", lambda *_a, **_k: io.StringIO(routes))
    result = ollama._containers_range()
    monkeypatch.undo()
    assert result == expected


@pytest.mark.parametrize(("server", "state"), [("hangs up", "off"), ("stays quiet", "slow"), ("no relay", None)])
def test_what_is_behind_the_relay(monkeypatch, server, state):
    # The relay always accepts; it hangs up at once when nothing listens behind it.
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    accepted = []

    def serve():
        conn, _ = listener.accept()
        accepted.append(conn)
        if server == "hangs up":
            conn.close()

    if server == "no relay":
        listener.close()
    else:
        threading.Thread(target=serve, daemon=True).start()
    monkeypatch.setattr(ollama, "HOST_ALIAS", "127.0.0.1")
    monkeypatch.setattr(ollama, "RELAY_PORTS", {11434: port})
    monkeypatch.setattr(ollama, "_RELAY_WAIT", 0.5)
    assert ollama._behind_relay(11434) == state
    listener.close()


def test_linux_help_for_another_port_does_not_blame_the_installer(monkeypatch, path_url):
    _host_only(monkeypatch, answers=False)
    detail = _adapter().connect_endpoint("http://localhost:11500").detail
    assert "usual port, 11434" in detail and "installer" not in detail and "sudo mkdir" in detail


def test_windows_failure_names_the_usual_port(monkeypatch, path_url):
    _host_only(monkeypatch, answers=False, release=_WSL)
    detail = _adapter().connect_endpoint("http://localhost:11500").detail
    assert "usual port, 11434" in detail and "sudo" not in detail


def test_a_relay_that_hangs_up_means_ollama_is_off(monkeypatch, path_url):
    def hang_up(*_a, **_k):
        raise httpx.RemoteProtocolError("Server disconnected without sending a response.")

    monkeypatch.setattr(ollama.httpx, "get", hang_up)
    path_url["url"] = "http://host.docker.internal:21434/v1"
    assert _adapter().health()["state"] == "offline"


def test_localhost_is_left_alone_outside_a_container(monkeypatch, path_url):
    _host_only(monkeypatch, answers=True, container=False)
    result = _adapter().connect_endpoint("http://localhost:11434")
    assert not result.ok and "Couldn't reach Ollama at http://localhost:11434" in result.detail


def test_non_ollama_server_is_rejected(monkeypatch, path_url):
    monkeypatch.setattr(ollama.httpx, "get", lambda *_a, **_k: _Response(payload={"hello": 1}))
    result = _adapter().connect_endpoint("http://web:80")
    assert not result.ok and "not like an Ollama server" in result.detail


def test_disconnect_keeps_the_server_url(monkeypatch, path_url):
    monkeypatch.setattr(ollama.httpx, "get", lambda *_a, **_k: _Response(payload={"version": "1"}))
    adapter = _adapter()
    adapter.connect_endpoint("http://box:11434", "k-1")
    assert adapter.disconnect() is True
    assert adapter.store.load("ollama") is None and adapter.api_key() is None
    assert path_url["url"] == "http://box:11434/v1"
    assert ollama.server_url(adapter.config) == "http://box:11434"


def test_disconnect_without_a_record_changes_nothing(path_url):
    path_url["url"] = "http://box:11434/v1"
    adapter = _adapter()
    assert adapter.disconnect() is False
    assert path_url["url"] == "http://box:11434/v1"


def test_health_checks_a_route_url_saved_without_a_record(monkeypatch, path_url):
    path_url["url"] = "http://box:11434/v1"
    monkeypatch.setattr(ollama.httpx, "get", lambda *_a, **_k: _Response(payload={"version": "0.40"}))
    health = _adapter().health()
    assert health["state"] == "ok" and health["detail"] == "Ollama 0.40 · http://box:11434"


def test_health_is_unconfigured_with_only_the_config_default(path_url):
    health = _adapter().health()
    assert health["state"] == "unconfigured" and "http://localhost:11434" in health["detail"]


def test_health_reports_unreachable_configured_server(monkeypatch, path_url):
    adapter = _adapter()
    path_url["url"] = "http://box:1/v1"
    adapter.store.save(ConnectionRecord(provider="ollama", status=STATUS_CONNECTED, meta={"base_url": "http://box:1"}))

    def boom(*_a, **_k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(ollama.httpx, "get", boom)
    health = adapter.health()
    # Switched off is "offline", not a broken credential (TASK-2104).
    assert health["state"] == "offline" and "http://box:1" in health["detail"]
    assert health["fix"] is None


@pytest.mark.parametrize("error", [httpx.ConnectTimeout("slow"), httpx.ReadTimeout("slow"), httpx.ConnectError("no route")])
def test_health_is_offline_when_nothing_answers(monkeypatch, path_url, error):
    path_url["url"] = "http://box:11434/v1"

    def boom(*_a, **_k):
        raise error

    monkeypatch.setattr(ollama.httpx, "get", boom)
    assert _adapter().health()["state"] == "offline"


@pytest.mark.parametrize("status", [401, 403, 500])
def test_health_stays_broken_when_the_server_answers_with_an_error(monkeypatch, path_url, status):
    path_url["url"] = "http://box:11434/v1"
    monkeypatch.setattr(ollama.httpx, "get", lambda *_a, **_k: _Response(status=status))
    health = _adapter().health()
    assert health["state"] == "broken" and health["fix"] == "reconnect"


def test_discovery_lists_chat_models_with_context(monkeypatch, path_url):
    path_url["url"] = "http://box:11434/v1"
    monkeypatch.setattr(ollama, "resolve_api_key", lambda _config: None)
    tags = {"models": [
        {"name": "qwen:27b", "details": {"context_length": 262144, "parameter_size": "27B", "quantization_level": "Q4_K_M"},
         "capabilities": ["completion", "tools"]},
        {"name": "nomic-embed", "details": {}, "capabilities": ["embedding"]},
        {"name": "old:7b", "details": {"parameter_size": "7B"}},
        # A copy of a cloud model: only remote_host says it runs elsewhere (TASK-4640).
        {"name": "my-copy", "remote_host": "https://ollama.example:443", "details": {}},
    ]}
    seen = []
    monkeypatch.setattr(model_discovery.httpx, "get", lambda url, **_k: seen.append(url) or _Response(payload=tags))
    shows = {
        "qwen:27b": {"parameters": "temperature 1\nnum_ctx                        65536", "model_info": {"q.context_length": 262144}},
        "old:7b": {"model_info": {"llama.context_length": 8192}},
        "my-copy": {"model_info": {"llama.context_length": 8192}},
    }
    monkeypatch.setattr(
        model_discovery.httpx, "post",
        lambda url, json=None, **_k: _Response(payload=shows[json["model"]]),
    )
    rows = OllamaDiscoveryProvider(SimpleNamespace(OLLAMA_URL="x")).fetch()
    assert seen == ["http://box:11434/api/tags", "http://box:11434/api/ps"]
    assert rows == [
        {"id": "qwen:27b", "description": "27B · Q4_K_M", "context_length": 65536, "context_max": 262144,
         "parameters": 27_000_000_000, "tools": True, "remote": False},
        {"id": "old:7b", "description": "7B", "context_length": 8192, "context_estimated": True, "context_max": 8192,
         "parameters": 7_000_000_000, "remote": False},
        {"id": "my-copy", "description": "", "context_length": 8192, "context_estimated": True, "remote": True},
    ]


@pytest.mark.parametrize("label, count", [
    ("1.2B", 1_200_000_000), ("567.54M", 567_540_000), ("8x7B", None), ("", None), (None, None)])
def test_a_models_size_is_read_from_ollamas_label(label, count):
    assert model_discovery._parameters(label) == count


def test_discovery_estimates_when_show_fails(monkeypatch, path_url):
    path_url["url"] = "http://box:11434/v1"
    monkeypatch.setattr(ollama, "resolve_api_key", lambda _config: None)
    tags = {"models": [{"name": "m", "details": {"context_length": 4096}, "capabilities": ["completion"]}]}
    monkeypatch.setattr(model_discovery.httpx, "get", lambda *_a, **_k: _Response(payload=tags))
    monkeypatch.setattr(model_discovery.httpx, "post", lambda *_a, **_k: _Response(status=500))
    rows = OllamaDiscoveryProvider(SimpleNamespace(OLLAMA_URL="x")).fetch()
    assert rows == [{"id": "m", "description": "", "context_length": 4096, "context_estimated": True, "remote": False}]


def test_discovery_never_offers_the_models_maximum(monkeypatch, path_url):
    """TASK-3734: a loaded model reports its real window; otherwise it is an estimate."""
    path_url["url"] = "http://box:11434/v1"
    monkeypatch.setattr(ollama, "resolve_api_key", lambda _config: None)
    tags = {"models": [{"name": "ns/Big:IQ3"}, {"name": "idle"}]}
    ps = {"models": [{"name": "ns/big:iq3", "context_length": 65536}]}
    monkeypatch.setattr(model_discovery.httpx, "get",
                        lambda url, **_k: _Response(payload=ps if url.endswith("/api/ps") else tags))
    monkeypatch.setattr(model_discovery.httpx, "post",
                        lambda *_a, **_k: _Response(payload={"model_info": {"q.context_length": 1048576}}))
    rows = OllamaDiscoveryProvider(SimpleNamespace(OLLAMA_URL="x")).fetch()
    assert rows == [
        {"id": "ns/Big:IQ3", "description": "", "context_length": 65536, "context_max": 1048576, "remote": False},
        {"id": "idle", "description": "", "context_length": 32768, "context_estimated": True, "context_max": 1048576, "remote": False},
    ]


def test_discovery_error_names_the_server(monkeypatch, path_url):
    path_url["url"] = "http://box:11434/v1"
    monkeypatch.setattr(ollama, "resolve_api_key", lambda _config: None)

    def boom(*_a, **_k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(model_discovery.httpx, "get", boom)
    with pytest.raises(ModelDiscoveryError, match="Couldn't reach Ollama at http://box:11434"):
        OllamaDiscoveryProvider(SimpleNamespace(OLLAMA_URL="x")).fetch()


def test_empty_catalog_hint_is_ollama_only():
    assert "Type a model name" in model_discovery.empty_hint("ollama")
    assert model_discovery.empty_hint("openrouter") is None


def test_ollama_factory_sends_the_stored_key(monkeypatch):
    from llm_bawt.service import background_clients

    built = {}

    class FakeClient:
        def __init__(self, model_id, **kwargs):
            built.update(kwargs, model_id=model_id)

    monkeypatch.setattr("llm_bawt.clients.openai_client.OpenAIClient", FakeClient)
    monkeypatch.setattr(ollama, "resolve_api_key", lambda _config: "k-9")
    config = SimpleNamespace(OLLAMA_URL="http://localhost:11434")
    background_clients.OllamaFactory().build(config, {"type": "ollama", "model_id": "m", "base_url": "http://box:11434/v1"}, "m")
    assert built["api_key"] == "k-9" and built["base_url"] == "http://box:11434/v1"


def test_health_probe_is_reused_until_the_cache_expires(monkeypatch, path_url):
    path_url["url"] = "http://box:11434/v1"
    calls = []
    clock = [1000.0]
    monkeypatch.setattr(ollama.time, "monotonic", lambda: clock[0])

    def get(*_a, **_k):
        calls.append(1)
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(ollama.httpx, "get", get)
    adapter = _adapter()
    assert adapter.health()["state"] == "offline"
    clock[0] += ollama._HEALTH_CACHE_SECONDS - 1
    assert adapter.health()["state"] == "offline"
    assert len(calls) == 1
    clock[0] += 2
    adapter.health()
    assert len(calls) == 2


def test_successful_connect_drops_the_cached_health(monkeypatch, path_url):
    path_url["url"] = "http://box:11434/v1"

    def boom(*_a, **_k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(ollama.httpx, "get", boom)
    adapter = _adapter()
    assert adapter.health()["state"] == "offline"
    monkeypatch.setattr(ollama.httpx, "get", lambda *_a, **_k: _Response(payload={"version": "1"}))
    assert adapter.connect_endpoint("http://box:11434").ok
    assert adapter.health()["state"] == "ok"
