import urllib.request

import httpx
import pytest

from llm_bawt import service_urls
from llm_bawt.api_auth import client, outbound

KEY = "house.abc123"


@pytest.fixture
def keyed(tmp_path, monkeypatch):
    path = tmp_path / "api-key"
    path.write_text(KEY + "\n")
    monkeypatch.setenv(client.FILE_ENV, str(path))
    monkeypatch.setenv(outbound.HOSTS_ENV, "10.9.9.9:8642")
    outbound.install()
    outbound.install()  # idempotent


@pytest.mark.parametrize("url,expected", [
    ("http://app:8642/v1/bots", True),
    ("http://localhost:8642/x", True),
    ("http://[::1]:8642/x", True),
    ("http://10.9.9.9:8642/x", True),
    ("http://app:8001/mcp", False),
    ("https://api.openai.com/v1", False),
    ("http://app.evil:8642/x", False),
])
def test_targets_only_app_hosts(keyed, url, expected):
    assert outbound.targets_app(url) is expected


def test_app_address_from_dotenv_gets_the_key(keyed, monkeypatch):
    """The matcher reads the same address the tools send to."""
    monkeypatch.delenv(service_urls.APP_URL_ENV, raising=False)
    monkeypatch.setattr(service_urls, "_dotenv",
                        lambda: {service_urls.APP_URL_ENV: "https://app.example.test:9443"})
    assert service_urls.app_url() == "https://app.example.test:9443"
    assert outbound.targets_app(service_urls.app_url() + "/v1/bots")


@pytest.mark.parametrize("read,name,old", [
    (service_urls.web_url, service_urls.WEB_URL_ENV, service_urls.OLD_WEB_URL_ENVS),
    (service_urls.internal_url, service_urls.INTERNAL_URL_ENV, service_urls.OLD_INTERNAL_URL_ENVS),
])
def test_old_address_names_still_work_behind_the_new_one(monkeypatch, read, name, old):
    monkeypatch.setattr(service_urls, "_dotenv", dict)
    for each in (name, *old):
        monkeypatch.delenv(each, raising=False)
    for each in old:
        with monkeypatch.context() as env:
            env.setenv(each, "http://web.example.test:9/")
            assert read() == "http://web.example.test:9"
            env.setenv(name, "http://new.example.test:9")
            assert read() == "http://new.example.test:9"


@pytest.mark.parametrize("bad", ["http://app.example.test:notaport", "http://[::1"])
def test_bad_app_address_leaves_other_requests_alone(keyed, monkeypatch, bad):
    monkeypatch.setenv(service_urls.APP_URL_ENV, bad)
    assert not outbound.targets_app("https://api.openai.com/v1")
    assert not outbound.targets_app(bad)
    assert outbound.targets_app("http://app:8642/v1")


def _seen(url, headers=None):
    captured = {}

    def handler(request):
        captured.update(request.headers)
        return httpx.Response(200)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        http.get(url, headers=headers)
    return captured


def test_httpx_adds_key_only_for_app(keyed):
    assert _seen("http://app:8642/v1/bots")["x-llm-bawt-key"] == KEY
    assert "x-llm-bawt-key" not in _seen("https://api.openai.com/v1/models")
    assert _seen("http://app:8642/v1", {"X-LLM-Bawt-Key": "mine"})["x-llm-bawt-key"] == "mine"


@pytest.mark.asyncio
async def test_async_httpx_adds_key(keyed):
    captured = {}

    def handler(request):
        captured.update(request.headers)
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        await http.get("http://app:8642/v1/bots")
    assert captured["x-llm-bawt-key"] == KEY


def test_urllib_handler_adds_key_only_for_app(keyed):
    handler = outbound._UrllibHandler()
    req = handler.http_request(urllib.request.Request("http://app:8642/v1/x"))
    assert req.get_header("X-llm-bawt-key") == KEY
    other = handler.http_request(urllib.request.Request("https://example.com/"))
    assert other.get_header("X-llm-bawt-key") is None


def test_no_key_file_adds_nothing(keyed, monkeypatch):
    monkeypatch.delenv(client.FILE_ENV)
    assert "x-llm-bawt-key" not in _seen("http://app:8642/v1/bots")


def test_redirect_hops_leaving_the_app_drop_the_key(tmp_path, monkeypatch):
    import httpx

    path = tmp_path / "rkey"
    path.write_text("rk")
    monkeypatch.setenv("LLM_BAWT_API_KEY_FILE", str(path))
    __import__("llm_bawt.api_auth.outbound", fromlist=["install"]).install()
    seen = []

    def handler(request):
        seen.append((request.url.host, request.headers.get("X-LLM-Bawt-Key")))
        if request.url.path == "/v1/a":
            return httpx.Response(302, headers={"location": "http://app:8642/v1/b"})
        if request.url.path == "/v1/b":
            return httpx.Response(302, headers={"location": "https://evil.example/steal"})
        return httpx.Response(200)

    with httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True) as c:
        c.get("http://app:8642/v1/a")
    assert seen == [("app", "rk"), ("app", "rk"), ("evil.example", None)]
