"""TASK-3715: download an Ollama library model with streamed progress."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from llm_bawt.service.ollama_library import download_size
from llm_bawt.service.ollama_pull import OllamaPullError, OllamaPullFailed, model_name, plain_error, pull_lines


def _run(handler) -> list[dict]:
    async def collect():
        return [line async for line in pull_lines("http://ollama.test", {}, "smollm:135m",
                                                  transport=httpx.MockTransport(handler))]
    return asyncio.run(collect())


def _failure(handler) -> str:
    with pytest.raises(OllamaPullFailed) as caught:
        _run(handler)
    return str(caught.value)


@pytest.mark.parametrize("raw,expected", [
    ("qwen4:35b-a3b", "qwen4:35b-a3b"),
    ("  smollm  ", "smollm"),
    ("https://ollama.com/library/qwen4:35b-a3b", "qwen4:35b-a3b"),
    ("ollama.com/library/smollm:135m/", "smollm:135m"),
    ("https://ollama.com/someone/tiny:latest", "someone/tiny:latest"),
])
def test_model_name_accepts_names_and_library_urls(raw, expected):
    assert model_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "Bad Name", "a:b:c", "https://example.com/library/x", "../etc"])
def test_model_name_rejects_non_names(raw):
    with pytest.raises(OllamaPullError):
        model_name(raw)


def test_plain_error_names_the_fix():
    assert "Update Ollama" in plain_error(
        "pull model manifest: 412: The model you are attempting to pull requires a newer version of Ollama.", "q")
    assert "no model named nope" in plain_error("pull model manifest: file does not exist", "nope")


def test_lines_run_until_success():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["path"] = request.url.path
        lines = [{"status": "pulling manifest"}, {"status": "pulling abc", "total": 200, "completed": 50}, {"status": "success"}]
        return httpx.Response(200, content="\n".join(json.dumps(x) for x in lines).encode())

    lines = _run(handler)
    assert seen == {"body": {"model": "smollm:135m", "stream": True}, "path": "/api/pull"}
    assert [line["status"] for line in lines] == ["pulling manifest", "pulling abc"]


def test_failures_read_plainly():
    assert "no model named" in _failure(lambda r: httpx.Response(500, json={"error": "pull model manifest: file does not exist"}))
    assert _failure(lambda r: httpx.Response(200, content=b'{"status":"pulling manifest"}\n{"error":"requires a newer version of Ollama"}\n')) \
        == "smollm:135m needs a newer Ollama. Update Ollama on the server, then try again."
    assert "stopped before" in _failure(lambda r: httpx.Response(200, content=b'{"status":"pulling"}\n'))

    def down(request):
        raise httpx.ConnectError("refused")
    assert "Couldn't reach Ollama" in _failure(down)


def test_download_size_counts_each_blob_once_and_survives_a_missing_registry():
    manifest = {"config": {"digest": "c", "size": 5}, "layers": [{"digest": "a", "size": 100}, {"digest": "a", "size": 100}, {"digest": "b", "size": 20}]}
    seen = []

    def registry(request):
        seen.append(request.url.path)
        return httpx.Response(200, json=manifest)

    assert asyncio.run(download_size("smollm:135m", transport=httpx.MockTransport(registry))) == 125
    assert seen == ["/v2/library/smollm/manifests/135m"]
    assert asyncio.run(download_size("smollm", transport=httpx.MockTransport(lambda r: httpx.Response(404, json={})))) is None


class _Cfg:
    OLLAMA_URL = "http://default.test:11434"


def _patch_rows(monkeypatch, rows, key="secret"):
    from llm_bawt.service.providers import ollama

    monkeypatch.setattr(ollama, "_stored_path_url", lambda config: None)
    monkeypatch.setattr(ollama, "_access_row", lambda config, k: rows.get(k))
    monkeypatch.setattr(ollama, "resolve_api_key", lambda config: key)
    return ollama


def test_access_server_uses_the_selected_access_url(monkeypatch):
    ollama = _patch_rows(monkeypatch, {
        "echo-ollama": ("http://172.17.0.1:11500/v1", "ollama"),
        "no-url": (None, "ollama"),
        "openai-api": ("https://api.openai.com/v1", None),
    })
    root, headers = ollama.access_server(_Cfg(), "echo-ollama")
    assert root == "http://172.17.0.1:11500"
    assert headers == {}  # the default server's key never goes to another server
    assert ollama.access_server(_Cfg(), "no-url") == ("http://default.test:11434", {"Authorization": "Bearer secret"})
    assert ollama.access_server(_Cfg(), None)[0] == "http://default.test:11434"
    assert ollama.access_server(_Cfg(), "ollama")[0] == "http://default.test:11434"
    for bad in ("openai-api", "missing"):
        with pytest.raises(ollama.OllamaAccessError):
            ollama.access_server(_Cfg(), bad)


def test_listing_follows_the_access(monkeypatch):
    from llm_bawt.service import model_discovery

    _patch_rows(monkeypatch, {"echo-ollama": ("http://echo.test:11500", "ollama")})
    seen = []

    def fake_get(url, **kwargs):
        seen.append(url)
        return httpx.Response(200, json={"models": []}, request=httpx.Request("GET", url))

    monkeypatch.setattr(model_discovery.httpx, "get", fake_get)
    assert model_discovery.discover_models("ollama", _Cfg(), "echo-ollama") == []
    # Every read, the loaded models' sizes included, goes to the chosen server.
    assert seen == ["http://echo.test:11500/api/tags", "http://echo.test:11500/api/ps"]
