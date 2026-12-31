"""TASK-3715: search Ollama's library and list a model's versions.

The fixtures are cut from real ollama.com pages.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from llm_bawt.service.ollama import library as library

FIXTURES = Path(__file__).parent / "fixtures" / "ollama_library"


def _page(name: str) -> str:
    return (FIXTURES / name).read_text()


@pytest.fixture(autouse=True)
def _empty_cache():
    library._cache.clear()
    yield
    library._cache.clear()


def _call(fn, arg, handler):
    return asyncio.run(fn(arg, transport=httpx.MockTransport(handler)))


def test_search_lists_library_and_community_models():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, text=_page("search.html"))

    models = _call(library.search, "Qwen4", handler)
    assert [m["name"] for m in models] == [
        "qwen4", "qwen3.8-flash-next", "pplx-decider-flash", "bottlecapai/thinkingcap-qwen4"]
    assert models[0]["description"].startswith("Qwen 4 is Alibaba's newest open model")
    assert "vision" in models[0]["badges"]
    _call(library.search, " qwen4 ", handler)
    assert seen == ["https://ollama.com/search?q=qwen4"]  # the repeat came from the cache


def test_no_results_differs_from_a_changed_page():
    assert _call(library.search, "zz", lambda r: httpx.Response(200, text="<p>No models found.</p>")) == []
    with pytest.raises(library.LibraryUnavailable, match="page changed"):
        _call(library.search, "yy", lambda r: httpx.Response(200, text="<p>Welcome</p>"))


def test_versions_merge_tags_with_one_digest():
    result = _call(library.versions, "https://ollama.com/library/qwen4:35b-a3b",
                   lambda r: httpx.Response(200, text=_page("tags.html")))
    assert (result["name"], result["tag"]) == ("qwen4", "35b-a3b")
    first = result["versions"][0]
    assert first == {"tags": ["latest", "35b-a3b"], "size": "37GB", "size_bytes": 37 * 10**9, "context_length": 1048576, "input": "Text, Image"}
    tags = [tag for version in result["versions"] for tag in version["tags"]]
    assert len(tags) == len(set(tags)) == 4


def test_cloud_versions_have_no_size():
    rows = library.parse_versions(_page("tags_cloud.html"), "gpt-oss")
    assert [(r["tags"], r["size"], r["context_length"]) for r in rows] == [
        (["latest", "20b"], "14GB", 131072), (["120b"], "65GB", 131072),
        (["20b-cloud"], None, 131072), (["120b-cloud"], None, 131072)]


def test_missing_model_is_not_found():
    with pytest.raises(library.LibraryNotFound, match="no model named nope"):
        _call(library.versions, "nope", lambda r: httpx.Response(404))


def test_registry_confirms_an_exact_name_when_the_page_is_unreadable():
    def handler(request):
        if request.url.host == "ollama.com":
            return httpx.Response(200, text="<p>new design</p>")
        assert str(request.url) == "https://registry.ollama.ai/v2/library/qwen4/manifests/35b-a3b"
        return httpx.Response(200, json={"layers": [{"size": 902822112}, {"size": 36078191648}]})

    result = _call(library.versions, "qwen4:35b-a3b", handler)
    assert result["versions"] == [{"tags": ["35b-a3b"], "size": "37GB", "size_bytes": 36981013760, "context_length": None, "input": None}]

    def missing(request):
        return httpx.Response(503 if request.url.host == "ollama.com" else 404)

    with pytest.raises(library.LibraryNotFound):
        _call(library.versions, "qwen4:nope", missing)
    # No "latest" doesn't prove the model is missing.
    with pytest.raises(library.LibraryUnavailable):
        _call(library.versions, "qwen4", missing)


def test_unreachable_library_is_unavailable():
    def down(request):
        raise httpx.ConnectError("refused")

    for call, arg in ((library.search, "qwen4"), (library.versions, "qwen4:35b-a3b")):
        with pytest.raises(library.LibraryUnavailable, match="Couldn't reach"):
            _call(call, arg, down)


@pytest.mark.parametrize("error,status", [
    (library.LibraryNotFound("no"), 404), (library.LibraryUnavailable("down"), 502), (library.OllamaPullError("bad"), 400)])
def test_versions_route_status(monkeypatch, error, status):
    from fastapi import HTTPException

    from llm_bawt.service.routes import models as routes

    async def fail(name):
        raise error

    monkeypatch.setattr(library, "versions", fail)
    with pytest.raises(HTTPException) as caught:
        asyncio.run(routes.list_ollama_library_versions("x"))
    assert (caught.value.status_code, caught.value.detail) == (status, str(error))
