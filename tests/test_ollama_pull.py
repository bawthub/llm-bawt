"""TASK-3715: download an Ollama library model with streamed progress."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from llm_bawt.service.ollama_pull import OllamaPullError, model_name, plain_error, stream_pull


def _events(chunks: list[str]) -> list[tuple[str, dict]]:
    out = []
    for chunk in chunks:
        head, data = chunk.strip().split("\n", 1)
        out.append((head.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def _run(handler) -> list[tuple[str, dict]]:
    async def collect():
        return [c async for c in stream_pull("http://ollama.test", {}, "smollm:135m",
                                             transport=httpx.MockTransport(handler))]
    return _events(asyncio.run(collect()))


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


def test_stream_reports_progress_then_done():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["path"] = request.url.path
        lines = [
            {"status": "pulling manifest"},
            {"status": "pulling abc", "total": 200, "completed": 50},
            {"status": "success"},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(x) for x in lines).encode())

    events = _run(handler)
    assert seen == {"body": {"model": "smollm:135m", "stream": True}, "path": "/api/pull"}
    assert events == [
        ("progress", {"status": "pulling manifest"}),
        ("progress", {"status": "pulling abc", "total": 200, "completed": 50, "percent": 25}),
        ("done", {"model": "smollm:135m"}),
    ]


def test_stream_surfaces_http_and_inline_errors():
    events = _run(lambda r: httpx.Response(500, json={"error": "pull model manifest: file does not exist"}))
    assert events[-1][0] == "error" and "no model named" in events[-1][1]["error"]
    events = _run(lambda r: httpx.Response(200, content=b'{"status":"pulling manifest"}\n{"error":"requires a newer version of Ollama"}\n'))
    assert events[-1] == ("error", {"error": "smollm:135m needs a newer Ollama. Update Ollama on the server, then try again."})


def test_stream_reports_unreachable_and_truncated():
    def down(request):
        raise httpx.ConnectError("refused")
    assert "Couldn't reach Ollama" in _run(down)[-1][1]["error"]
    assert "stopped before" in _run(lambda r: httpx.Response(200, content=b'{"status":"pulling"}\n'))[-1][1]["error"]


def test_pull_route_needs_the_service_token_and_a_model_name():
    from fastapi import HTTPException

    from llm_bawt.service.routes import models as routes
    from llm_bawt.service.routes.service_auth import require_service_token

    route = next(r for r in routes.router.routes if getattr(r, "path", "") == "/v1/models/ollama/pull")
    assert {"POST"} == route.methods
    assert any(d.call is require_service_token for d in route.dependant.dependencies)
    with pytest.raises(HTTPException) as caught:
        routes.pull_ollama_model(routes.OllamaPullRequest(model="Not A Model"))
    assert caught.value.status_code == 400
