"""TASK-3744: try an Ollama model at a context size, and set one."""

from __future__ import annotations

import httpx
import pytest

from llm_bawt.service.ollama import context as ollama_context
from llm_bawt.service.ollama.context import OllamaContextError, set_size, sized_name, try_size

ROOT = "http://box:11434"
K = 1024


@pytest.mark.parametrize(("model", "tokens", "name"), [
    ("ns/coder:IQ4_XS", 256 * K, "ns/coder:IQ4_XS-256k"),
    ("ns/coder:IQ4_XS-256k", 128 * K, "ns/coder:IQ4_XS-128k"),
    ("plain:latest", 64 * K, "plain:64k"),
    ("plain", K * K, "plain:1m"),
    ("host.example/org/m:7b", 40_000, "host.example/org/m:7b-40000"),
])
def test_a_size_gets_its_own_name(model, tokens, name):
    assert sized_name(model, tokens) == name


@pytest.fixture
def server(monkeypatch):
    """A stub Ollama: ``models`` maps name to its num_ctx (0 = none)."""
    state = {"models": {"m:8b": 0}, "created": [], "generate": (200, {"eval_count": 32, "eval_duration": 200_000_000}),
             "ps": [{"name": "m:8b", "size": 9_000, "size_vram": 9_000}], "tags": [{"name": "m:8b", "size": 10_000}]}

    def post(url, json, headers, timeout):
        request = httpx.Request("POST", url)
        if url.endswith("/api/show"):
            if json["model"] not in state["models"]:
                return httpx.Response(404, json={"error": "not found"}, request=request)
            size = state["models"][json["model"]]
            return httpx.Response(200, json={"parameters": f"top_k 20\nnum_ctx    {size}" if size else "top_k 20"}, request=request)
        if url.endswith("/api/create"):
            state["created"].append(json)
            return httpx.Response(200, json={"status": "success"}, request=request)
        status, body = state["generate"]
        return httpx.Response(status, json=body, request=request)

    def get(url, headers, timeout):
        return httpx.Response(200, json={"models": state["ps" if url.endswith("/ps") else "tags"]}, request=httpx.Request("GET", url))

    monkeypatch.setattr(ollama_context.httpx, "post", post)
    monkeypatch.setattr(ollama_context.httpx, "get", get)
    return state


def test_a_size_that_loads_reports_memory_and_speed(server):
    assert try_size(ROOT, {}, "m:8b", 64 * K) == {"loaded": True, "bytes": 9_000, "spilled": False, "cpu": False, "speed": 160.0, "read_speed": None}


def test_memory_outside_the_gpu_is_a_spill(server):
    server["ps"][0]["size_vram"] = 5_000
    assert try_size(ROOT, {}, "m:8b", 64 * K)["spilled"] is True


def test_a_server_without_a_gpu_is_named_as_such(server):
    server["ps"][0]["size_vram"] = 0
    assert try_size(ROOT, {}, "m:8b", 64 * K)["cpu"] is True
    # The file list failing or missing the model doesn't hide that; only the byte count goes.
    for tags in ([], [{"name": "other:8b", "size": 10_000}]):
        server["tags"] = tags
        result = try_size(ROOT, {}, "m:8b", 64 * K)
        assert (result["cpu"], result["bytes"]) == (True, None)


def test_an_unreliable_reading_says_nothing_about_the_gpu(server):
    # Only the draft model is reported, on the CPU; the main model may be anywhere.
    server["ps"][0].update(size=900, size_vram=0)
    draft = try_size(ROOT, {}, "m:8b", 64 * K)
    server["ps"] = []
    missing = try_size(ROOT, {}, "m:8b", 64 * K)
    for result in (draft, missing):
        assert (result["cpu"], result["spilled"], result["bytes"]) == (None, False, None)


def test_a_model_another_request_pushed_out_is_loaded_again_to_be_measured(server, monkeypatch):
    running, loads, post = server["ps"], [], ollama_context.httpx.post
    server["ps"] = []

    def generate(url, json, headers, timeout):
        loads.append("prompt" in json)
        if len(loads) == 2:
            server["ps"] = running
        return post(url, json, headers, timeout)

    monkeypatch.setattr(ollama_context.httpx, "post", generate)
    assert try_size(ROOT, {}, "m:8b", 64 * K)["bytes"] == 9_000
    assert loads == [True, False]


def test_a_size_far_below_the_file_is_not_shown(server):
    server["ps"][0].update(size=900, size_vram=900)
    assert try_size(ROOT, {}, "m:8b", 64 * K)["bytes"] is None


def test_too_big_to_load_is_an_answer_but_a_missing_model_is_an_error(server):
    server["generate"] = (500, {"error": "out of memory"})
    assert try_size(ROOT, {}, "m:8b", 64 * K)["loaded"] is False
    server["generate"] = (404, {"error": "not found"})
    with pytest.raises(OllamaContextError, match="no longer"):
        try_size(ROOT, {}, "m:8b", 64 * K)


def test_setting_a_size_makes_a_second_model(server):
    assert set_size(ROOT, {}, "m:8b", 128 * K) == "m:8b-128k"
    assert server["created"] == [{"model": "m:8b-128k", "from": "m:8b", "parameters": {"num_ctx": 131072}, "stream": False}]


def test_a_matching_model_is_reused_and_a_different_one_is_never_overwritten(server):
    server["models"].update({"m:8b-128k": 128 * K, "m:8b-64k": 32 * K})
    assert set_size(ROOT, {}, "m:8b", 128 * K) == "m:8b-128k"
    assert set_size(ROOT, {}, "m:8b-128k", 128 * K) == "m:8b-128k"
    with pytest.raises(OllamaContextError, match="already exists"):
        set_size(ROOT, {}, "m:8b", 64 * K)
    assert server["created"] == []


def test_both_routes_need_the_service_token():
    from llm_bawt.service.routes import models as routes
    from llm_bawt.service.routes.service_auth import require_service_token

    guarded = {route.path for route in routes.router.routes if "/ollama/context" in route.path
               and any(d.call is require_service_token for d in route.dependant.dependencies)}
    assert guarded == {"/v1/models/ollama/context", "/v1/models/ollama/context/try"}
