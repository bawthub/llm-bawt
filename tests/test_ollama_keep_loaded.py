"""TASK-4723: a chat's Ollama model stays loaded through a short break."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from llm_bawt.service.ollama import keep_loaded as module

ROOT = "http://box:11434"
DATE = "Tue, 29 Dec 2026 10:00:00 GMT"


@pytest.fixture
def server(monkeypatch):
    state = {"models": [], "sent": []}

    def get(url, headers, timeout):
        return httpx.Response(200, json={"models": state["models"]}, headers={"date": DATE},
                              request=httpx.Request("GET", url))

    def post(url, json, headers, timeout):
        state["sent"].append((url, json))
        return httpx.Response(200, json={"done": True}, request=httpx.Request("POST", url))

    monkeypatch.setattr(module.httpx, "get", get)
    monkeypatch.setattr(module.httpx, "post", post)
    return state


def test_the_default_five_minutes_becomes_thirty(server):
    # Another time zone and nanoseconds, as Ollama writes them.
    server["models"] = [{"name": "m:latest", "expires_at": "2026-12-29T05:04:59.123456789-05:00"}]
    assert module.keep_loaded(ROOT, {}, "m") is True
    assert server["sent"] == [(f"{ROOT}/api/generate", {
        "model": "m", "keep_alive": "30m", "shift": False, "stream": False})]


@pytest.mark.parametrize("expires", [
    "2026-12-29T10:01:00Z",  # a shorter time someone set
    "2026-12-29T10:30:00Z",  # ours, from an earlier turn
    "2026-12-29T12:00:00Z",  # a longer time someone set
    "2319-04-10T10:00:00Z",  # never unload
])
def test_a_chosen_time_stays(server, expires):
    server["models"] = [{"name": "m:latest", "expires_at": expires}]
    assert module.keep_loaded(ROOT, {}, "m") is False
    assert server["sent"] == []


def test_a_model_that_is_not_loaded_is_not_loaded_again(server):
    server["models"] = [{"name": "other:latest", "expires_at": "2026-12-29T10:05:00Z"}]
    assert module.keep_loaded(ROOT, {}, "m:cloud") is False
    assert server["sent"] == []


@pytest.mark.parametrize(("route", "extended"), [
    ({"access_path": "ollama-anthropic", "engine_kind": None}, True),
    ({"access_path": "ollama", "engine_kind": "ollama"}, True),
    ({"access_path": "my-box", "engine_kind": "ollama"}, True),
    ({"access_path": "llama-server", "engine_kind": None}, False),
    ({}, False),
])
def test_only_a_turn_on_ollama_extends(monkeypatch, route, extended):
    calls = []
    monkeypatch.setattr(module, "_run", lambda config, key, model: calls.append((key, model)))
    monkeypatch.setattr(module.threading, "Thread", lambda target, args, **_: SimpleNamespace(start=lambda: target(*args)))
    full = {**route, "upstream_model_id": "m:3b"} if route else {}
    monkeypatch.setattr("llm_bawt.service.model_failure.turn_route", lambda _bot: full)
    module.after_turn(SimpleNamespace(config=None))
    assert calls == ([(route["access_path"], "m:3b")] if extended else [])
