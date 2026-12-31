"""TASK-3733: the server owns Ollama downloads; only a cancel or the end stops one."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from llm_bawt.service.ollama import pulls as ollama_pulls
from llm_bawt.service.ollama.pulls import OllamaPulls, Progress

GB = 1_000_000_000


class Store:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def get_value(self, *_key):
        return json.loads(json.dumps(self.rows))

    def set_value(self, _scope, _scope_id, _key, rows):
        self.rows = json.loads(json.dumps(rows))


class Ollama:
    """A server whose pull holds after its first layer line until released."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.requests = 0
        self.closed = 0
        self.last: dict = {"status": "success"}

    def transport(self) -> httpx.MockTransport:
        server = self

        class Body(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'{"status":"pulling a","digest":"a","total":3000000000,"completed":1000000000}\n'
                await server.release.wait()
                yield json.dumps(server.last).encode() + b"\n"

            async def aclose(self):
                server.closed += 1

        def handler(request: httpx.Request) -> httpx.Response:
            if "/manifests/" in request.url.path:
                return httpx.Response(200, json={"config": {"digest": "c", "size": GB}, "layers": [{"digest": "a", "size": 3 * GB}]})
            server.requests += 1
            return httpx.Response(200, stream=Body())

        return httpx.MockTransport(handler)


@pytest.fixture(autouse=True)
def _access(monkeypatch):
    monkeypatch.setattr(ollama_pulls, "access_server", lambda config, access: ("http://ollama.test", {}))


def _manager(server: Ollama, store: Store):
    events: list[dict] = []

    async def publish(event):
        events.append(json.loads(json.dumps(event)))

    service = SimpleNamespace(config=None, _redis_subscriber=SimpleNamespace(publish_global_config_event=publish))
    return OllamaPulls(service, store=store, transport=server.transport()), events


async def _until(check) -> None:
    async with asyncio.timeout(5):
        while not check():
            await asyncio.sleep(0.005)


def _only(manager: OllamaPulls) -> dict:
    [pull] = manager.snapshot()["pulls"]
    return pull


def test_a_second_start_joins_and_the_finish_is_kept():
    async def run():
        server, store = Ollama(), Store()
        manager, events = _manager(server, store)
        first = await manager.start("sample", "tiny", 4096)
        await _until(lambda: _only(manager)["completed"])
        again = await manager.start("sample", "tiny:latest")
        assert again["pulls"][0]["id"] == first["pulls"][0]["id"]
        assert server.requests == 1
        assert (_only(manager)["percent"], _only(manager)["total"]) == (25, 4 * GB)
        await manager.start("other", "tiny")
        await _until(lambda: server.requests == 2)

        server.release.set()
        await _until(lambda: all(pull["state"] == "done" for pull in manager.snapshot()["pulls"]))
        await _until(lambda: [row["state"] for row in store.rows] == ["done", "done"])
        assert store.rows[0]["context_length"] == 4096
        assert events[-1]["_type"] == "ollama_pulls_changed"
        assert [event["as_of"] for event in events] == sorted({event["as_of"] for event in events})
    asyncio.run(run())


def test_the_two_routes_of_one_server_share_a_download():
    async def run():
        manager, _ = _manager(Ollama(), Store())
        first = await manager.start("ollama", "tiny")
        again = await manager.start("ollama-anthropic", "tiny")
        assert [pull["id"] for pull in again["pulls"]] == [first["pulls"][0]["id"]]
        await manager.remove(first["pulls"][0]["id"])
    asyncio.run(run())


def test_cancel_closes_the_request_and_forgets_the_download():
    async def run():
        server, store = Ollama(), Store()
        manager, events = _manager(server, store)
        await manager.start("sample", "tiny")
        await _until(lambda: _only(manager)["completed"])
        assert (await manager.remove(_only(manager)["id"]))["pulls"] == []
        assert server.closed == 1
        assert store.rows == [] and events[-1]["pulls"] == []
        assert (await manager.remove("gone"))["pulls"] == []
    asyncio.run(run())


def test_an_unfinished_download_restarts_after_an_app_restart():
    async def run():
        server, store = Ollama(), Store()
        manager, _ = _manager(server, store)
        await manager.start("sample", "tiny")
        await _until(lambda: _only(manager)["completed"])
        await manager.stop()
        assert store.rows[0]["state"] == "running" and store.rows[0]["completed"] == GB

        restarted, _ = _manager(server, store)
        await restarted.resume()
        assert _only(restarted)["percent"] == 25, "progress carries over instead of starting at zero"
        await _until(lambda: server.requests == 2)
        server.release.set()
        await _until(lambda: _only(restarted)["state"] == "done")

        third, _ = _manager(server, store)
        await _until(lambda: store.rows[0]["state"] == "done")
        await third.resume()
        await asyncio.sleep(0.02)
        assert server.requests == 2, "a finished download isn't sent again"
    asyncio.run(run())


def test_a_failure_keeps_its_reason_and_a_new_start_replaces_it():
    async def run():
        server, store = Ollama(), Store()
        server.last = {"error": "requires a newer version of Ollama"}
        server.release.set()
        manager, _ = _manager(server, store)
        await manager.start("sample", "tiny")
        await _until(lambda: _only(manager)["state"] == "failed")
        assert "Update Ollama" in _only(manager)["error"]
        server.release.clear()
        await manager.start("sample", "tiny")
        assert (_only(manager)["state"], _only(manager)["error"]) == ("running", None)
        await manager.stop()
    asyncio.run(run())


def test_progress_adds_layers_up():
    progress = Progress(None)
    assert progress.add({"status": "pulling manifest"}) is None
    assert progress.add({"digest": "a", "total": 100, "completed": 100}) == (100, 100)
    assert progress.add({"digest": "b", "total": 50}) == (100, 150)
    known = Progress(150)
    assert known.add({"digest": "a", "total": 100, "completed": 40}) == (40, 150)
    assert known.add({"digest": "a", "total": 100, "completed": 60}) == (60, 150)


def test_the_route_refuses_a_bad_name_or_access(monkeypatch):
    from fastapi import HTTPException

    from llm_bawt.providers import ollama
    from llm_bawt.service.routes import models as routes

    monkeypatch.setattr(routes, "get_service", lambda: SimpleNamespace(config=None))

    def refuse(config, access):
        raise ollama.OllamaAccessError(f"'{access}' is not an Ollama access")

    monkeypatch.setattr(ollama, "access_server", refuse)
    for model, access in (("Not A Model", "sample"), ("tiny", "missing")):
        with pytest.raises(HTTPException) as caught:
            asyncio.run(routes.start_ollama_pull(routes.OllamaPullRequest(model=model, access=access)))
        assert caught.value.status_code == 400


def test_changing_a_download_needs_the_service_token():
    from llm_bawt.service.routes import models as routes
    from llm_bawt.service.routes.service_auth import require_service_token

    guarded = {(method, route.path) for route in routes.router.routes for method in getattr(route, "methods", ())
               if "/ollama/pull" in route.path and any(d.call is require_service_token for d in route.dependant.dependencies)}
    assert guarded == {("POST", "/v1/models/ollama/pulls"), ("DELETE", "/v1/models/ollama/pulls/{pull_id}")}
