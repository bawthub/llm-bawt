"""TASK-3162: a run's Playwright MCP sessions are closed at teardown."""

import asyncio

import httpx
from fastapi import FastAPI

from claude_code_bridge.proxy import browser_sessions

UPSTREAM = "http://playwright.test/mcp"


def test_run_sessions_are_recorded_and_deleted(monkeypatch):
    seen: list[tuple[str, str | None]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.headers.get("mcp-session-id")))
        return httpx.Response(200, headers={"mcp-session-id": "s-1"}, stream=httpx.ByteStream(b"ok"))

    monkeypatch.setattr(browser_sessions, "_client", httpx.AsyncClient(transport=httpx.MockTransport(upstream)))
    monkeypatch.setattr(browser_sessions, "_sessions", {})
    browser_sessions.configure(UPSTREAM)
    app = FastAPI()
    app.include_router(browser_sessions.router)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://bridge") as client:
            response = await client.post("/browser/run-1/mcp", content=b"{}")
            assert response.status_code == 200 and response.text == "ok"
        assert browser_sessions._sessions == {"run-1": {"s-1"}}
        assert await browser_sessions.close_run("run-1") == 1
        assert await browser_sessions.close_run("run-1") == 0

    asyncio.run(run())
    assert seen == [("POST", None), ("DELETE", "s-1")]


def test_run_url_is_scoped_to_the_run():
    assert browser_sessions.run_url("http://127.0.0.1:9", "req-7") == "http://127.0.0.1:9/browser/req-7/mcp"


def _setup(monkeypatch, upstream):
    monkeypatch.setattr(browser_sessions, "_client", httpx.AsyncClient(transport=httpx.MockTransport(upstream)))
    monkeypatch.setattr(browser_sessions, "_sessions", {})
    monkeypatch.setattr(browser_sessions, "_closed", browser_sessions.OrderedDict())
    monkeypatch.setattr(browser_sessions, "_RETRY_BASE_S", 0)
    browser_sessions.configure(UPSTREAM)
    app = FastAPI()
    app.include_router(browser_sessions.router)
    return app


def test_session_arriving_after_teardown_is_deleted(monkeypatch):
    seen: list[tuple[str, str | None]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.headers.get("mcp-session-id")))
        return httpx.Response(200, headers={"mcp-session-id": "late"}, stream=httpx.ByteStream(b"ok"))

    app = _setup(monkeypatch, upstream)

    async def run():
        assert await browser_sessions.close_run("run-2") == 0
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://bridge") as client:
            await client.post("/browser/run-2/mcp", content=b"{}")
        await asyncio.gather(*list(browser_sessions._tasks))
        assert browser_sessions._sessions == {}

    asyncio.run(run())
    assert seen == [("POST", None), ("DELETE", "late")]


def test_transient_delete_failure_is_retried_and_not_counted(monkeypatch):
    codes = iter([503, 503, 200])

    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(codes))

    _setup(monkeypatch, upstream)
    browser_sessions._sessions["run-3"] = {"s"}
    assert asyncio.run(browser_sessions.close_run("run-3")) == 1

    monkeypatch.setattr(browser_sessions, "_client", httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(503))))
    browser_sessions._sessions["run-4"] = {"s"}
    assert asyncio.run(browser_sessions.close_run("run-4")) == 0


def test_upstream_closed_when_client_send_fails(monkeypatch):
    closed = []

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"a"
            yield b"b"

        async def aclose(self):
            closed.append(True)

    app = _setup(monkeypatch, lambda r: httpx.Response(200, stream=Stream()))

    async def run():
        messages = [{"type": "http.request", "body": b"", "more_body": False}]

        async def receive():
            if messages:
                return messages.pop()
            await asyncio.sleep(10)

        async def send(message):
            if message["type"] == "http.response.body":
                raise OSError("client gone")

        scope = {"type": "http", "method": "GET", "path": "/browser/r/mcp", "headers": [],
                 "query_string": b"", "root_path": "", "scheme": "http", "server": ("t", 80), "http_version": "1.1"}
        try:
            await app(scope, receive, send)
        except Exception:
            pass

    asyncio.run(run())
    assert closed
