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
