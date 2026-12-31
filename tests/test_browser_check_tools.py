"""``browser_check_session`` returns a one-use link for the trusted turn's bot (TASK-1659, TASK-5023)."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from llm_bawt.bawthub_auth.service_token import BawtHubServiceAuth
from llm_bawt.mcp_server import browser_check_tools as bc
from llm_bawt.task_turn_context import TaskTurnContext

LINK = {
    "entityId": "browser-check",
    "path": "/api/auth/browser-check?t=fixture-token",
    "linkExpiresAt": "2030-01-01T00:00:00.000Z",
}


@pytest.fixture
def rig(monkeypatch):
    state: dict = {"requests": [], "bot": "fixture-bot", "status": 201}
    monkeypatch.setenv("BAWTHUB_BROWSER_CHECK_INTERNAL_URL", "http://bawthub.test:3002/")
    monkeypatch.setenv("BAWTHUB_BROWSER_CHECK_ORIGIN", "https://ui.example.test")

    class _Token:
        def read(self):
            return "fixture-service-token"

    def handle(request: httpx.Request) -> httpx.Response:
        state["requests"].append(request)
        # Like BawtHub's internal port with sessions on: no service bearer, no mint.
        if request.headers.get("authorization") != "Bearer fixture-service-token":
            return httpx.Response(401, json={"error": "unauthorized"})
        if state["status"] != 201:
            return httpx.Response(state["status"], json={"error": "nope", "code": "x"})
        return httpx.Response(201, json=LINK)

    def context():
        if state["bot"] is None:
            raise ValueError("no capability")
        return TaskTurnContext(session_id="s", turn_id="t", trigger_message_id="m",
                               bot_id=state["bot"], user_id="u", issued_at=0)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(bc, "current_task_turn_context", context)
    monkeypatch.setattr(bc, "service_auth", lambda: BawtHubServiceAuth(_Token()))
    monkeypatch.setattr(bc.httpx, "AsyncClient", lambda **kw: real_client(
        transport=httpx.MockTransport(handle), **kw))
    return state


def _call():
    return asyncio.run(bc.browser_check_session())


def test_returns_a_link_at_the_origin_for_the_trusted_bot(rig):
    res = _call()
    [req] = rig["requests"]
    assert req.method == "POST"
    assert str(req.url) == "http://bawthub.test:3002/internal/auth/browser-check-link"
    assert req.headers["x-agent-bot-id"] == "fixture-bot"
    assert req.headers["authorization"] == "Bearer fixture-service-token"
    assert res["entityId"] == "browser-check"
    assert res["origin"] == "https://ui.example.test"
    assert res["signInUrl"] == "https://ui.example.test/api/auth/browser-check?t=fixture-token"
    assert res["linkExpiresAt"] == "2030-01-01T00:00:00.000Z"
    assert "cookies" not in res


def test_without_a_trusted_turn_nothing_is_requested(rig):
    rig["bot"] = None
    assert "trusted bot turn" in _call()["error"]
    assert rig["requests"] == []


def test_unconfigured_deployment_refuses(rig, monkeypatch):
    monkeypatch.delenv("BAWTHUB_BROWSER_CHECK_INTERNAL_URL")
    error = _call()["error"]
    assert "not set up" in error and "never ask anyone for a password" in error
    # Unset config says nothing about sign-in, so it must not claim sessions are off.
    assert "sessions are off" not in error
    assert rig["requests"] == []


def test_sessions_off_404_explains_no_session_needed(rig):
    rig["status"] = 404
    result = _call()
    assert result["status"] == 404
    assert "sessions are off" in result["error"] and "user_required" in result["error"]
    # Ambiguous 404: a wrong internal URL must be named too.
    assert "BAWTHUB_BROWSER_CHECK_INTERNAL_URL" in result["error"]


def test_bawthub_refusal_is_reported(rig):
    rig["status"] = 403
    assert _call() == {"error": "nope", "status": 403}
