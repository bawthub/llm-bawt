"""BawtHub relay (TASK-3418): bot identity from the turn, nothing else forwarded."""
from __future__ import annotations

import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.service.routes import bawthub_relay
from llm_bawt.task_turn_context import TaskTurnContext, TaskTurnContextError

SEEN: list[httpx.Request] = []


def _upstream(request: httpx.Request) -> httpx.Response:
    SEEN.append(request)
    return httpx.Response(200, json={"ok": True}, headers={"set-cookie": "x=1"})


@pytest.fixture
def client(monkeypatch):
    SEEN.clear()

    def fake_open(raw: str) -> TaskTurnContext:
        if raw != "good":
            raise TaskTurnContextError("invalid capability")
        return TaskTurnContext(session_id="s", turn_id="t", trigger_message_id="m",
                               bot_id="examplebot", user_id="exampleuser", issued_at=0)

    monkeypatch.setattr(bawthub_relay, "open_task_turn_context", fake_open)
    monkeypatch.setattr(bawthub_relay, "_client",
                        httpx.AsyncClient(transport=httpx.MockTransport(_upstream)))
    monkeypatch.setattr(bawthub_relay.bot_admin_access, "is_enabled", lambda: False)
    monkeypatch.setenv("LLM_BAWT_TASK_API_URL", "http://hub.test:3000")
    app = FastAPI()
    app.include_router(bawthub_relay.router)
    return TestClient(app)


def test_forwards_as_turn_bot_and_strips_caller_headers(client):
    res = client.get(
        "/v1/bawthub/api/tasks/TASK-1/x?user=a&user=b",
        headers={"X-LLM-Bawt-Task-Turn-Context": "good", "X-Agent-Bot-Id": "otherbot",
                 "Authorization": "Bearer stolen", "Cookie": "s=1", "X-Forwarded-User": "someone"},
    )
    assert res.status_code == 200 and res.json() == {"ok": True}
    assert "set-cookie" not in res.headers
    req = SEEN[-1]
    assert str(req.url) == "http://hub.test:3000/api/tasks/TASK-1/x?user=a&user=b"
    assert req.headers["x-agent-bot-id"] == "examplebot"
    for name in ("cookie", "x-forwarded-user", "x-llm-bawt-task-turn-context"):
        assert name not in req.headers
    assert req.headers.get("authorization") != "Bearer stolen"
    assert req.method == "GET"


@pytest.mark.parametrize("headers", [{}, {"X-LLM-Bawt-Task-Turn-Context": "bad"}])
def test_refuses_without_valid_turn(client, headers):
    res = client.get("/v1/bawthub/api/tasks", headers=headers)
    assert res.status_code == 403
    res = client.post("/v1/bawthub/task-associations/resolve", json={"turnIds": []}, headers=headers)
    assert res.status_code == 403
    assert not SEEN


def test_association_lookup_reaches_only_the_internal_resolve_route(client, monkeypatch):
    monkeypatch.setattr(bawthub_relay, "internal_url", lambda: "http://hub.test:3002")
    body = {"triggerMessageIds": ["m1"]}
    res = client.post("/v1/bawthub/task-associations/resolve?x=1", json=body,
                      headers={"X-LLM-Bawt-Task-Turn-Context": "good", "X-Agent-Bot-Id": "otherbot",
                               "Authorization": "Bearer stolen", "Cookie": "s=1"})
    assert res.status_code == 200 and res.json() == {"ok": True}
    req = SEEN[-1]
    assert (req.method, str(req.url)) == ("POST", "http://hub.test:3002/internal/tasks/associations/resolve")
    assert json.loads(req.content) == body
    assert req.headers["x-agent-bot-id"] == "examplebot"
    assert "cookie" not in req.headers and req.headers.get("authorization") != "Bearer stolen"


@pytest.mark.parametrize("path", ["a/%2e%2e/b", "a%2Fb", "a/../b"])
def test_refuses_path_escapes(path):
    with pytest.raises(Exception):
        bawthub_relay.relay_path(path)


def test_relay_path_confined_to_task_scope():
    assert bawthub_relay.relay_path("tasks/TASK-1") == "/api/tasks/TASK-1"
    assert bawthub_relay.relay_path("openapi.json") == "/api/openapi.json"
    assert bawthub_relay.relay_path("feedback/abc/motion-recording") == "/api/feedback/abc/motion-recording"


@pytest.mark.parametrize("path", ["system/bots/x/deleted", "v1/voice", "tasksx", "playground", "feedbackx"])
def test_refuses_routes_outside_scope(client, path):
    res = client.get(f"/v1/bawthub/api/{path}", headers={"X-LLM-Bawt-Task-Turn-Context": "good"})
    assert res.status_code == 403
    assert not SEEN


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
def test_refuses_writes(client, method):
    # Codex review: e.g. POST /api/tasks/tasks/reorder is UI-only; bot writes
    # go through the MCP task tools.
    headers = {"X-LLM-Bawt-Task-Turn-Context": "good"}
    res = client.request(method, "/v1/bawthub/api/tasks/tasks/reorder", json={}, headers=headers)
    assert res.status_code == 405
    # Any other write is refused the same way while bot admin access is off,
    # and one a person may approve says how to ask (TASK-4792).
    expected = 403 if method == "PATCH" else 405
    assert client.request(method, "/v1/bawthub/api/preferences/entry", headers=headers).status_code == expected
    assert not SEEN


def test_a_release_pick_is_relayed_but_no_other_release_write(client):
    headers = {"X-LLM-Bawt-Task-Turn-Context": "good"}
    res = client.post("/v1/bawthub/api/tasks/releases/v0.1.9/pick", json={"shipping": [], "later": []}, headers=headers)
    assert res.status_code == 200
    assert (SEEN[-1].method, str(SEEN[-1].url)) == ("POST", "http://hub.test:3000/api/tasks/releases/v0.1.9/pick")
    assert SEEN[-1].headers["x-agent-bot-id"] == "examplebot"
    SEEN.clear()
    for path in ("releases", "releases/v0.1.9/ship", "releases/v0.1.9/tasks", "releases/a/b/pick"):
        assert client.post(f"/v1/bawthub/api/tasks/{path}", json={}, headers=headers).status_code == 405
    assert not SEEN


def test_feedback_item_patch_is_a_relayed_write(client):
    res = client.patch("/v1/bawthub/api/feedback/fb1", json={"status": "fixed", "fixNote": "moved it"},
                       headers={"X-LLM-Bawt-Task-Turn-Context": "good"})
    assert res.status_code == 200
    req = SEEN[-1]
    assert (req.method, str(req.url)) == ("PATCH", "http://hub.test:3000/api/feedback/fb1")
    assert req.headers["x-agent-bot-id"] == "examplebot"


@pytest.mark.parametrize("path", ["feedback/fb1/motion-recording", "feedback", "tasks/TASK-1"])
def test_no_other_patch_is_relayed(client, path):
    res = client.patch(f"/v1/bawthub/api/{path}", json={}, headers={"X-LLM-Bawt-Task-Turn-Context": "good"})
    assert res.status_code == 405
    assert not SEEN
