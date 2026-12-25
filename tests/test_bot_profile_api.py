"""The MCP tools' shared profile client: signed caller, compare-and-set, short errors."""
from __future__ import annotations

import asyncio
import uuid

import httpx
import pytest
from cryptography.fernet import Fernet

from llm_bawt.mcp_server import bot_profile_api as api
from llm_bawt.mcp_server import self_model_tools, self_tools, task_association
from llm_bawt.task_turn_context import TASK_TURN_CONTEXT_HEADER, mint_task_turn_context

PROFILE = {"slug": "sample", "endpoint_id": 1, "default_model": "a", "harness": "chat",
           "system_prompt": "old prompt"}


@pytest.fixture
def app(monkeypatch):
    """A real HTTP round trip into a handler; ``app.reply`` answers the PATCH."""
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=PROFILE) if request.method == "GET" else handle.reply

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **_: client(transport=httpx.MockTransport(handle)))
    handle.reply = httpx.Response(200, json=PROFILE)
    handle.seen = seen
    monkeypatch.setenv("LLM_BAWT_SECRET_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr("llm_bawt.service.providers.crypto._fernet", None)
    handle.capability = mint_task_turn_context(
        session_id=str(uuid.uuid4()), turn_id=f"turn-{uuid.uuid4().hex}", trigger_message_id=str(uuid.uuid4()),
        bot_id="sample", user_id="sam")
    binding = task_association.set_current_task_turn_capability(handle.capability)
    yield handle
    task_association.reset_current_task_turn_capability(binding)


def _body(request: httpx.Request) -> dict:
    import json
    return json.loads(request.content)


def test_the_signed_turn_is_forwarded_so_the_route_records_the_bot(app):
    """TASK-1610: the route derives ``bot:<id>`` from this header, not the body."""
    asyncio.run(api.request_profile("PATCH", "sample", {"description": "x"}))
    assert app.seen[0].headers[TASK_TURN_CONTEXT_HEADER] == app.capability


def test_self_tools_write_signed_and_pinned_to_what_they_read(app, monkeypatch):
    monkeypatch.setattr(self_model_tools, "BotTags",
                        lambda: type("T", (), {"snapshot": lambda _s: type("S", (), {"has": lambda *_: False})()})())
    asyncio.run(self_tools.self_system_prompt("sample", "edit", "new prompt"))
    asyncio.run(self_model_tools.self_model("sample", "switch", endpoint_id=2))

    writes = [r for r in app.seen if r.method == "PATCH"]
    assert [_body(r) for r in writes] == [
        {"system_prompt": "new prompt", "expected_fields": {"system_prompt": "old prompt"}},
        {"endpoint_id": 2, "expected_fields": {"endpoint_id": 1}},
    ]
    assert {r.headers[TASK_TURN_CONTEXT_HEADER] for r in writes} == {app.capability}


def test_a_conflicting_edit_says_so_without_echoing_the_other_prompt(app):
    app.reply = httpx.Response(409, json={"detail": {
        "code": "fields_changed", "message": "the profile changed; nothing was saved",
        "current": {"system_prompt": "someone else's long prompt"}}})
    result = asyncio.run(self_tools.self_system_prompt("sample", "edit", "new prompt"))
    assert result["error"] == "Update failed (409): the profile changed; nothing was saved"
