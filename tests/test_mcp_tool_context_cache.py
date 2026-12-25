"""Both bridges pick up an edited tool-context prompt without a restart (TASK-3975)."""
from __future__ import annotations

import asyncio

import httpx
import pytest

from agent_bridge import mcp_tool_context
from agent_bridge.mcp_inventory import render_tool_context
from claude_code_bridge.session_ops import ClaudeSessionMixin
from codex_bridge.session_ops import CodexSessionMixin
from llm_bawt.prompts.synced_defaults import shipped_body


@pytest.fixture(params=[ClaudeSessionMixin, CodexSessionMixin])
def rig(request, monkeypatch):
    class Rig:
        body: str | None = "first {bot_slug}"  # None: the app is down
        calls = 0
        now = 1000.0

        def text(self, bot="al"):
            return asyncio.run(bridge._get_mcp_tool_context(bot, "operator")).split("\n")[0]

    rig = Rig()

    def handler(_request):
        rig.calls += 1
        return httpx.Response(503) if rig.body is None else httpx.Response(200, json={"body": rig.body})

    client = httpx.AsyncClient
    monkeypatch.setattr(mcp_tool_context.httpx, "AsyncClient",
                        lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(mcp_tool_context.time, "monotonic", lambda: rig.now)
    bridge = object.__new__(request.param)
    bridge._app_api_url = "http://app"
    return rig


def test_an_edit_shows_after_the_cache_expires(rig):
    assert rig.text() == "first al"
    rig.body = "second {bot_slug}"
    assert rig.text() == "first al" and rig.calls == 1
    rig.now += mcp_tool_context.CACHE_SECONDS
    assert rig.text() == "second al"


def test_a_failed_first_read_uses_the_shipped_text_and_is_not_kept(rig):
    rig.body = None
    shipped = render_tool_context(shipped_body(mcp_tool_context.MCP_TOOL_CONTEXT_KEY), "al", "operator")
    assert rig.text() == shipped.split("\n")[0]
    rig.body = "first {bot_slug}"
    assert rig.text() == "first al"


def test_an_expired_answer_is_kept_while_the_app_is_down(rig):
    assert rig.text() == "first al"
    rig.body, rig.now = None, rig.now + mcp_tool_context.CACHE_SECONDS
    assert rig.text() == "first al"
    rig.body = "second {bot_slug}"
    assert rig.text() == "second al"
