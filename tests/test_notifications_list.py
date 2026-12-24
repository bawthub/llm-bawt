"""notifications_list contracts (TASK-2066). No live BawtHub."""
from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from llm_bawt.bot_access import BotAccessError
from llm_bawt.bot_tags import TagSnapshot
from llm_bawt.mcp_server import bot_access_identity, notify_tools


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def bell(monkeypatch):
    state = SimpleNamespace(caller=SimpleNamespace(bot_id="fixture-bot", user_id="fixture-user"),
                            requests=[], status=200,
                            tags=TagSnapshot(tags={"fixture-bot": frozenset(), "hidden-bot": frozenset({"private"})}),
                            body={"items": [{"kind": "alert", "title": "Swap firing"}]})

    def trusted_caller():
        if isinstance(state.caller, Exception):
            raise state.caller
        return state.caller

    def handler(request: httpx.Request) -> httpx.Response:
        state.requests.append(request)
        return httpx.Response(state.status, json=state.body)

    monkeypatch.setattr(bot_access_identity, "trusted_caller", trusted_caller)
    monkeypatch.setattr(notify_tools, "BotTags", lambda: SimpleNamespace(snapshot=lambda: state.tags))
    monkeypatch.setattr(notify_tools, "_bell_http", lambda: httpx.AsyncClient(
        base_url="http://bell.example.test", transport=httpx.MockTransport(handler)))
    return state


@pytest.mark.anyio
async def test_reads_the_signed_callers_bell_with_filters(bell):
    result = await notify_tools.notifications_list(bot_id="fixture-bot", kind="alert",
                                                   since="2026-11-06T00:00:00Z", limit=5)
    assert result == bell.body
    [request] = bell.requests
    assert request.method == "GET" and request.url.path == "/internal/notifications"
    assert dict(request.url.params) == {"user": "fixture-user", "limit": "5", "kind": "alert",
                                        "since": "2026-11-06T00:00:00Z", "exclude_bot": "hidden-bot"}


@pytest.mark.anyio
@pytest.mark.parametrize("caller,seen", [("fixture-bot", ["fixture-bot"]),
                                         ("hidden-bot", ["hidden-bot", "fixture-bot"])])
async def test_a_private_bots_entries_reach_only_itself(bell, caller, seen):
    """TASK-4104: even from a BawtHub that ignores exclude_bot."""
    bell.caller = SimpleNamespace(bot_id=caller, user_id="fixture-user")
    bell.body = {"items": [{"bot": "hidden-bot", "body": "secret"}, {"bot": "fixture-bot", "body": "hi"}]}
    result = await notify_tools.notifications_list(bot_id="hidden-bot")
    assert [item["bot"] for item in result["items"]] == seen


@pytest.mark.anyio
async def test_unreadable_tags_show_nothing(bell):
    bell.tags = TagSnapshot.unavailable()
    assert await notify_tools.notifications_list(bot_id="fixture-bot") == {"error": "policy_unavailable"}
    assert bell.requests == []


@pytest.mark.anyio
@pytest.mark.parametrize("caller", [None, BotAccessError("caller_unavailable"),
                                    SimpleNamespace(bot_id="fixture-bot", user_id=None)])
async def test_unverified_caller_reads_nothing(bell, caller):
    bell.caller = caller
    assert await notify_tools.notifications_list(bot_id="fixture-bot") == {"error": "caller_unverified"}
    assert bell.requests == []


@pytest.mark.anyio
async def test_bell_error_is_reported(bell):
    bell.status, bell.body = 400, {"error": "unknown kind"}
    assert await notify_tools.notifications_list(bot_id="fixture-bot") == {"error": "unknown kind"}
