"""TASK-5194: ``vrchat`` exists only for the bot on a call in VRChat, and returns a fresh picture."""
from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace

import httpx
import pytest

from llm_bawt.bot_access import BotAccessError
from llm_bawt.calls import game
from llm_bawt.calls import settings as call_setting
from llm_bawt.integrations.bawthub_mcp import client as mcp_client
from llm_bawt.mcp_server import vrchat_tools as tools
from llm_bawt.mcp_server.server import mcp
from llm_bawt.ready_tools.preload import ALWAYS_LOAD_META

USER = "sample-user"
JPEG = b"\xff\xd8\xff\xe0picture"


@pytest.fixture
def calls(monkeypatch):
    """The voice server's list, and how often it was read."""
    state = SimpleNamespace(rows=[], reads=0, down=False)

    def get(url, **_):
        state.reads += 1
        if state.down:
            raise httpx.ConnectError("down")
        return httpx.Response(200, json={"sessions": state.rows}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(game, "_ask_again_at", 0.0)
    monkeypatch.setattr(game, "_calls", frozenset())
    state.expire = lambda: monkeypatch.setattr(game, "_ask_again_at", 0.0)
    return state


def _row(bot, in_game="vrchat"):
    return {"bot_id": bot, "user_id": USER, "connected_at": "now", "game": in_game}


def _on(bot="ada", user=USER):
    return game.on_call_in(game.VRCHAT, user, bot)


def test_it_follows_the_bot_the_call_is_on_now(calls):
    calls.rows = [_row("ada"), _row("cy", ""), {"bot_id": "dee", "user_id": USER}]
    assert _on("Ada") and not _on("bob") and not _on("cy") and not _on("dee") and not _on(user="other")
    assert calls.reads == 1
    calls.rows = [_row("bob")]
    calls.expire()
    assert _on("bob") and not _on("ada")


def test_a_voice_server_that_is_down_means_no_tool_and_is_left_alone(calls):
    calls.down = True
    assert not _on() and not _on()
    assert calls.reads == 1


@pytest.fixture
def caller(monkeypatch):
    state = SimpleNamespace(is_=SimpleNamespace(bot_id="ada", user_id=USER))

    def signed():
        if isinstance(state.is_, Exception):
            raise state.is_
        return state.is_

    monkeypatch.setattr(tools, "signed_caller", signed)
    return state


def _listed():
    return next((tool for tool in asyncio.run(mcp.list_tools()) if tool.name == "vrchat"), None)


def test_only_the_bot_on_the_call_has_it_and_then_it_is_ready(calls, caller):
    assert _listed() is None
    calls.rows = [_row("ada")]
    calls.expire()
    tool = _listed()
    assert tool.meta[ALWAYS_LOAD_META] and tool.input_schema["properties"]["action"]
    caller.is_ = SimpleNamespace(bot_id="bob", user_id=USER)
    assert _listed() is None
    caller.is_ = BotAccessError("caller_unverified")
    assert _listed() is None


def test_the_picture_comes_back_with_its_place_in_the_chat(calls, caller, monkeypatch):
    calls.rows = [_row("ada")]
    sent, answer = [], {"picture": base64.b64encode(JPEG).decode()}

    async def ask(event):
        sent.append(event)
        return answer

    async def keep(picture, bot_id, user_id, _session):
        assert (picture, bot_id, user_id) == (JPEG, "ada", USER)
        return {"asset_id": "ma_1"}

    monkeypatch.setattr(tools, "_ask_window", ask)
    monkeypatch.setattr(tools, "keep_picture", keep)
    info, picture = asyncio.run(tools.vrchat("screenshot"))
    assert json.loads(info) == {"asset_id": "ma_1"} and picture.data == JPEG
    assert (sent[0]["_type"], sent[0]["bot_id"], sent[0]["action"]) == ("vrchat", "ada", "screenshot")

    for answer in (call_setting.NO_WINDOW, {"picture": "bm8="}, {}):
        out, = asyncio.run(tools.vrchat("screenshot"))
        assert out["error"]
    calls.rows = []
    calls.expire()
    assert "not on a call" in asyncio.run(tools.vrchat("screenshot"))[0]["error"]
    assert len(sent) == 4


def test_a_chat_bots_tools_are_listed_again_when_its_call_starts_or_ends(monkeypatch):
    state = SimpleNamespace(live=False, late=False, lists=0)
    client = mcp_client.BawtHubMcpClient("http://mcp.example:8001",
                                         usable_now=lambda: frozenset({"vrchat"} if state.live else ()))

    def listed(coro, _timeout, stop=None):
        coro.close()
        state.lists += 1
        names = ["tasks_board", *(["vrchat"] if state.live and not state.late else [])]
        return [SimpleNamespace(name=name, description="", input_schema={}) for name in names]

    monkeypatch.setattr(mcp_client, "run_bounded", listed)
    for live, lists in ((False, 1), (False, 1), (True, 2), (True, 2), (False, 3)):
        state.live = live
        client.catalog("turn-token")
        assert ("vrchat" in client.cached_names(), state.lists) == (live, lists)
    # The server may learn of the call a moment later than the chat does.
    state.live = state.late = True
    client.catalog("turn-token")
    state.late = False
    client.catalog("turn-token")
    assert "vrchat" in client.cached_names()
