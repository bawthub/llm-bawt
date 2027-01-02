"""TASK-4985: ``avatar_animation`` asks the windows showing the bot's avatar and reports what they did."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import fakeredis.aioredis
import pytest

from llm_bawt.avatar import moves
from llm_bawt import ui_navigation as nav
from llm_bawt.bot_access import BotAccessError
from llm_bawt.mcp_server import avatar_animation_tools as tools
from llm_bawt.ready_tools import combine

USER = "sample-user"
PLAYED = {"played": True, "name": "Wave"}
HIDDEN = {"played": False, "reason": "hidden"}


def _ask(monkeypatch, *answers):
    monkeypatch.setattr(moves, "ANSWER_SECONDS", 0.2)
    monkeypatch.setattr(moves, "UPGRADE_SECONDS", 0.1)

    async def run():
        client = fakeredis.aioredis.FakeRedis(decode_responses=True)
        event = moves.new_event(bot_id="ada", user_id=USER, name="Wave")
        asking = asyncio.create_task(moves.ask(client, event))
        while not (rows := await client.xrange(f"events:ada:{USER}")):
            await asyncio.sleep(0.01)
        for answer in answers:
            assert await nav.record_ack(client, request_id=event["request_id"], bot_id="ada", user_id=USER,
                                        outcome=json.dumps(answer))
        result = await asking
        assert not await client.exists(nav.request_key(event["request_id"]), nav.ack_key(event["request_id"]))
        return result, json.loads(rows[-1][1]["payload"])

    return asyncio.run(run())


def test_a_window_that_played_it_wins_over_one_that_could_not(monkeypatch):
    answer, event = _ask(monkeypatch, HIDDEN, PLAYED)
    assert answer == PLAYED
    assert (event["_type"], event["bot_id"], event["user_id"], event["name"]) == ("avatar_animation", "ada", USER, "Wave")


def test_no_window_is_no_answer_and_one_that_could_not_says_so(monkeypatch):
    assert _ask(monkeypatch)[0] is None
    assert _ask(monkeypatch, HIDDEN)[0] == HIDDEN


def test_the_list_has_the_moves_of_every_window(monkeypatch):
    page = {"animations": [{"name": "Wave"}, {"name": "Salute"}]}
    game = {"animations": [{"name": "Wave"}, {"name": "Walk Forward"}]}
    names = [move["name"] for move in _ask(monkeypatch, HIDDEN, page, game)[0]["animations"]]
    assert names == ["Wave", "Salute", "Walk Forward"]


@pytest.fixture
def tool(monkeypatch):
    state = SimpleNamespace(sent=[], answer=PLAYED, caller=SimpleNamespace(bot_id="ada", user_id=USER))

    def signed():
        if isinstance(state.caller, Exception):
            raise state.caller
        return state.caller

    async def ask(event):
        state.sent.append(event)
        if isinstance(state.answer, Exception):
            raise state.answer
        return state.answer

    monkeypatch.setattr(tools, "signed_caller", signed)
    monkeypatch.setattr(tools, "_ask", ask)
    state.call = lambda **args: asyncio.run(tools.avatar_animation(**args))
    return state


def test_the_callers_own_avatar_is_asked(tool):
    assert tool.call(name=" wave ") == PLAYED
    assert (tool.sent[0]["bot_id"], tool.sent[0]["user_id"], tool.sent[0]["name"]) == ("ada", USER, "wave")
    tool.answer = {"animations": [{"name": "Wave"}]}
    assert tool.call() == tool.answer
    assert tool.sent[1]["name"] is None


@pytest.mark.parametrize("answer, words", [
    (None, "ui_navigate path=/avatar"),
    (HIDDEN, "in the background"),
    ({"played": False, "reason": "unknown", "animations": []}, "no move by that name"),
    ({"played": False, "reason": "stopped"}, "was to stop"),
    ({"played": False, "reason": "something new"}, "could not play"),
])
def test_it_never_claims_a_move_nobody_saw(tool, answer, words):
    tool.answer = answer
    result = tool.call(name="wave")
    assert result["played"] is False and words in result["message"]


def test_refused_and_unreachable_are_errors(tool):
    tool.answer = RuntimeError("no redis")
    assert "error" in tool.call(name="wave")
    tool.caller, tool.sent = BotAccessError("caller_unverified"), []
    assert tool.call(name="wave") == {"error": "caller_unverified"} and not tool.sent


@pytest.mark.parametrize("call, played", [
    ({"tool": "avatar_animation", "result": json.dumps(PLAYED)}, True),
    ({"tool": "mcp__bawthub__avatar_animation", "result": json.dumps([{"type": "text", "text": json.dumps(PLAYED)}])}, True),
    ({"tool": "avatar_animation", "result": json.dumps(HIDDEN)}, False),
    ({"tool": "avatar_animation", "result": json.dumps(PLAYED), "is_error": True}, False),
    ({"tool": "avatar_animation"}, False),
    ({"tool": "call_action", "result": json.dumps(PLAYED)}, False),
])
def test_only_a_played_move_replaces_the_automatic_one(call, played):
    assert moves.played_in_turn([call]) is played


def test_chat_bots_have_it_ready_and_claude_code_bots_look_it_up():
    assert "avatar_animation" in combine(None, chat=True).tools
    assert "avatar_animation" not in combine(None).tools
