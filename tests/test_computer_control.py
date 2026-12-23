"""TASK-3790: ``computer_use`` runs one action on one companion, at most once."""
from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace

import fakeredis.aioredis
import pytest

from agent_bridge.content_provenance import external_source
from llm_bawt import computer_control as control
from llm_bawt.mcp_server import computer_tools

USER = "sample-user"
STREAM = f"events:vex:{USER}"
JPEG = base64.b64encode(b"\xff\xd8\xff\xe0data").decode()
A, B = "a" * 32, "b" * 32


@pytest.fixture(autouse=True)
def short_waits(monkeypatch):
    monkeypatch.setattr(control, "CLAIM_SECONDS", 0.3)
    monkeypatch.setattr(control, "RESULT_SECONDS", 0.3)


async def _event(client, n=1) -> dict:
    for _ in range(200):
        rows = await client.xrange(STREAM)
        if len(rows) >= n:
            return json.loads(rows[-1][1]["payload"])
        await asyncio.sleep(0.005)
    raise AssertionError("no event published")


def _reply(client, event, status, claim=A, *, bot="vex", user=USER, **fields):
    return control.record_reply(client, request_id=event["request_id"], bot_id=bot, user_id=user,
                                claim=claim, reply={"status": status, **fields})


def _ask(client, **kwargs):
    return asyncio.create_task(control.ask(client, bot_id="vex", user_id=USER,
                                           action={"kind": "screenshot"}, **kwargs))


def _run(scenario):
    asyncio.run(scenario(fakeredis.aioredis.FakeRedis(decode_responses=True)))


def test_claimed_then_done_and_later_actions_stay_on_that_computer():
    async def scenario(client):
        waiter = _ask(client)
        event = await _event(client)
        assert event["computer"] is None
        assert await _reply(client, event, "claimed", computer="desk")
        assert await _reply(client, event, "done", computer="desk", image=JPEG)
        assert (await waiter)["image"] == JPEG
        waiter = _ask(client)
        assert (await _event(client, 2))["computer"] == "desk"
        assert (await waiter)["status"] == "no_client"
        # It went away, so the next call may find another computer.
        waiter = _ask(client)
        assert (await _event(client, 3))["computer"] is None
        await waiter
    _run(scenario)


def test_only_the_first_window_can_claim_and_only_it_can_answer():
    async def scenario(client):
        waiter = _ask(client)
        event = await _event(client)
        assert not await _reply(client, event, "done")
        assert await _reply(client, event, "claimed", A)
        assert not await _reply(client, event, "claimed", B)
        assert not await _reply(client, event, "claimed", A)
        assert not await _reply(client, event, "done", B)
        assert await _reply(client, event, "refused", A, message="stopped")
        assert (await waiter)["message"] == "stopped"
        assert not await _reply(client, event, "claimed", B)
    _run(scenario)


def test_another_user_or_bot_cannot_answer():
    async def scenario(client):
        waiter = _ask(client)
        event = await _event(client)
        assert not await _reply(client, event, "claimed", user="other")
        assert not await _reply(client, event, "claimed", bot="byte")
        assert (await waiter)["status"] == "no_client"
    _run(scenario)


def test_a_switched_off_computer_does_not_hide_one_that_is_on():
    async def scenario(client):
        waiter = _ask(client)
        event = await _event(client)
        assert await _reply(client, event, "off", B)
        assert await _reply(client, event, "claimed", A)
        assert await _reply(client, event, "done", A)
        assert (await waiter)["status"] == "done"
        waiter = _ask(client)
        assert await _reply(client, await _event(client, 2), "off", B)
        assert (await waiter)["status"] == "off"
    _run(scenario)


def test_a_claim_without_a_result_is_unconfirmed_and_a_late_claim_is_refused():
    async def scenario(client):
        waiter = _ask(client)
        event = await _event(client)
        assert await _reply(client, event, "claimed")
        assert (await waiter)["status"] == "unconfirmed"
        assert not await _reply(client, event, "done")
        waiter = _ask(client)
        event = await _event(client, 2)
        await waiter
        assert not await _reply(client, event, "claimed")
    _run(scenario)


@pytest.mark.parametrize("args,expected", [
    (("click", None, None, None, "left", 1, None), "click needs"),
    (("click", 1, None, None, "left", 1, None), "both x and y"),
    (("type", None, None, "", "left", 1, None), "type needs text"),
    (("scroll", None, None, None, "left", 1, 0), "scroll needs"),
])
def test_incomplete_actions_are_refused(args, expected):
    assert expected in computer_tools.build_action(*args)


def test_actions_carry_only_their_own_fields():
    build = computer_tools.build_action
    assert build("click", 5, 6, "x", "right", 2, 3) == {"kind": "click", "x": 5, "y": 6, "button": "right", "count": 2}
    assert build("key", None, None, "ctrl+s", "left", 1, None) == {"kind": "key", "text": "ctrl+s"}
    assert build("scroll", 5, 6, None, "left", 1, -3) == {"kind": "scroll", "amount": -3, "x": 5, "y": 6}


def _tool(monkeypatch, reply, caller=SimpleNamespace(bot_id="vex", user_id=USER)):
    from llm_bawt.mcp_server import bot_access_identity
    asked = []

    async def ask(**kwargs):
        asked.append(kwargs)
        return reply

    monkeypatch.setattr(computer_tools, "_ask", ask)
    monkeypatch.setattr(bot_access_identity, "trusted_caller", lambda name, args: caller)
    return asked


def test_the_tool_returns_the_screenshot_for_the_signed_user(monkeypatch):
    asked = _tool(monkeypatch, {"status": "done", "computer": "desk", "changed": True, "image": JPEG})
    image, info = asyncio.run(computer_tools.computer_use("vex", "screenshot"))
    assert image.data.startswith(b"\xff\xd8\xff")
    assert info == {"status": "done", "computer": "desk", "changed": True}
    assert asked[0]["user_id"] == USER


@pytest.mark.parametrize("caller,error", [
    (None, "caller_unverified"), (SimpleNamespace(bot_id="byte", user_id=USER), "caller_mismatch"),
])
def test_unsigned_or_other_callers_never_reach_the_computer(monkeypatch, caller, error):
    asked = _tool(monkeypatch, {"status": "done"}, caller)
    assert asyncio.run(computer_tools.computer_use("vex", "screenshot")) == [{"error": error}]
    assert asked == []


def test_off_says_only_the_user_can_turn_it_on(monkeypatch):
    _tool(monkeypatch, {"status": "off"})
    [info] = asyncio.run(computer_tools.computer_use("vex", "screenshot"))
    assert "Only they can" in info["message"]


@pytest.mark.parametrize("value", ["!!", base64.b64encode(b"GIF89a").decode()])
def test_only_a_jpeg_is_accepted(value):
    with pytest.raises(ValueError):
        control.decode_image(value)


def test_screen_content_is_marked_untrusted():
    assert external_source("mcp__bawthub__computer_use")
