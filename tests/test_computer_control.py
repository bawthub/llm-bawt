"""TASK-3790: ``computer_use`` runs one action on one companion, at most once."""
from __future__ import annotations

import asyncio
import base64
import json
import time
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
def long_waits(monkeypatch):
    """No reply can come too late on a slow machine; ``_time_out`` ends a wait on purpose."""
    monkeypatch.setattr(control, "CLAIM_SECONDS", 60)
    monkeypatch.setattr(control, "RESULT_SECONDS", 60)


class _Redis(fakeredis.aioredis.FakeRedis):
    """Lets a test end one waiter's wait, after it has read the replies already sent."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.out_of_time: set[asyncio.Task] = set()

    async def blpop(self, keys, timeout):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            # Read before the pop: a reply sent before the wait was ended still counts.
            last = asyncio.current_task() in self.out_of_time or loop.time() >= deadline
            got = await super().blpop(keys, timeout=0.01)
            if got or last:
                return got


async def _time_out(client, waiter) -> dict:
    """The outcome once nobody sends anything more."""
    client.out_of_time.add(waiter)
    return await waiter


async def _event(client, n=1) -> dict:
    for _ in range(200):
        rows = await client.xrange(STREAM)
        if len(rows) >= n:
            return json.loads(rows[-1][1]["payload"])
        await asyncio.sleep(0.005)
    raise AssertionError("no event published")


ENDED: set[str] = set()


async def _turn_ended(turn_id: str) -> bool:
    return turn_id in ENDED


def _reply(client, event, status, claim=A, *, bot="vex", user=USER, **fields):
    return control.record_reply(client, request_id=event["request_id"], bot_id=bot, user_id=user,
                                claim=claim, reply={"status": status, **fields}, turn_ended=_turn_ended)


def _ask(client, **kwargs):
    return asyncio.create_task(control.ask(client, bot_id="vex", user_id=USER,
                                           action={"kind": "screenshot"}, **kwargs))


def _run(scenario):
    asyncio.run(scenario(_Redis(decode_responses=True)))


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
        assert (await _time_out(client, waiter))["status"] == "no_client"
        # It went away, so the next call may find another computer.
        waiter = _ask(client)
        assert (await _event(client, 3))["computer"] is None
        await _time_out(client, waiter)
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
        assert (await _time_out(client, waiter))["status"] == "no_client"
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
        assert (await _time_out(client, waiter))["status"] == "off"
    _run(scenario)


def test_a_claim_without_a_result_is_unconfirmed_and_a_late_claim_is_refused(monkeypatch):
    # The one test where the real limits run out. Nothing it sends has to beat them.
    async def scenario(client):
        monkeypatch.setattr(control, "RESULT_SECONDS", 0.05)
        waiter = _ask(client)
        event = await _event(client)
        assert await _reply(client, event, "claimed")
        assert (await waiter)["status"] == "unconfirmed"
        assert not await _reply(client, event, "done")
        monkeypatch.setattr(control, "CLAIM_SECONDS", 0.05)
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
    monkeypatch.setattr(bot_access_identity, "trusted_caller", lambda: caller)
    return asked


def test_the_tool_returns_the_screenshot_for_the_signed_user(monkeypatch):
    asked = _tool(monkeypatch, {"status": "done", "computer": "desk", "changed": True, "image": JPEG})
    async def keep(jpeg, bot, user, _session):
        return {"asset_id": "ma_1"}

    monkeypatch.setattr(computer_tools, "keep_picture", keep)
    info, image = asyncio.run(computer_tools.computer_use("vex", "screenshot"))
    assert image.data.startswith(b"\xff\xd8\xff")
    assert info == {"asset_id": "ma_1", "status": "done", "computer": "desk", "changed": True}
    assert next(iter(info)) == "asset_id"  # the chat finds its picture there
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


# --- one bot at a time on a computer (TASK-4495) ---

async def _start(client, bot, at="desk", **kwargs):
    """``bot`` asks for an action and the computer ``at`` claims it: (waiter, event, accepted)."""
    stream = f"events:{bot}:{USER}"
    before = await client.xlen(stream)
    waiter = asyncio.create_task(control.ask(
        client, bot_id=bot, user_id=USER, action={"kind": "screenshot"}, turn_id=f"turn-{bot}", **kwargs))
    while await client.xlen(stream) == before:
        await asyncio.sleep(0.005)
    event = json.loads((await client.xrevrange(stream, count=1))[0][1]["payload"])
    return waiter, event, await _reply(client, event, "claimed", bot=bot, computer=at)


async def _act(client, bot, at="desk", **kwargs):
    waiter, event, accepted = await _start(client, bot, at, **kwargs)
    if not accepted:
        return await _time_out(client, waiter)
    await _reply(client, event, "done", bot=bot, computer=at)
    return await waiter


@pytest.fixture(autouse=True)
def no_ended_turns():
    ENDED.clear()


def test_a_second_bot_is_refused_and_told_who_has_the_computer():
    async def scenario(client):
        assert (await _act(client, "vex"))["status"] == "done"
        for kwargs in ({}, {"computer": "desk"}, {"computer": "DESK"}):
            waiter, _, accepted = await _start(client, "byte", **kwargs)
            outcome = await _time_out(client, waiter)
            assert not accepted
            assert (outcome["status"], outcome["held_by"], outcome["computer"]) == ("busy", "vex", "desk")
        assert (await _act(client, "vex"))["status"] == "done"
    _run(scenario)


def test_two_bots_at_the_same_moment_only_one_gets_it():
    async def scenario(client):
        stream = "events:{}:" + USER
        bots = [f"bot{n}" for n in range(4)]
        waiters = [asyncio.create_task(control.ask(client, bot_id=b, user_id=USER, action={"kind": "screenshot"}))
                   for b in bots]
        events = []
        for b in bots:
            while not (rows := await client.xrange(stream.format(b))):
                await asyncio.sleep(0.005)
            events.append(json.loads(rows[0][1]["payload"]))
        accepted = await asyncio.gather(*(
            _reply(client, e, "claimed", bot=b, computer="desk") for b, e in zip(bots, events, strict=True)))
        assert sum(accepted) == 1
        outcomes = [o["status"] for o in await asyncio.gather(*(_time_out(client, w) for w in waiters))]
        assert sorted(outcomes) == ["busy", "busy", "busy", "unconfirmed"]
    _run(scenario)


def test_another_computer_is_unaffected_and_an_unnamed_request_finds_it():
    async def scenario(client):
        await _act(client, "vex", "desk")
        assert (await _act(client, "byte", "laptop", computer="laptop"))["status"] == "done"
        waiter, event, accepted = await _start(client, "nova", "desk")
        assert not accepted
        assert await _reply(client, event, "claimed", B, bot="nova", computer="tower")
        assert await _reply(client, event, "done", B, bot="nova", computer="tower")
        assert (await waiter)["computer"] == "tower"
    _run(scenario)


def test_each_action_renews_the_hold_and_it_runs_out_without_one():
    async def scenario(client):
        key = control.hold_key(USER, "desk")
        waiter, event, _ = await _start(client, "vex")
        since = json.loads(await client.get(key))["since"]
        await client.expire(key, 60)
        await _reply(client, event, "done", computer="desk")
        await waiter
        assert await client.ttl(key) > 100
        await client.expire(key, 60)
        await _start(client, "vex")
        assert await client.ttl(key) > 100
        assert json.loads(await client.get(key))["since"] == since
        assert (await _act(client, "byte"))["status"] == "busy"
        await client.pexpire(key, 1)
        await asyncio.sleep(0.01)
        assert (await _act(client, "byte"))["status"] == "done"
    _run(scenario)


def test_the_end_of_the_holders_turn_frees_the_computer():
    async def scenario(client):
        await _act(client, "vex")
        assert (await _act(client, "byte"))["status"] == "busy"
        ENDED.add("turn-vex")
        assert (await _act(client, "byte"))["status"] == "done"
        assert (await _act(client, "vex"))["held_by"] == "byte"
    _run(scenario)


@pytest.mark.parametrize("status,fields,free", [
    ("off", {}, True),
    ("refused", {"on": False}, True),
    ("refused", {"on": True}, False),
    ("refused", {}, False),
])
def test_stop_and_access_off_free_the_computer(status, fields, free):
    async def scenario(client):
        await _act(client, "vex")
        waiter, event, _ = await _start(client, "vex")
        await _reply(client, event, status, computer="desk", **fields)
        await _time_out(client, waiter)
        assert (await _act(client, "byte"))["status"] == ("done" if free else "busy")
    _run(scenario)


@pytest.mark.parametrize("status", ["off", "refused"])
def test_a_late_off_leaves_a_newer_bots_hold_alone(status):
    async def scenario(client):
        if status == "off":  # asked, not yet answered
            waiter = _ask(client)
            event = await _event(client)
        else:  # acting when the user stopped it
            waiter, event, _ = await _start(client, "vex")
            ENDED.add("turn-vex")
        # The user switches it on again and another bot takes it.
        assert (await _act(client, "byte"))["status"] == "done"
        assert await _reply(client, event, status, computer="desk", on=False)
        await _time_out(client, waiter)
        assert (await _act(client, "nova"))["held_by"] == "byte"
    _run(scenario)


def test_a_claim_still_being_checked_counts_as_later_than_a_request_asked_meanwhile(monkeypatch):
    async def scenario(client):
        await _act(client, "vex")
        late = {}

        async def slow_check(_turn_id):
            if not late:  # nova asks, and its companion sees "off", while byte's claim waits
                late["waiter"] = asyncio.create_task(control.ask(
                    client, bot_id="nova", user_id=USER, action={"kind": "screenshot"}))
                while not (rows := await client.xrange(f"events:nova:{USER}")):
                    await asyncio.sleep(0.005)
                late["event"] = json.loads(rows[0][1]["payload"])
            return True

        monkeypatch.setitem(globals(), "_turn_ended", slow_check)
        assert (await _act(client, "byte"))["status"] == "done"
        assert await _reply(client, late["event"], "off", bot="nova", computer="desk")
        await _time_out(client, late["waiter"])
        assert json.loads(await client.get(control.hold_key(USER, "desk")))["bot_id"] == "byte"
    _run(scenario)


def test_the_refusal_is_plain(monkeypatch):
    _tool(monkeypatch, {"status": "busy", "computer": "desk", "held_by": "nova", "since": time.time() - 185})
    [info] = asyncio.run(computer_tools.computer_use("vex", "screenshot"))
    assert "nova, is using that computer and started 3 minutes ago" in info["message"]
    assert "Try again later" in info["message"]


@pytest.mark.parametrize("row,ended", [
    (None, False), (SimpleNamespace(ended_at=None), False), (SimpleNamespace(ended_at=1), True),
])
def test_only_a_turn_known_to_be_over_counts_as_ended(monkeypatch, row, ended):
    from llm_bawt.service.routes import computer_control as route
    monkeypatch.setattr(route, "get_turn_log_store", lambda: SimpleNamespace(get_turn=lambda _id: row))
    assert asyncio.run(route._turn_ended("t")) is ended
