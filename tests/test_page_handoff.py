"""TASK-4620: the user answers a site's human check himself, on the page as his chat shows it."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import fakeredis
import fakeredis.aioredis
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from llm_bawt.approvals import page_handoff as relay
from llm_bawt.integrations import web_browse as browsing
from llm_bawt.integrations.web_browse import BrowseError, HiddenBrowser, SignedInBrowser
from llm_bawt.mcp_server import browse_tools, page_handoffs
from llm_bawt.mcp_server.page_handoffs import Progress
from llm_bawt.service.routes import page_handoffs as routes
from llm_bawt.service.user_requests import page_handoffs as over

CHECK = {"title": "Just a moment...", "url": "https://shop.example/", "text": "Verify you are human"}
SHOP = {"title": "Shop", "url": "https://shop.example/", "text": "Beds and lamps"}


class Page:
    """A browser whose check clears on a press in the middle of the page."""

    closed = False

    def __init__(self, page=CHECK):
        self.page, self.did, self.taken = page, [], None

    async def hand_over(self):
        return await self.live([])

    async def live(self, events):
        if self.closed:
            raise BrowseError("gone")
        self.did += events
        if any(did["type"] == "up" and did["x"] == 0.5 for did in events):
            self.page = SHOP
        return self.page | {"picture": self.page["title"].encode()}

    async def take_back(self, keep):
        self.taken = keep

    async def step(self, ask):
        return dict(self.page)

    async def close(self):
        self.closed = True


@pytest.fixture
def world(monkeypatch):
    """The tool process and the web process, on one Redis."""
    server = fakeredis.FakeServer()

    def connect(*_args, **_kwargs):
        return fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)

    seen = SimpleNamespace(cards=[], pushed=[], told=[], connect=connect)
    for module in (page_handoffs, routes):
        monkeypatch.setattr(module, "connect_async", connect)
        monkeypatch.setattr(module, "redis_url", lambda *_: "redis://test")
    monkeypatch.setattr(page_handoffs, "_waiting", {})
    monkeypatch.setattr(page_handoffs, "current_turn_id", lambda bot, user: "turn-1")
    monkeypatch.setattr(page_handoffs, "_about_turn", lambda turn: ("TASK-7", "reply-1"))
    for name in ("IDLE_LOOK", "WATCHED_LOOK", "SETTLED"):
        monkeypatch.setattr(page_handoffs, name, 0.02)
    monkeypatch.setattr("llm_bawt.task_chain.wakeup_staleness.fetch_task", lambda ref: seen.card)
    monkeypatch.setattr("llm_bawt.task_chain.checker.patch_card", lambda ref, fields: seen.card.update(fields))
    seen.card = {"status": "IN_PROGRESS", "checkLinks": []}

    async def push(bot, message, *, part):
        seen.pushed.append((bot, message, part))
        return "sent"

    monkeypatch.setattr(page_handoffs, "push_question", push)
    monkeypatch.setattr(over, "prompt_text", lambda key, bot: "[over]")
    monkeypatch.setattr(over, "send_system_notice", lambda store, bot, message, **kw: (
        seen.told.append((bot, message, kw["key"], kw["task_id"])), (None, False))[1])
    monkeypatch.setattr(over, "announcer", lambda dispatcher: lambda row, duplicate: None)
    return seen


def start(browser):
    return page_handoffs.start("vex", "ann", browser, "show the price of a bed")


async def watch(handoff_id, actor="ann"):
    return (await routes.live_page(handoff_id, actor)).body_iterator


async def shown(stream):
    """The next thing the window is told."""
    async for line in stream:
        if line.startswith("data: "):
            return json.loads(line[6:])


def act(handoff_id, actor, message):
    return routes._pass_on(handoff_id, actor, message)


def tap(x=0.5, y=0.5):
    return {"type": "input", "events": [{"type": kind, "x": x, "y": y, "t": 5} for kind in ("down", "up")]}


async def ended(browser):
    task = page_handoffs._waiting[browser].task
    await asyncio.wait_for(asyncio.shield(task), 5)


def test_a_tap_on_the_picture_clears_the_check_and_the_bot_carries_on(world):
    async def scenario():
        browser, client = Page(), world.connect()
        step = await start(browser)
        given = step["handoff"]
        assert (given["site"], given["why"]) == ("shop.example", "show the price of a bed")
        assert world.pushed[0][1:] == ("shop.example needs a human check to show the price of a bed. Tap to answer it.", "page-handoff")

        stream = await watch(given["id"])
        assert await shown(stream) == {"type": "state", "state": "waiting"}
        view = await shown(stream)
        assert base64.b64decode(view["picture"]) == b"Just a moment..." and not view["stuck"]
        while world.card["status"] != "NEEDS_USER":
            await asyncio.sleep(0.01)
        assert world.card["checkLinks"][0]["path"] == "/chat/vex?message=reply-1&part=page-handoff"

        task = page_handoffs._waiting[browser].task
        await act(given["id"], "ann", tap())
        while (told := await shown(stream))["type"] != "state":
            pass
        assert told["state"] == "cleared" and await shown(stream) is None
        await asyncio.wait_for(task, 5)
        assert [did["type"] for did in browser.did] == ["down", "up"]  # his, and nothing else
        assert browser.taken is True and not page_handoffs.is_waiting(browser)

        await over.sweep(client, SimpleNamespace(store=None))
        await over.sweep(client, SimpleNamespace(store=None))
        assert [(bot, task) for bot, _, _, task in world.told] == [("vex", "TASK-7")]
        assert json.loads(world.told[0][1].splitlines()[-1]) == {"site": "shop.example", "ended": "cleared"}
        assert world.card == {"status": "IN_PROGRESS", "checkLinks": []}
    asyncio.run(scenario())


def test_only_the_user_it_waits_for_and_only_until_it_is_over(world):
    async def refused(call):
        with pytest.raises(HTTPException) as error:
            await call
        return error.value.status_code

    async def scenario():
        browser, client = Page(), world.connect()
        given = (await start(browser))["handoff"]
        for unknown, actor in ((given["id"], "ben"), ("f" * 32, "ann"), ("../x", "ann")):
            assert await refused(watch(unknown, actor)) == 404
            assert await refused(act(unknown, actor, tap())) == 404
        assert browser.did == []

        await client.hset(relay.record_key(given["id"]), "until", int(time.time()) - 1)
        assert await refused(act(given["id"], "ann", tap())) == 410
        await client.hset(relay.record_key(given["id"]), "until", int(time.time()) + 60)
        task = page_handoffs._waiting[browser].task
        await act(given["id"], "ann", {"type": "end", "state": "cancelled"})
        await asyncio.wait_for(task, 5)
        assert await refused(act(given["id"], "ann", tap())) == 410
        assert browser.did == [] and browser.taken is False
        late = await watch(given["id"])  # a card opened afterwards says how it ended
        assert await shown(late) == {"type": "state", "state": "cancelled"} and await shown(late) is None
    asyncio.run(scenario())


def test_time_runs_out_and_a_lost_browser_ends_it(world, monkeypatch):
    async def scenario():
        client, dispatcher = world.connect(), SimpleNamespace(store=None)
        monkeypatch.setattr(relay, "WAIT_SECONDS", 0)
        browser = Page()
        await start(browser)
        if page_handoffs.is_waiting(browser):
            await ended(browser)
        assert browser.taken is False

        monkeypatch.setattr(relay, "WAIT_SECONDS", 60)
        browser = Page()
        await start(browser)
        browser.closed = True
        await ended(browser)
        await over.sweep(client, dispatcher)
        assert sorted(json.loads(told[1].splitlines()[-1])["ended"] for told in world.told) == ["expired", "lost"]

        await relay.create(client, "a" * 32, {  # its process died with the page
            "bot": "vex", "user": "ann", "task": "", "site": "s", "until": int(time.time()) + 60})
        with pytest.raises(HTTPException):
            await act("a" * 32, "ann", tap())
        await over.sweep(client, dispatcher)
        assert json.loads(world.told[-1][1].splitlines()[-1])["ended"] == "lost"
        assert not await client.smembers(relay.OPEN)
    asyncio.run(scenario())


def test_a_page_that_cant_be_read_for_a_moment_is_not_lost(world, monkeypatch):
    async def scenario():
        for patience, state in ((60, "cleared"), (0.1, "lost")):
            monkeypatch.setattr(page_handoffs, "GONE_AFTER", patience)
            browser, looks = Page(), []

            async def leaving(events):
                looks.append(events)
                if patience == 60 and len(looks) > 12:
                    return SHOP | {"picture": b"shop"}
                raise BrowseError("leaving")

            given = (await start(browser))["handoff"]
            browser.live = leaving
            await ended(browser)
            assert relay.state_of(await relay.read(world.connect(), given["id"])) == state
    asyncio.run(scenario())


def test_nothing_the_user_did_is_kept(world, caplog):
    async def scenario():
        browser, client = Page(), world.connect()
        given = (await start(browser))["handoff"]
        await act(given["id"], "ann", {"type": "input", "events": [{"type": "text", "text": "hunter2"}]})
        while not browser.did:
            await asyncio.sleep(0.01)
        for key in await client.keys("*"):
            kind = await client.type(key)
            held = await {"hash": client.hgetall, "set": client.smembers}[kind](key)
            assert "hunter2" not in str(held)
        await page_handoffs.cancel(browser)
    asyncio.run(scenario())
    assert "hunter2" not in caplog.text


def test_a_window_that_goes_away_mid_press_lets_go_of_the_button(world, monkeypatch):
    monkeypatch.setattr(page_handoffs, "WATCH_LASTS", 0.05)

    async def scenario():
        browser = Page()
        given = (await start(browser))["handoff"]
        await act(given["id"], "ann", {"type": "input", "events": [{"type": "down", "x": 0.1, "y": 0.2, "t": 5}]})
        while len(browser.did) < 2:
            await asyncio.sleep(0.01)
        assert browser.did[-1] == {"type": "up", "x": 0.1, "y": 0.2, "t": 5}
        await page_handoffs.cancel(browser)
        assert len(browser.did) == 2
    asyncio.run(scenario())


def test_the_bot_keeps_off_the_page_while_the_user_has_it(world, monkeypatch):
    browser = Page()
    monkeypatch.setattr(browse_tools, "signed_caller", lambda bot: SimpleNamespace(bot_id=bot, user_id="ann"))
    monkeypatch.setattr(browse_tools, "_browsers", {("vex", "ann"): browser})
    monkeypatch.setattr(browse_tools, "_locks", {})

    async def keep(*_args):
        return {"asset_id": "ma_1"}

    monkeypatch.setattr(browse_tools, "keep_picture", keep)
    monkeypatch.setattr(browse_tools, "as_jpeg", lambda raw: raw)

    async def scenario():
        async def use(action, **more):
            return (await browse_tools.web_browse("vex", action, **more))[0]
        assert "needs text" in (await browse_tools.web_browse("vex", "handoff"))[0]["error"]
        given = json.loads(await use("handoff", text="show the price\nof a bed."))
        assert list(given)[0] == "asset_id" and given["handoff"]["why"] == "show the price of a bed"
        for step in ({"action": "click", "x": 5, "y": 5}, {"action": "read"},
                     {"action": "open", "url": "https://a.example"}, {"action": "handoff", "text": "again"}):
            assert "until its check is over" in (await browse_tools.web_browse("vex", **step))[0]["error"]
        assert browser.did == []
        await use("done")
        assert browser.taken is False and browser.closed
    asyncio.run(scenario())


def test_when_a_check_counts_as_over():
    def run(first, *looks, there=None, acted=None):
        progress, state = Progress(first, 0), None
        for now, page in looks:
            if acted == now:
                progress.acted(now)
            if there is not None and now >= there:
                progress.acted_there(there)
            state = state or progress.look(page, now)
        return state, progress.stuck

    assert run(CHECK, (1, SHOP), (3, SHOP)) == (None, False)
    assert run(CHECK, (1, SHOP), (4, SHOP)) == ("cleared", False)
    assert run(CHECK, (1, SHOP | {"text": ""}), (9, SHOP | {"text": ""})) == (None, False)  # still loading
    assert run(CHECK, (1, SHOP), (3, CHECK), (5, SHOP), (7, SHOP)) == (None, False)  # it came back once
    assert run(CHECK, (5, CHECK), (30, CHECK), acted=5) == (None, True)  # the site didn't take it
    assert run(SHOP, (1, CHECK), (9, CHECK)) == (None, False)
    assert run(SHOP, (1, CHECK), (12, CHECK)) == ("cleared", False)  # a page not known as a check
    assert run(CHECK, (5, CHECK), (60, CHECK), there=5) == ("done", False)  # he left it as it is, at the computer
    assert run(CHECK, (5, SHOP), (9, SHOP), there=5) == (None, False)
    title = {"title": "Robot check"}  # the signed-in browser tells no text while he has it
    assert run(title, (1, {"title": "Orders"}), (5, {"title": "Orders"})) == ("cleared", False)


def test_the_chat_shows_the_part_with_the_check():
    def box(x, y, width, height):
        return {"x": x, "y": y, "width": width, "height": height}

    def pixels(*boxes):
        spot = browsing.check_spot(list(boxes))
        return spot and [round(spot[side] * size) for side, size in (("x", 480), ("y", 800), ("width", 480), ("height", 800))]

    assert pixels(box(90, 300, 300, 70)) == [70, 245, 340, 180]
    assert pixels(box(90, 300, 300, 40), box(90, 380, 300, 40)) == [70, 270, 340, 180]  # a box and a slider
    assert pixels(box(5, 5, 300, 70)) == [0, 0, 340, 180]  # never outside the page
    assert pixels(box(90, 300, 300, 70), box(410, 700, 256, 60)) == [70, 245, 340, 180]  # a badge mostly off it
    assert pixels(box(90, 300, 300, 70), box(40, 100, 400, 580)) is None  # its puzzle opened: needs the whole page
    assert pixels() is None


def test_the_part_shown_stays_while_the_site_moves_on():
    spot = {"x": 0.1}
    progress = Progress(CHECK | {"check": spot}, 0)
    for page in (SHOP | {"check": None}, CHECK | {"text": "", "check": None}):
        progress.look(page, 1)
        assert progress.check == spot
    progress.look(CHECK | {"check": None}, 2)
    assert progress.check is None


@pytest.mark.parametrize("given", [
    {"type": "down", "x": 1.0, "y": 0, "t": 5}, {"type": "down", "x": -0.1, "y": 0, "t": 5}, {"type": "down", "t": 5},
    {"type": "move", "x": 0.1, "y": 0.1}, {"type": "move", "x": 0.1, "y": 0.1, "t": -1},
    {"type": "down", "x": 0.1, "y": 0.1, "t": 5, "text": "a"}, {"type": "text", "text": "a\nb"}, {"type": "text", "text": ""},
    {"type": "key", "key": "Control+t"}, {"type": "key", "key": "F12"}, {"type": "wheel", "x": 0.1, "y": 0.1, "dy": 99},
    {"type": "script", "text": "x"}, {"type": "move", "x": float("nan"), "y": 0.1}])
def test_only_plain_input_passes(given):
    with pytest.raises(ValidationError):
        relay.Input.model_validate(given)


def test_no_bot_gets_in():
    app = FastAPI()
    app.include_router(routes.router)
    client, path = TestClient(app), f"/v1/admin/page-handoffs/{'a' * 32}"
    for headers in ({}, {"Authorization": "Bearer guess"}):
        assert client.get(f"{path}/live?actor=ann", headers=headers).status_code in (401, 503)
        for what in ("input", "end"):
            assert client.post(f"{path}/{what}", json={}, headers=headers).status_code in (401, 503)


def test_the_hidden_page_gets_the_users_input_and_its_size_back(monkeypatch):
    ran = []

    async def scenario():
        browser = object.__new__(HiddenBrowser)
        browser._last, browser._seen, browser._frame = ("x", "y"), {}, 0
        browser._read_at = browser._used_at = float("-inf")

        async def run(code):
            ran.append(code)
            if "hunter2" not in code:
                return '### Result\n{}', False
            if len(ran) > 1:
                return "### Error\nError: keyboard.type: hunter2", True
            seen = {"facts": CHECK | {"boxes": []}, "frame": 3, "picture": base64.b64encode(b"jpg").decode()}
            return "### Error\nError: SEEN " + json.dumps(seen) + "\n    at eval", True

        browser._answer = run
        assert (await browser.live([{"type": "text", "text": "hunter2"}]))["picture"] == b"jpg"
        with pytest.raises(BrowseError) as error:
            await browser.live([{"type": "text", "text": "hunter2"}])
        assert "hunter2" not in str(error.value)
        await browser.take_back(keep=True)
        assert '{"width": 1280, "height": 720}' in ran[-1] and browser._last is None
    asyncio.run(scenario())


def test_a_page_in_the_users_hand_shows_the_browsers_own_frames(monkeypatch):
    now, asked, answers = [100.0], [], []
    monkeypatch.setattr(browsing.time, "monotonic", lambda: now[0])
    move = [{"type": "move", "x": 0.5, "y": 0.5, "t": 5}]

    def answer(facts, picture, frame):
        answers.append({"facts": facts and facts | {"boxes": []}, "frame": frame,
                        "picture": picture and base64.b64encode(picture).decode()})

    async def scenario():
        browser = object.__new__(HiddenBrowser)
        browser._last, browser._seen, browser._frame = None, {}, 0
        browser._read_at = browser._used_at = float("-inf")

        async def run(code):
            ask = json.JSONDecoder().raw_decode(code[code.index('{"width": 480'):])[0]
            asked.append((ask["in_hand"], ask["read"], ask["frame"]))
            return "### Error\nError: SEEN " + json.dumps(answers.pop(0)), True

        browser._answer = run
        answer(CHECK, b"whole", 1)
        assert (await browser.live([]))["picture"] == b"whole"
        now[0] += 5
        answer(None, b"frame", 2)
        assert (await browser.live(move))["picture"] == b"frame"
        now[0] += 0.03
        answer(SHOP, None, 2)  # nothing new to see, but its words were read on the side
        look = await browser.live([])
        assert (look["picture"], look["title"]) == (b"frame", "Shop")
        now[0] += 0.03
        answer(None, b"next", 3)
        assert (await browser.live([]))["title"] == "Shop"
        now[0] += 2
        answer(CHECK, b"whole", 3)
        await browser.live([])
    asyncio.run(scenario())
    assert asked == [(False, True, 0), (True, True, 1), (True, True, 2), (True, False, 2), (False, True, 3)]


def test_the_users_own_browser_stays_on_one_connection(monkeypatch):
    lines = []

    async def answer(reader, writer):
        while line := await reader.readline():
            lines.append(json.loads(line))
            writer.write(json.dumps({"title": "Robot check", "touched": 0, "picture": ""}).encode() + b"\n")
            if "end" in lines[-1]:
                break
        writer.close()

    async def scenario():
        with tempfile.TemporaryDirectory() as folder:
            monkeypatch.setattr(browsing, "SOCKETS", Path(folder))
            async with await asyncio.start_unix_server(answer, os.path.join(folder, "ann.sock")):
                browser = SignedInBrowser("vex", "ann")
                await browser.step({"action": "open", "url": "https://shop.example/a"})
                first = await browser.hand_over()
                assert first["url"] == "https://shop.example/a"
                look = await browser.live([{"type": "key", "key": "Enter"}])
                assert look["touched"] == 0
                progress = Progress(first | {"title": "Shop"}, 0)  # a check with an ordinary title
                assert not any(progress.look(look | {"title": "Shop"}, now) for now in (1, 12, 60))
                await browser.take_back(keep=True)
                with pytest.raises(BrowseError):
                    await browser.live([])
    asyncio.run(scenario())
    assert [{k: v for k, v in line.items() if k not in ("bot", "task")} for line in lines] == [
        {"action": "open", "url": "https://shop.example/a"}, {"action": "handoff"},
        {"events": [{"type": "key", "key": "Enter"}]}, {"end": "keep"}]
