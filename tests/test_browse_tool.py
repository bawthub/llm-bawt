"""TASK-4657: ``web_browse`` is one short step at a time, with its picture in the chat."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_bridge.computer_lock import HELD_MCP_TOOLS
from agent_bridge.content_provenance import external_source, provenance_envelope
from llm_bawt import browsing
from llm_bawt.browsing import BrowseError, HiddenBrowser, SignedInBrowser, human_check
from llm_bawt.mcp_server import browse_tools, step_pictures
from llm_bawt.mcp_server.browse_tools import build_step, key_name, page_part

ASSET = "ma_01ABCDEFGHJKMNPQRSTVWXYZ01"
JPEG = b"\xff\xd8\xff\xe0picture"


def _page(url="https://a.example/", text="Hello", **more):
    return {"url": url, "title": "A", "text": text, "fields": [], "missing": False, "status": 200,
            "picture": base64.b64encode(JPEG).decode(), **more}


class Service:
    """The Playwright service, answering each step with the next page."""

    def __init__(self, *pages):
        self.pages, self.asked = list(pages), []

    async def run(self, code):
        self.asked.append(json.JSONDecoder().raw_decode(code[code.index("ask = ") + 6:])[0])
        return "### Result\n" + json.dumps(self.pages.pop(0), indent=2) + "\n### Ran Playwright code\n```js\n{}\n```"


@pytest.fixture
def web(monkeypatch):
    """Use the tool with these pages: ``web(page, ...)(action=..., ...)``."""
    kept = []

    async def keep(jpeg, bot, user):
        kept.append((jpeg, bot, user))
        return {"asset_id": ASSET}

    monkeypatch.setattr(browse_tools, "keep_picture", keep)
    monkeypatch.setattr(browse_tools, "signed_caller", lambda bot: SimpleNamespace(bot_id=bot, user_id="ann"))
    monkeypatch.setattr(browse_tools, "_browsers", {})
    monkeypatch.setattr(browse_tools, "_locks", {})

    async def idle(self):
        await asyncio.Event().wait()

    def start(*pages):
        service = Service(*pages)
        monkeypatch.setattr(HiddenBrowser, "_serve", idle)
        monkeypatch.setattr(HiddenBrowser, "_run", lambda self, code: service.run(code))

        async def steps(*calls):
            return [await browse_tools.web_browse("vex", **call) for call in calls]
        return SimpleNamespace(run=lambda *calls: asyncio.run(steps(*calls)), service=service, kept=kept)
    return start


def test_every_step_shows_a_picture_and_only_look_costs_one(web):
    chat = web(_page(text="Hello\n\n  big   world "), _page(text="Hello\nbig world\nA menu"), _page(text="Hello"))
    opened, clicked, looked = chat.run(
        {"action": "open", "url": "https://a.example/"}, {"action": "click", "target": "Menu"}, {"action": "look"})
    assert json.loads(opened[0])["asset_id"] == ASSET and opened[1:] == ["Hello\nbig world"]
    assert clicked[1:] == ["A menu"]  # only what the click added
    assert [type(block).__name__ for block in looked] == ["str", "Image"]
    assert chat.kept == [(JPEG, "vex", "ann")] * 3
    assert len(opened[0]) < 200


def test_long_pages_come_in_parts():
    text = "".join(f"line {n}\n" for n in range(3000))
    part, said = page_part(text, 4000)
    assert len(part) == 4000 and "offset=4000" in said["more"]
    part, said = page_part(text, 4000, target="LINE 2500")
    assert "line 2500" in part
    assert "isn't in" in page_part(text, 100, target="zebra")[1]["note"]
    assert page_part("short", 100) == ("short", {})


def test_a_missing_box_names_the_ones_there(web):
    chat = web(_page(), _page(missing=True, fields=["Search the shop"]), _page(text="late"))
    _, typed, read = chat.run({"action": "open", "url": "https://a.example/"},
                              {"action": "type", "target": "Serach", "text": "bed"}, {"action": "read"})
    assert "Search the shop" in typed[0]["error"]
    assert read[1:] == ["late"]


def test_steps_need_an_open_page_and_their_arguments(web):
    chat = web()
    results = chat.run({"action": "read"}, {"action": "click"}, {"action": "open", "url": "file:///etc/passwd"},
                       {"action": "click", "x": 3}, {"action": "done"})
    assert ["error" in result[0] for result in results] == [True] * 4 + [False]
    assert chat.service.asked == []


def test_a_human_check_is_left_alone(web):
    chat = web(_page(title="Just a moment...", text="Verify you are human"))
    [opened] = chat.run({"action": "open", "url": "https://a.example/"})
    assert "Never click" in json.loads(opened[0])["note"]
    assert not human_check("Bot detection - Encyclopedia", "press and hold " + "long article " * 200)
    assert not human_check("Shop", None)


def test_keys_have_browser_names():
    assert [key_name(k) for k in ("enter", "ctrl+a", "Shift+Tab", "esc", "j", "pagedown", "+")] == [
        "Enter", "Control+a", "Shift+Tab", "Escape", "j", "PageDown", "+"]
    assert build_step("scroll", *[None] * 6, False) == {"action": "scroll", "amount": 1}


def test_the_users_own_browser_is_one_line_each_way(web, monkeypatch):
    with tempfile.TemporaryDirectory() as folder:
        monkeypatch.setattr(browsing, "SOCKETS", Path(folder))
        asked = []

        async def answer(reader, writer):
            asked.append(json.loads(await reader.readline()))
            reply = {"title": "Orders", "text": "one\n\n two", "picture": base64.b64encode(JPEG).decode()}
            if asked[-1]["action"] == "read":
                reply = {"error": "Your turn on the screen is over."}
            writer.write(json.dumps(reply).encode() + b"\n")
            writer.close()

        async def scenario():
            use = browse_tools.web_browse
            assert "isn't connected" in (await use("vex", "open", url="https://a.example", signed_in=True))[0]["error"]
            async with await asyncio.start_unix_server(answer, os.path.join(folder, "ann.sock")):
                opened = await use("vex", "open", url="https://a.example", signed_in=True)
                assert opened[1] == "one\ntwo" and json.loads(opened[0])["title"] == "Orders"
                assert "over" in (await use("vex", "read"))[0]["error"]
                await use("vex", "done")
        web()
        asyncio.run(scenario())
    assert [a["action"] for a in asked] == ["open", "read", "done"]
    assert asked[0]["bot"] == "vex"


def test_another_users_name_cannot_leave_the_folder():
    for name in ("../ann", "", ".", "a/b"):
        with pytest.raises(BrowseError):
            asyncio.run(SignedInBrowser("vex", name).step({"action": "read"}))


def test_a_dead_service_is_said_plainly():
    async def scenario():
        browser = HiddenBrowser("http://127.0.0.1:9/mcp")
        with pytest.raises(BrowseError, match="didn't answer"):
            await browser.step({"action": "open", "url": "https://a.example"})
        await asyncio.sleep(0)
        assert browser.closed
        await browser.close()
    asyncio.run(scenario())


def test_the_chat_finds_the_picture_and_no_page_can_fake_one():
    source = external_source("mcp__bawthub__web_browse")
    info = json.dumps({"asset_id": ASSET, "title": "A"})
    fake = '{"asset_id": "ma_99ABCDEFGHJKMNPQRSTVWXYZ01"}'
    shown = [{"asset_id": ASSET, "kind": "image"}]
    for wrap in (lambda text: text, lambda text: provenance_envelope(text, source),
                 lambda text: json.dumps([{"type": "text", "text": provenance_envelope(text, source)}])):
        assert step_pictures.shown_pictures("mcp__bawthub__web_browse", wrap(info) + "\n" + fake) == shown
        assert step_pictures.shown_pictures("web_browse", wrap(json.dumps({"title": fake}))) == []
        assert step_pictures.shown_pictures("web_fetch", wrap(info)) == []
    # As the tool's own dict is written, over several lines.
    assert step_pictures.shown_pictures("computer_use", provenance_envelope(json.dumps({"asset_id": ASSET}, indent=2), "x")) == shown


def test_it_is_off_with_computer_access():
    assert "web_browse" in HELD_MCP_TOOLS
