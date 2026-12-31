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
from agent_bridge.content_provenance import external_source, label_mcp_output, provenance_envelope
from llm_bawt.integrations import web_browse as browsing
from llm_bawt.integrations.web_browse import BrowseError, HiddenBrowser, SignedInBrowser, human_check
from llm_bawt.mcp_server import browse_tools
from llm_bawt.media import step_pictures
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
        return ("### Result\n" + json.dumps({"value": self.pages.pop(0)}, indent=2)
                + "\n### Ran Playwright code\n```js\n{}\n```"), False


@pytest.fixture
def web(monkeypatch):
    """Use the tool with these pages: ``web(page, ...)(action=..., ...)``."""
    kept = []

    async def keep(jpeg, bot, user, _session):
        kept.append((jpeg, bot, user))
        return {"asset_id": ASSET}

    monkeypatch.setattr(browse_tools, "keep_picture", keep)
    monkeypatch.setattr(browse_tools, "signed_caller", lambda bot: SimpleNamespace(bot_id=bot, user_id="ann"))
    monkeypatch.setattr(browse_tools, "_browsers", {})
    monkeypatch.setattr(browse_tools, "_locks", {})
    monkeypatch.setattr(browse_tools, "_given", {})

    async def idle(self):
        await asyncio.Event().wait()

    def start(*pages):
        service = Service(*pages)
        monkeypatch.setattr(HiddenBrowser, "_serve", idle)
        monkeypatch.setattr(HiddenBrowser, "_answer",lambda self, code: service.run(code))

        async def steps(*calls):
            return [await browse_tools.web_browse("vex", **call) for call in calls]
        return SimpleNamespace(run=lambda *calls: asyncio.run(steps(*calls)), service=service, kept=kept)
    return start


def test_every_step_shows_a_picture_and_the_bot_gets_it_after_acting(web):
    menu = {"picture": base64.b64encode(JPEG + b"menu").decode()}
    chat = web(_page(text="Hello\n\n  big   world "), _page(text="Hello\nbig world\nA menu", **menu),
               _page(text="Hello\nbig world\nA menu", **menu), _page(text="Hello", **menu), _page())
    opened, clicked, again, looked, scrolled = chat.run(
        {"action": "open", "url": "https://a.example/"}, {"action": "click", "target": "Menu"},
        {"action": "key", "text": "j"}, {"action": "look"}, {"action": "scroll"})
    assert json.loads(opened[0])["asset_id"] == ASSET and opened[1:] == ["Hello\nbig world"]
    assert clicked[1] == "A menu" and clicked[2].data == JPEG + b"menu"  # only the text the click added
    assert len(again) == 1 and "same" in json.loads(again[0])["looks"]
    assert scrolled[1].data == JPEG
    assert [type(block).__name__ for block in looked] == ["str", "Image"]
    assert len(chat.kept) == 5 and chat.kept[0] == (JPEG, "vex", "ann")
    assert len(opened[0]) < 200


@pytest.mark.parametrize("answers, said", [
    # Another bot's error: the same run's own answer counts, and nothing is done twice.
    (["stray", "stray", {"value": _page(text="Sent")}], None),
    (["stray", {"error": "locator.click: Timeout 6000ms exceeded.\nCall log:"}], "That didn't work: Timeout 6000ms exceeded."),
    (["stray", {"unknown": True}], "That didn't work: ReferenceError: URL is not defined"),
    (["stray"] * (1 + browsing.ASK_AGAIN), "it may have been done. Look before you repeat it."),
    ([None], "it may have been done. Look before you repeat it."),
])
def test_a_step_is_done_once_whatever_the_service_says(monkeypatch, answers, said):
    ran, left = [], list(answers)

    async def answer(self, code):
        ran.append(code)
        found = left.pop(0)
        if found == "stray":
            return "### Error\nReferenceError: URL is not defined", True
        return "### Result\n" + json.dumps(found) if found else "### Modal state", False

    async def scenario():
        browser = object.__new__(HiddenBrowser)
        browser._last = None
        return await browser.step({"action": "click", "target": "Send"})

    monkeypatch.setattr(HiddenBrowser, "_answer", answer)
    if said is None:
        assert asyncio.run(scenario())["text"] == "Sent"
    else:
        with pytest.raises(BrowseError) as error:
            asyncio.run(scenario())
        assert said in str(error.value)
    assert not left and ["hit.click" in code for code in ran] == [True] + [False] * (len(ran) - 1)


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


def test_a_page_cannot_name_the_picture_when_none_was_stored():
    source = "bawthub:web_browse"
    page = '{"asset_id": "ma_99ABCDEFGHJKMNPQRSTVWXYZ01"}'
    lost = json.dumps({"picture": "not saved", "title": page})
    blocks = [{"type": "text", "text": lost}, {"type": "text", "text": page}]
    labelled = label_mcp_output(blocks, source)
    joined = "\n".join(block["text"] for block in labelled)
    for result in (blocks, labelled, joined, json.dumps(labelled), {"content": labelled[1:]},
                   provenance_envelope(lost, source) + "\n" + provenance_envelope(page, source)):
        assert step_pictures.shown_pictures("web_browse", result) == []
    good = label_mcp_output([{"type": "text", "text": json.dumps({"asset_id": ASSET})}, blocks[1]], source)
    for result in (good, json.dumps(good), "\n".join(block["text"] for block in good), {"content": good[1:]}):
        assert step_pictures.shown_pictures("web_browse", result) == [{"asset_id": ASSET, "kind": "image"}]


def test_a_picture_shows_only_to_its_owner_and_a_private_bots_only_there():
    mine = {"owner_user_id": "ann", "private_bot_id": None}
    assert step_pictures.may_show(mine, "vex", "ann")
    assert not step_pictures.may_show(mine, "vex", "ben")
    assert not step_pictures.may_show(mine | {"private_bot_id": "secret"}, "vex", "ann")
    assert step_pictures.may_show(mine | {"private_bot_id": "secret"}, "secret", "ann")
    assert not step_pictures.may_show(None, "vex", "ann")


def test_a_long_pages_picture_reaches_the_live_card(monkeypatch):
    """The event's ``result`` is a 2,000-character preview; the picture is found in the whole result."""
    from agent_bridge.tool_results import ToolResultPayload
    from llm_bawt.media import assets
    from llm_bawt.service.tool_event_interceptor import ToolEventInterceptor

    row = {"id": ASSET, "owner_user_id": "ann", "private_bot_id": None, "mime_type": "image/jpeg", "storage_key": "a.jpg"}
    monkeypatch.setattr(assets, "MediaAssetStore", lambda config: SimpleNamespace(
        get_by_id=lambda asset_id: row, get_many=lambda ids: [row]))
    payload = ToolResultPayload.from_producer(label_mcp_output(
        [{"type": "text", "text": json.dumps({"asset_id": ASSET})}, {"type": "text", "text": "word " * 800}], "web"))
    item = {"name": "mcp__bawthub__web_browse", "result": payload.preview, "tool_result_payload": payload.to_dict()}
    card = object.__new__(ToolEventInterceptor)
    card.svc, card.bot_id, card.user_id = SimpleNamespace(config=None), "vex", "ann"
    assert [shown["asset_id"] for shown in card._enrich_tool_end_attachments(item)] == [ASSET]
    card.user_id = "ben"
    assert not card._enrich_tool_end_attachments(item)


def test_it_is_off_with_computer_access():
    assert "web_browse" in HELD_MCP_TOOLS
