"""playground_read (TASK-3948): list the user's Playground and read one item's text."""
from __future__ import annotations

import asyncio
import io
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from PIL import Image

from llm_bawt.bot_access import BotAccessError
from llm_bawt.mcp_server import bot_access_identity, media_generation_tools, playground_tools
from llm_bawt.media.object_store import FsBlobBackend
from llm_bawt.playground import service as pg_service
from llm_bawt.playground.picture import PagePicture, PictureUnavailable
from llm_bawt.playground.readable import html_text
from llm_bawt.playground.service import Playground, Source, source_from_inline
from llm_bawt.playground.store import PlaygroundStore
from tests.sqlite_support import fast_sqlite_engine
from tests.store_tables import create_store_tables

USER = "user-1"
PUBLIC = frozenset({"scout", "vex", "chatty"})


@pytest.fixture
def pg(tmp_path, monkeypatch):
    playground = Playground(PlaygroundStore(create_store_tables(fast_sqlite_engine(tmp_path / "pg.db"))),
                            FsBlobBackend(tmp_path / "blobs"))
    monkeypatch.setattr(pg_service, "_instance", playground)
    monkeypatch.setattr(playground_tools.BotPolicyResolver, "resolve_sync",
                        lambda self, caller=None: SimpleNamespace(readable_bots=PUBLIC))
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda config: None)
    _as(monkeypatch, "chatty")
    return playground


def _as(monkeypatch, bot, user=USER):
    monkeypatch.setattr(bot_access_identity, "trusted_caller",
                        lambda: SimpleNamespace(bot_id=bot, user_id=user))


def _read(**kwargs):
    return asyncio.run(playground_tools.playground_read(**kwargs))


def _send(pg, title="Notes", content="hello", fmt="markdown", bot="scout", user=USER, note=None):
    return pg.send(user_id=user, bot_id=bot, title=title, note=note,
                   source=source_from_inline(content, fmt))


def _titles(result):
    return [item["title"] for item in result["items"]]


def test_lists_newest_first_and_searches_words_across_title_note_and_sender(pg):
    _send(pg, "Pricing page", note="Three plans")
    _send(pg, "Launch plan 100%", bot="vex")
    listed = _read()
    assert _titles(listed) == ["Launch plan 100%", "Pricing page"]
    item = listed["items"][1]
    assert item["sender_bot_id"] == "scout" and item["kind"] == "markdown"
    assert item["id"].startswith("pg_") and item["date"] and item["note"] == "Three plans"
    assert "text" not in item
    assert _titles(_read(query="SCOUT pricing")) == ["Pricing page"]
    assert _titles(_read(query="plans")) == ["Pricing page"]
    assert _titles(_read(query="100%")) == ["Launch plan 100%"]
    assert _titles(_read(query="_")) == []


def test_long_list_says_there_is_more(pg):
    for n in range(playground_tools.LIST_LIMIT + 1):
        _send(pg, f"Item {n}")
    result = _read()
    assert len(result["items"]) == playground_tools.LIST_LIMIT and "narrow" in result["notice"]


def test_another_users_and_removed_items_are_not_there(pg):
    other = _send(pg, "Theirs", user="user-2")
    trashed = _send(pg, "Trashed")
    pg.store.set_state(trashed["id"], USER, "trash")
    deleted = _send(pg, "Deleted")
    pg.expire(deleted["id"], USER)
    archived = _send(pg, "Archived")
    pg.store.set_state(archived["id"], USER, "archive")
    assert _titles(_read()) == ["Archived"]
    for row in (other, trashed, deleted, {"id": "pg_nope"}):
        assert _read(id=row["id"]) == {"error": "not_found"}


def test_private_bots_items_exist_only_for_that_bot(pg, monkeypatch):
    private = _send(pg, "Diary", bot="secretive")
    shared = _send(pg, "Shared")
    pg.revise(shared["id"], user_id=USER, bot_id="secretive", title="Shared", note=None,
              source=source_from_inline("private words", "text"))
    assert _read() == {"items": []} and _read(query="secretive") == {"items": []}
    assert _read(id=private["id"]) == {"error": "not_found"} == _read(id=shared["id"])
    _as(monkeypatch, "secretive")
    assert sorted(_titles(_read())) == ["Diary", "Shared"]
    assert _read(id=private["id"])["text"] == "hello"


def test_a_private_revisions_task_does_not_outlive_it(pg):
    row = _send(pg, "Shared")
    for bot, task in (("secretive", "TASK-1"), ("scout", None)):
        pg.revise(row["id"], user_id=USER, bot_id=bot, title="Shared", note=None,
                  source=source_from_inline("public again", "text"), task_id=task)
    assert pg.store.get(row["id"], USER)["task_id"] == "TASK-1"
    for item in (_read()["items"][0], _read(id=row["id"])):
        assert item["title"] == "Shared" and "TASK-1" not in str(item)


@pytest.mark.parametrize("remove", [
    lambda pg, item: pg.store.set_state(item, USER, "trash"),
    lambda pg, item: pg.expire(item, USER),
])
def test_an_item_removed_during_the_read_is_not_returned(pg, monkeypatch, remove):
    row = _send(pg)
    get = pg.store.get

    def removed_first(artifact_id, user_id):
        monkeypatch.setattr(pg.store, "get", get)
        remove(pg, artifact_id)
        return get(artifact_id, user_id)
    monkeypatch.setattr(pg.store, "get", removed_first)
    assert _read(id=row["id"]) == {"error": "not_found"}


def test_reading_changes_nothing(pg):
    row = _send(pg)
    before = pg.store.get(row["id"], USER)
    _read()
    assert _read(id=row["id"])["text"] == "hello"
    assert pg.store.get(row["id"], USER) == before and before["opened_at"] is None


def test_long_text_continues_at_next_offset(pg):
    content = "".join(f"line {n}\n" for n in range(2500))
    row = _send(pg, content=content, fmt="text")
    first = _read(id=row["id"])
    assert first["total_chars"] == len(content) and first["next_offset"] == playground_tools.READ_CHARS
    text, page = first["text"], first
    while "next_offset" in page:
        page = _read(id=row["id"], offset=page["next_offset"])
        text += page["text"]
    assert text == content
    assert _read(id=row["id"], offset=10 ** 9)["text"] == ""


def test_stored_html_file_reads_as_page_text(pg, monkeypatch):
    markup = "<h1>Caf\u00e9</h1><script>var secret = 1</script><p>Opens at 7</p>".encode()
    row = pg.send(user_id=USER, bot_id="scout", title="Page", note=None,
                  source=Source(kind="html", mime="text/html", filename="a.html", data=markup))
    result = _read(id=row["id"])
    assert result["text"] == "Caf\u00e9\nOpens at 7" and "scripts" in result["notice"]
    monkeypatch.setattr(playground_tools, "MAX_READ_BYTES", 14)
    result = _read(id=row["id"])
    assert result["text"] == "Caf\u00e9" and "first part" in result["notice"]


def _picture(pg, data=None, bot="scout", mime="image/png"):
    if data is None:
        buffer = io.BytesIO()
        Image.new("RGB", (3000, 1500), "red").save(buffer, "PNG")
        data = buffer.getvalue()
    return pg.send(user_id=USER, bot_id=bot, title="Chart", note=None,
                   source=Source(kind="image", mime=mime, filename="a", data=data))


def test_a_picture_comes_back_as_an_image_and_stays_unread(pg):
    row = _picture(pg)
    before = pg.store.get(row["id"], USER)
    image, details = _read(id=row["id"])
    assert image.to_image_content().mime_type == "image/webp"
    assert Image.open(io.BytesIO(image.data)).size == (1568, 784)
    assert details["title"] == "Chart" and details["revision"] == 1
    assert pg.store.get(row["id"], USER) == before


def _drawn(monkeypatch, height=2500, missing=0):
    asked = []

    async def draw_page(kind, text, read_upload, *, width):
        asked.append((kind, text, width))
        buffer = io.BytesIO()
        Image.new("RGB", (width, height), "red").save(buffer, "PNG")
        return PagePicture(buffer.getvalue(), missing)
    monkeypatch.setattr(playground_tools, "draw_page", draw_page)
    return asked


def test_a_page_shows_its_top_unless_a_part_is_asked_for(pg, monkeypatch):
    _drawn(monkeypatch, height=12000)
    row = _send(pg)
    _, details = _read(id=row["id"], picture=True)
    assert details["parts"].startswith("1 of ") and details["next_part"] == 2


def _pictures(pg):
    return sorted((pg.backend.root / "playground").glob("*.r*"))


def test_a_drawn_page_is_saved_until_it_is_revised_or_deleted(pg, monkeypatch):
    asked = _drawn(monkeypatch, missing=2)
    row = _send(pg)
    first, again = (_read(id=row["id"], picture=True) for _ in range(2))
    assert len(asked) == 1 and first[0].data == again[0].data and first[-1] == again[-1]
    _read(id=row["id"], picture=True, width=390)
    assert len(asked) == 2 and len(_pictures(pg)) == 2

    pg.revise(row["id"], user_id=USER, bot_id="scout", title="Notes", note=None,
              source=source_from_inline("changed", "markdown"))
    _read(id=row["id"], picture=True)
    assert asked[-1] == ("markdown", "changed", 1280) and len(_pictures(pg)) == 3
    later = datetime.now(timezone.utc) + timedelta(minutes=11)
    assert len(pg.store.retired_before(later)) == 2  # the replaced revision's
    pg.expire(row["id"], USER)
    assert len(pg.store.retired_before(later)) == 3


def test_a_picture_finished_after_a_revision_or_deletion_is_not_saved(pg):
    row = _send(pg)
    pg.revise(row["id"], user_id=USER, bot_id="scout", title="Notes", note=None,
              source=source_from_inline("changed", "markdown"))
    pg.save_picture(row, "look", b"old", 0)
    current = pg.store.get(row["id"], USER)
    pg.expire(row["id"], USER)
    pg.save_picture(current, "look", b"old", 0)
    assert not _pictures(pg) and pg.picture(row, "look") is None


def test_a_saved_picture_whose_file_is_gone_is_drawn_again(pg, monkeypatch):
    asked = _drawn(monkeypatch)
    row = _send(pg)
    _read(id=row["id"], picture=True)
    _pictures(pg)[0].unlink()
    _read(id=row["id"], picture=True)
    assert len(asked) == 2 and len(_pictures(pg)) == 1


def test_a_picture_is_shared_only_between_readers_who_may_see_the_same_uploads(pg, monkeypatch):
    asked, allowed = _drawn(monkeypatch), {"ma_01MAZSYD50H4EER6ZQN47QDXN6"}
    monkeypatch.setattr(playground_tools, "_may_show", lambda owners, asset_id: asset_id in allowed)
    row = _send(pg, content="![](/api/chat/uploads/ma_01MAZSYD50H4EER6ZQN47QDXN6)")
    _read(id=row["id"], picture=True)
    allowed.clear()
    _read(id=row["id"], picture=True)
    _read(id=row["id"], picture=True)
    assert len(asked) == 2


def test_sending_a_page_draws_it_and_a_read_meanwhile_waits_for_that_drawing(pg, monkeypatch):
    asked = _drawn(monkeypatch)
    draw, started, go = playground_tools.draw_page, asyncio.Event(), asyncio.Event()

    async def slow(*args, **kwargs):
        started.set()
        await go.wait()
        return await draw(*args, **kwargs)
    monkeypatch.setattr(playground_tools, "draw_page", slow)
    monkeypatch.setattr(playground_tools, "_bell", lambda row: asyncio.sleep(0))
    monkeypatch.setattr(playground_tools, "current_private_session", lambda: None)
    monkeypatch.setattr(playground_tools, "_task", lambda *args, **kwargs: asyncio.sleep(0, (None, None)))

    async def run():
        sent = await playground_tools.playground_send(bot_id="chatty", title="Page", content="hi", format="text")
        await asyncio.wait_for(started.wait(), 5)
        read = asyncio.create_task(playground_tools.playground_read(id=sent["id"], picture=True))
        await asyncio.sleep(0.05)
        go.set()
        return await read
    image, _ = asyncio.run(run())
    assert image.data and asked == [("text", "hi", 1280)]


def test_a_page_is_shown_as_it_looks_in_parts_and_stays_unread(pg, monkeypatch):
    asked = _drawn(monkeypatch, height=12000, missing=2)
    row = _send(pg, content="<h1>Hi</h1>", fmt="html")
    before = pg.store.get(row["id"], USER)
    *pictures, details = _read(id=row["id"], picture=True, part=1)
    assert asked == [("html", "<h1>Hi</h1>", 1280)]
    assert len(pictures) == playground_tools.READ_PARTS and details["next_part"] == 9
    assert details["parts"].startswith("1-8 of ") and "2 picture(s)" in details["notice"]
    *_, rest = _read(id=row["id"], picture=True, part=9)
    assert rest["parts"].startswith("9-") and "next_part" not in rest
    assert pg.store.get(row["id"], USER) == before


def test_a_short_page_is_one_picture_at_the_asked_width(pg, monkeypatch):
    asked = _drawn(monkeypatch, height=600)
    image, details = _read(id=_send(pg)["id"], picture=True, width=390)
    assert asked[0][2] == 390 and "parts" not in details


@pytest.mark.parametrize("owner, maker, shown", [
    (USER, None, True), (None, None, True), ("user-2", None, False), (USER, "secretive", False), (USER, "chatty", True),
    ("vex", None, True), ("chatty", None, True), ("secretive", None, False)])  # a bot's upload is saved as its own
def test_a_page_shows_only_uploads_its_reader_may_see(pg, monkeypatch, owner, maker, shown):
    _as(monkeypatch, "chatty")
    got = []

    async def draw_page(kind, text, read_upload, *, width):
        got.append(read_upload("ma_0123456789", "thumb"))
        raise PictureUnavailable("Not drawn.")
    monkeypatch.setattr(playground_tools, "draw_page", draw_page)
    monkeypatch.setattr(media_generation_tools, "trusted_caller", lambda: SimpleNamespace(bot_id="chatty", user_id=USER))
    store = SimpleNamespace(stat=lambda _id: SimpleNamespace(owner_user_id=owner, private_bot_id=maker),
                            read_variant=lambda _id, variant: (variant.encode(), "image/webp"))
    monkeypatch.setattr(playground_tools, "get_media_store", lambda: store)
    _read(id=_send(pg)["id"], picture=True)
    assert got == [(b"thumb", "image/webp") if shown else None]


def test_a_page_that_cannot_be_drawn_says_so(pg, monkeypatch):
    async def fail(*args, **kw):
        raise PictureUnavailable("No browser.")
    monkeypatch.setattr(playground_tools, "draw_page", fail)
    result = _read(id=_send(pg)["id"], picture=True)
    assert result["error"] == "no_picture" and "No browser." in result["notice"]


def test_a_private_bots_page_is_never_drawn(pg, monkeypatch):
    asked = _drawn(monkeypatch)
    assert _read(id=_send(pg, bot="secretive")["id"], picture=True) == {"error": "not_found"} and not asked


def test_a_private_bots_picture_stays_hidden(pg):
    assert _read(id=_picture(pg, bot="secretive")["id"]) == {"error": "not_found"}


def test_a_picture_that_cannot_be_shown_says_so(pg, monkeypatch):
    assert "can't be shown" in _read(id=_picture(pg, b"<svg/>", mime="image/svg+xml")["id"])["notice"]
    monkeypatch.setattr(playground_tools, "MAX_READ_BYTES", 5)
    assert "too large" in _read(id=_picture(pg)["id"])["notice"]


@pytest.mark.parametrize("kind,mime", [("video", "video/mp4"), ("pdf", "application/pdf"),
                                       ("file", "application/zip")])
def test_other_kinds_return_title_and_note(pg, kind, mime):
    row = pg.send(user_id=USER, bot_id="scout", title="Chart", note="Sales by month",
                  source=Source(kind=kind, mime=mime, filename="a", data=b"\x89bytes"))
    result = _read(id=row["id"])
    assert result["title"] == "Chart" and result["note"] == "Sales by month"
    assert "text" not in result and "only its title" in result["notice"]


def test_unverified_caller_reads_nothing(pg, monkeypatch):
    _send(pg)
    monkeypatch.setattr(bot_access_identity, "trusted_caller", lambda: None)
    assert _read() == {"error": "caller_unverified"}

    def refuse():
        raise BotAccessError("caller_unavailable")
    monkeypatch.setattr(bot_access_identity, "trusted_caller", refuse)
    assert _read() == {"error": "caller_unverified"}


def test_html_text_keeps_words_and_drops_code():
    text, scripts = html_text(
        "<head><title>T</title><style>p{color:red}</style></head><body><h1>A &amp; B</h1>"
        "<p>One\n   <b>two</b></p><ul><li>x</li><li>y</li></ul>"
        "<table><tr><th>Plan</th><th>Cost</th></tr><tr><td>Pro</td><td>$5</td></tr></table>"
        "<div hidden>Tab two</div><img src='a' alt='A chart'><template><p>no</p></template>"
        "<pre>if x:\n    go()</pre><svg><circle/><text>Label</text></svg>")
    assert text.split("\n") == ["A & B", "One two", "- x", "- y", "Plan | Cost", "Pro | $5",
                                "Tab two", "[image: A chart]", "if x:", "    go()", "Label"]
    assert scripts is False


def test_side_by_side_links_stay_separate_words():
    nav = "<nav><a>Context</a><a>Local models</a><span><b>New</b></span><i>2</i></nav>"
    assert html_text(nav)[0] == "Context Local models New 2"
    assert html_text("<p>un<b>real</b>istic</p>")[0] == "unrealistic"
    assert html_text("<pre><i>go</i><i>()</i></pre>")[0] == "go()"


def test_reading_says_who_approved_which_revision(pg):
    """TASK-4946: a builder sees the yes is there without asking again."""
    row = _send(pg)
    assert "approvals" not in _read(id=row["id"])
    pg.store.approve(row["id"], USER, 1)
    for n, by in ((2, "scout"), (3, "user")):
        pg.revise(row["id"], user_id=USER, bot_id="scout", title="Notes", note=None,
                  source=source_from_inline(f"v{n}", "markdown"))
        pg.store.approve(row["id"], USER, n, by=by)
    for item in (_read(id=row["id"]), _read()["items"][0]):
        assert [(a["revision"], a["approved_by"]) for a in item["approvals"]] == [
            (1, "not recorded"), (2, "scout"), (3, "user")]
