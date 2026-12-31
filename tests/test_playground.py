"""Playground artifacts (TASK-2190): own blobs, one-time open, expiry, routes, tool."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import update

from llm_bawt.bot_access import BotAccessError
from llm_bawt.media.object_store import BlobBackendUnavailable, FsBlobBackend
from llm_bawt.mcp_server import playground_tools
from llm_bawt.playground import bell as pg_bell
from llm_bawt.playground import service as pg_service
from llm_bawt.playground.mockup_css import own_css_warning
from llm_bawt.playground.service import (
    Playground,
    PlaygroundError,
    Source,
    kind_for_mime,
    source_from_asset,
    source_from_inline,
)
from llm_bawt.playground.store import OpenRefused, PlaygroundStore, artifacts, public_view
from llm_bawt.service.routes import playground as routes
from tests.sqlite_support import fast_sqlite_engine
from tests.store_tables import create_store_tables

USER = "user-1"
PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 64


@pytest.fixture(autouse=True)
def bell(monkeypatch):
    """BawtHub's side of removing bell entries: what it was asked, and the status it answers."""
    seen = SimpleNamespace(removed=[], status=200)

    def answer(request):
        if seen.status == 200:
            body = json.loads(request.content)
            seen.removed.append((body["userId"], sorted(body["artifactIds"])))
        return httpx.Response(seen.status, json={})

    monkeypatch.setattr(pg_bell, "remove_http", lambda: httpx.Client(
        base_url="http://bell.test", transport=httpx.MockTransport(answer)))
    return seen


@pytest.fixture
def pg(tmp_path):
    store = PlaygroundStore(create_store_tables(fast_sqlite_engine(tmp_path / "pg.db")))
    return Playground(store, FsBlobBackend(tmp_path / "blobs"))


def _send_png(pg, user=USER, bot="vex", title="A picture"):
    return pg.send(user_id=user, bot_id=bot, title=title, note=None,
                   source=Source(kind="image", mime="image/png", filename="a.png", data=PNG))


def _blob_path(pg, row):
    return pg.backend.root / row["blob_key"]


def test_send_writes_its_own_blob_and_lists_metadata_only(pg):
    row = _send_png(pg)
    assert row["id"].startswith("pg_") and row["blob_key"] == f"playground/{row['id']}"
    assert _blob_path(pg, row).read_bytes() == PNG
    [item] = [public_view(r) for r in pg.store.list(USER)]
    assert item["status"] == "unopened" and item["size_bytes"] == len(PNG)
    assert "blob_key" not in item and "inline_content" not in item
    assert pg.store.list("someone-else") == []


def test_open_marks_read_and_keeps_the_artifact_for_reopening(pg):
    """TASK-2195: opening never deletes; it can be reopened any number of times."""
    row = _send_png(pg)
    path = _blob_path(pg, row)
    opened, token = pg.open(row["id"], USER)
    first_read = opened["opened_at"]
    assert first_read is not None and public_view(opened)["status"] == "opened"
    assert pg.read(pg.store.viewable(row["id"], USER, token), None).data == PNG
    assert pg.store.viewable(row["id"], USER, "wrong") is None

    again, token2 = pg.open(row["id"], USER)
    assert again["opened_at"] == first_read and path.exists()
    assert pg.store.viewable(row["id"], USER, token2) is not None
    # TASK-4731: a second window opening it must not blank the first.
    assert pg.store.viewable(row["id"], USER, token) is not None


def test_mailbox_actions_move_between_views(pg):
    row = _send_png(pg)
    def ids(view):
        return [r["id"] for r in pg.store.list(USER, view=view)]

    assert ids(None) == ids("inbox") == [row["id"]] and ids("archive") == ids("trash") == []

    pg.store.set_state(row["id"], USER, "read")
    assert public_view(pg.store.get(row["id"], USER))["status"] == "opened"
    pg.store.set_state(row["id"], USER, "unread")
    assert pg.store.list(USER, status="unopened")[0]["id"] == row["id"]

    view = public_view(pg.store.set_state(row["id"], USER, "archive"))
    assert view["folder"] == "archive" and ids("inbox") == [] and ids("archive") == [row["id"]]
    pg.store.set_state(row["id"], USER, "unarchive")
    assert ids("inbox") == [row["id"]]

    view = public_view(pg.store.set_state(row["id"], USER, "trash"))
    assert view["folder"] == "trash" and ids("inbox") == [] and ids("trash") == [row["id"]]
    assert _blob_path(pg, row).exists()
    pg.store.set_state(row["id"], USER, "restore")
    assert ids("inbox") == [row["id"]] and ids("all") == [row["id"]]
    assert pg.store.set_state(row["id"], "intruder", "trash") is None


def test_search_matches_title_note_and_sender_literally(pg):
    a = pg.send(user_id=USER, bot_id="nyx", title="Sunset photo", note="from the deck",
                source=source_from_inline("x", "text"))
    b = pg.send(user_id=USER, bot_id="vex", title="100% done", note=None,
                source=source_from_inline("x", "text"))
    def find(q):
        return {r["id"] for r in pg.store.list(USER, query=q)}

    assert find("SUNSET") == {a["id"]} and find("deck") == {a["id"]}
    assert find("vex") == {b["id"]} and find("100%") == {b["id"]} and find("%") == {b["id"]}
    assert find("nothing") == set()


def test_open_is_scoped_to_the_user(pg):
    row = _send_png(pg)
    with pytest.raises(OpenRefused) as refused:
        pg.open(row["id"], "intruder")
    assert refused.value.code == "not_found"
    assert pg.expire(row["id"], "intruder") is None
    assert _blob_path(pg, row).exists()


def test_delete_forever_clears_content_and_keeps_a_tombstone(pg):
    row = pg.send(user_id=USER, bot_id="vex", title="Page", note="hi",
                  source=source_from_inline("<h1>hi</h1>", "html"))
    png = _send_png(pg)
    _, token = pg.open(row["id"], USER)
    pg.expire(row["id"], USER)
    pg.expire(png["id"], USER)
    stored = pg.store.get(row["id"], USER)
    assert stored["inline_content"] is None and stored["view_token_hash"] is None
    assert pg.store.viewable(row["id"], USER, token) is None
    assert not _blob_path(pg, png).exists()
    assert public_view(stored)["folder"] == "deleted"
    with pytest.raises(OpenRefused) as refused:
        pg.open(row["id"], USER)
    assert refused.value.code == "expired"
    assert pg.store.set_state(row["id"], USER, "restore")["expired_at"] is not None


def test_sweep_purges_only_old_trash(pg):
    old, recent, read = _send_png(pg), _send_png(pg), _send_png(pg)
    pg.store.set_state(old["id"], USER, "trash")
    pg.store.set_state(recent["id"], USER, "trash")
    pg.open(read["id"], USER)
    with pg.store.engine.begin() as conn:
        conn.execute(update(artifacts).where(artifacts.c.id.in_([old["id"], read["id"]])).values(
            trashed_at=None, opened_at=datetime.now(timezone.utc) - timedelta(days=90)))
        conn.execute(update(artifacts).where(artifacts.c.id == old["id"]).values(
            trashed_at=datetime.now(timezone.utc) - timedelta(days=31)))
    assert pg.sweep(30) == {"purged": 1, "blobs_deleted": 0, "retired_blobs_deleted": 0,
                            "blob_delete_failures": 0}
    assert not _blob_path(pg, old).exists()
    assert _blob_path(pg, recent).exists() and _blob_path(pg, read).exists()
    assert pg.store.get(read["id"], USER)["expired_at"] is None


def test_trashing_removes_the_bell_entry_once(client, pg, bell):
    a, b, kept = (_send_png(pg)["id"] for _ in range(3))

    def act(action):
        return client.post(f"/v1/playground/{a}/state", json={"action": action})

    assert act("read").status_code == 200 and bell.removed == []
    assert act("trash").status_code == 200
    assert bell.removed == [(USER, [a])]
    act("restore")
    client.post("/v1/playground/batch", json={"view": "inbox", "action": "trash", "ids": [a, b]})
    assert bell.removed[1:] == [(USER, [b])], "a restored item has no entry to remove again"
    assert pg.store.get(kept, USER)["trashed_at"] is None


def test_sweep_removes_entries_a_failed_call_left(client, pg, bell):
    mine, theirs = _send_png(pg)["id"], _send_png(pg, user="other")["id"]
    pg.store.set_state(theirs, "other", "trash")
    assert pg.store.mark_expired(theirs)[1]
    bell.status = 503
    assert client.post(f"/v1/playground/{mine}/state", json={"action": "trash"}).status_code == 200
    pg.sweep(30)
    assert bell.removed == []
    bell.status = 200
    pg.sweep(30)
    assert sorted(bell.removed) == sorted([(USER, [mine]), ("other", [theirs])])
    pg.sweep(30)
    assert len(bell.removed) == 2, "an entry already removed is not asked about again"


def test_failed_blob_delete_is_retried_by_the_sweep(pg, monkeypatch):
    row = _send_png(pg)
    real_delete = pg.backend.delete

    def down(key):
        raise BlobBackendUnavailable("down")

    monkeypatch.setattr(pg.backend, "delete", down)
    pg.expire(row["id"], USER)
    assert pg.store.get(row["id"], USER)["blob_key"] == row["blob_key"]
    monkeypatch.setattr(pg.backend, "delete", real_delete)
    assert pg.sweep(30)["blobs_deleted"] == 1
    assert pg.store.get(row["id"], USER)["blob_key"] is None
    assert not _blob_path(pg, row).exists()


def test_failed_insert_removes_the_new_blob(pg, monkeypatch):
    def boom(row):
        raise RuntimeError("db down")

    monkeypatch.setattr(pg.store, "insert", boom)
    with pytest.raises(RuntimeError):
        _send_png(pg)
    assert not list((pg.backend.root / "playground").glob("*"))


class FakeMediaStore:
    def __init__(self, data, mime, filename=None):
        self.data, self.mime, self.filename = data, mime, filename
        self.reads = 0

    def stat(self, asset_id):
        if asset_id != "ma_1":
            return None
        return SimpleNamespace(size_bytes=len(self.data), filename=self.filename)

    def read_variant(self, asset_id, variant):
        assert variant == "original"
        self.reads += 1
        return self.data, self.mime


def test_asset_source_copies_bytes_and_leaves_the_source_alone(pg):
    media = FakeMediaStore(b"RIFFwav", "audio/wav", "clip.wav")
    source = source_from_asset(media, "ma_1", max_bytes=1000)
    row = pg.send(user_id=USER, bot_id="vex", title="Clip", note=None, source=source)
    assert row["kind"] == "audio" and row["filename"] == "clip.wav"
    pg.expire(row["id"], USER)
    assert media.data == b"RIFFwav"  # nothing on the source side is touched
    with pytest.raises(PlaygroundError):
        source_from_asset(media, "ma_missing", max_bytes=1000)
    with pytest.raises(PlaygroundError):
        source_from_asset(media, "ma_1", max_bytes=3)


@pytest.mark.parametrize("mime,kind", [
    ("image/webp", "image"), ("video/mp4", "video"), ("audio/mpeg", "audio"),
    ("application/pdf", "pdf"), ("text/html; charset=utf-8", "html"),
    ("text/markdown", "markdown"), ("text/x-python", "text"),
    ("application/zip", "file"),
])
def test_kind_for_mime(mime, kind):
    assert kind_for_mime(mime) == kind


def test_inline_validation():
    with pytest.raises(PlaygroundError):
        source_from_inline("x", "pdf")
    with pytest.raises(PlaygroundError):
        source_from_inline("   ", "text")
    with pytest.raises(PlaygroundError):
        source_from_inline("x" * (pg_service.MAX_INLINE_BYTES + 1), "text")


# -- REST -------------------------------------------------------------------


@pytest.fixture
def client(pg, monkeypatch):
    monkeypatch.setattr(routes, "_playground", lambda: pg)
    monkeypatch.setattr(routes, "_resolve_user", lambda user: user or USER)
    monkeypatch.setattr(routes, "trash_days", lambda config: 30)
    monkeypatch.setattr(routes, "get_service", lambda: SimpleNamespace(config=None))
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app)


def test_batch_snapshot_and_rollback(client, pg):
    rows = [_send_png(pg, bot="sample", title="Sunset") for _ in range(3)]
    ids = [r["id"] for r in rows]
    foreign = _send_png(pg, user="other", bot="sample", title="Sunset")
    _send_png(pg, bot="sample", title="Moon")
    _send_png(pg, bot="second", title="Sunset")
    listed = client.get("/v1/playground?selection=true&limit=2&q=sun&bot=sample").json()
    assert len(listed["items"]) == 2 and listed["unread"] == 3
    assert set(listed["matching_ids"]) == set(ids)

    def batch(view, action, keys=ids):
        return client.post("/v1/playground/batch", json={"view": view, "action": action, "ids": keys})

    assert batch("inbox", "archive", ids + [foreign["id"]]).status_code == 409
    assert batch("inbox", "delete").status_code == 400
    assert batch("inbox", "read").json() == {"count": 3}
    assert batch("inbox", "archive").status_code == 200
    assert batch("archive", "trash").status_code == 200
    paths = [_blob_path(pg, row) for row in rows]
    assert batch("trash", "restore", ids[:1]).status_code == 200
    assert batch("trash", "delete").status_code == 409
    assert all(p.exists() for p in paths)
    assert batch("trash", "delete", ids[1:]).json() == {"count": 2}
    assert [p.exists() for p in paths] == [True, False, False]


def test_rest_open_read_close_flow(client, pg):
    row = _send_png(pg)
    listed = client.get("/v1/playground").json()
    assert [i["id"] for i in listed["items"]] == [row["id"]] and listed["senders"] == ["vex"]
    assert listed["trash_days"] == 30

    opened = client.post(f"/v1/playground/{row['id']}/open").json()
    content = client.get(opened["content_path"])
    assert content.status_code == 200 and content.content == PNG
    assert content.headers["content-type"] == "image/png"
    assert content.headers["content-security-policy"] == "sandbox"
    assert content.headers["cache-control"] == "no-store"
    ranged = client.get(opened["content_path"], headers={"Range": "bytes=0-3"})
    assert ranged.status_code == 206 and ranged.content == PNG[:4]
    assert client.get(f"/v1/playground/{row['id']}/content?token=nope").status_code == 403

    closed = client.post(f"/v1/playground/{row['id']}/close").json()
    assert closed["status"] == "opened" and closed["folder"] == "inbox"
    reopened = client.post(f"/v1/playground/{row['id']}/open").json()
    assert client.get(reopened["content_path"]).content == PNG


def test_rest_mailbox_search_and_delete_forever(client, pg):
    row = _send_png(pg, title="Sunset")
    def state(action):
        return client.post(f"/v1/playground/{row['id']}/state", json={"action": action})

    assert state("bogus").status_code == 422
    assert client.post(f"/v1/playground/{row['id']}/delete").status_code == 409
    assert state("archive").json()["folder"] == "archive"
    assert client.get("/v1/playground").json()["items"] == []
    assert [i["id"] for i in client.get("/v1/playground?view=archive").json()["items"]] == [row["id"]]
    assert [i["id"] for i in client.get("/v1/playground?view=all&q=suns").json()["items"]] == [row["id"]]
    assert client.get("/v1/playground?view=all&q=nope").json()["items"] == []
    assert state("trash").json()["folder"] == "trash"
    deleted = client.post(f"/v1/playground/{row['id']}/delete").json()
    assert deleted["status"] == "expired" and deleted["folder"] == "deleted"
    assert not _blob_path(pg, row).exists()
    assert client.post(f"/v1/playground/{row['id']}/open").status_code == 410
    assert client.get(f"/v1/playground/{row['id']}/preview").status_code == 410
    assert client.post("/v1/playground/pg_nope/state", json={"action": "read"}).status_code == 404


def test_approving_a_revision_sticks_and_a_new_one_starts_unapproved(client, pg):
    row = pg.send(user_id=USER, bot_id="vex", title="Mock", note=None, source=_inline("<p>one</p>"))

    def approve(revision, artifact_id=row["id"]):
        return client.post(f"/v1/playground/{artifact_id}/approve", json={"revision": revision})

    assert client.get(f"/v1/playground/{row['id']}").json()["approved_revisions"] == []
    assert approve(2).status_code == 409 and approve(0).status_code == 422
    assert approve(1).json()["approved_revisions"] == [1]
    assert approve(1).json()["approved_revisions"] == [1]

    pg.revise(row["id"], user_id=USER, bot_id="vex", title="Mock", note=None, source=_inline("<p>two</p>"))
    seen = client.get(f"/v1/playground/{row['id']}").json()
    assert seen["revision"] == 2 and seen["approved_revisions"] == [1]
    assert approve(2).json()["approved_revisions"] == [1, 2]

    assert approve(1, "pg_nope").status_code == 404
    assert pg.store.approve(row["id"], "intruder", 1) is None


def test_an_approval_keeps_who_gave_it_until_it_is_corrected(client, pg):
    """TASK-4946."""
    row = pg.send(user_id=USER, bot_id="vex", title="Mock", note=None, source=_inline("<p>one</p>"))
    path = f"/v1/playground/{row['id']}"

    def approve(**body):
        seen = client.post(f"{path}/approve", json={"revision": 1, **body}).json()
        assert seen["approved_revisions"] == [1]
        return [entry["by"] for entry in seen["approvals"]]

    assert approve(approved_by="scout") == ["scout"]
    assert approve(approved_by="user") == ["scout"], "approving again changes nothing"
    client.post(f"{path}/state", json={"action": "unarchive"})
    assert approve(approved_by="user", correct=True) == ["user"]
    seen = client.get(path).json()
    assert seen["folder"] == "inbox", "a corrected name doesn't archive it again"
    assert seen["approvals"][0]["revision"] == 1 and seen["approvals"][0]["at"]


def test_an_approval_without_a_name_stays_unnamed(client, pg):
    row = pg.send(user_id=USER, bot_id="vex", title="Mock", note=None, source=_inline("<p>one</p>"))
    path = f"/v1/playground/{row['id']}/approve"
    assert client.post(path, json={"revision": 1}).json()["approvals"] == []
    assert client.post(path, json={"revision": 1, "approved_by": "scout"}).json()["approvals"] == []


def test_approving_the_latest_revision_archives_it_until_a_new_one_arrives(client, pg):
    """TASK-4547."""
    row = pg.send(user_id=USER, bot_id="vex", title="Mock", note=None, source=_inline("<p>one</p>"))
    path = f"/v1/playground/{row['id']}"

    def approve(revision):
        return client.post(f"{path}/approve", json={"revision": revision}).json()["folder"]

    def folder():
        return client.get(path).json()["folder"]

    def revise():
        pg.revise(row["id"], user_id=USER, bot_id="vex", title="Mock", note=None, source=_inline("<p>new</p>"))

    assert approve(1) == folder() == "archive"
    assert client.get("/v1/playground").json()["items"] == []
    assert client.post(f"{path}/open").status_code == 200  # its links still open it

    # Moved back by hand: approving the same revision again leaves it there.
    client.post(f"{path}/state", json={"action": "unarchive"})
    assert approve(1) == folder() == "inbox"

    client.post(f"{path}/state", json={"action": "archive"})
    revise()
    [back] = client.get("/v1/playground").json()["items"]
    assert (back["revision"], back["status"], back["folder"]) == (2, "unopened", "inbox")

    # A newer revision landed while the user was approving this one.
    revise()
    assert approve(2) == folder() == "inbox"
    assert approve(3) == folder() == "archive"


def test_rest_html_is_served_as_text_and_unknown_is_404(client, pg):
    row = pg.send(user_id=USER, bot_id="vex", title="Page", note=None,
                  source=source_from_inline("<script>x()</script>", "html"))
    opened = client.post(f"/v1/playground/{row['id']}/open").json()
    content = client.get(opened["content_path"])
    assert content.headers["content-type"].startswith("text/plain")
    assert content.headers["x-playground-kind"] == "html"
    assert client.post("/v1/playground/pg_nope/open").status_code == 404
    assert client.post(f"/v1/playground/{row['id']}/open?user=other").status_code == 404


def test_preview_never_marks_read_and_ends_with_delete(client, pg):
    """TASK-2195: the chat card's preview leaves the artifact unread."""
    row = _send_png(pg)
    for _ in range(2):
        preview = client.get(f"/v1/playground/{row['id']}/preview")
        assert preview.status_code == 200 and preview.content == PNG
        assert preview.headers["content-security-policy"] == "sandbox"
        assert preview.headers["cache-control"] == "no-store"
    assert client.get(f"/v1/playground/{row['id']}").json()["status"] == "unopened"
    assert client.get(f"/v1/playground/{row['id']}/preview?user=other").status_code == 404

    client.post(f"/v1/playground/{row['id']}/open")
    assert client.get(f"/v1/playground/{row['id']}/preview").status_code == 200
    pg.expire(row["id"], USER)
    assert client.get(f"/v1/playground/{row['id']}/preview").status_code == 410


def test_preview_truncates_text_and_skips_other_kinds(client, pg):
    text = pg.send(user_id=USER, bot_id="vex", title="Notes", note=None,
                   source=source_from_inline("line\n" * 1000, "markdown"))
    preview = client.get(f"/v1/playground/{text['id']}/preview")
    assert preview.headers["content-type"].startswith("text/plain")
    assert preview.headers["x-playground-kind"] == "markdown"
    assert len(preview.text) == routes.PREVIEW_TEXT_CHARS["markdown"]
    pdf = pg.send(user_id=USER, bot_id="vex", title="Doc", note=None,
                  source=Source(kind="pdf", mime="application/pdf", filename="a.pdf", data=b"%PDF"))
    assert client.get(f"/v1/playground/{pdf['id']}/preview").status_code == 415
    assert client.get(f"/v1/playground/{pdf['id']}").json()["status"] == "unopened"


# -- MCP tool -----------------------------------------------------------------


def _run(**kwargs):
    return asyncio.run(playground_tools.playground_send(**kwargs))


@pytest.fixture
def tool(pg, monkeypatch):
    bells = []

    async def bell(_http, *, artifact_id, revision, **_kwargs):
        bells.append(artifact_id if revision == 1 else (artifact_id, revision))

    monkeypatch.setattr(pg_service, "_instance", pg)
    monkeypatch.setattr(playground_tools.notify_module, "sender_name", lambda bot_id: bot_id)
    monkeypatch.setattr(playground_tools.playground_bell, "record_artifact_bell", bell)
    monkeypatch.setattr(playground_tools, "_draw_ahead", lambda row, caller: asyncio.sleep(0))
    return bells


def _caller(monkeypatch, caller=None, error=False):
    from llm_bawt.mcp_server import bot_access_identity

    def trusted():
        if error:
            raise BotAccessError("caller_unavailable")
        return caller

    monkeypatch.setattr(bot_access_identity, "trusted_caller", trusted)


def test_tool_sends_inline_for_the_signed_caller(tool, pg, monkeypatch):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    result = _run(bot_id="Vex", title="Notes", content="# Hi", format="markdown")
    assert result["status"] == "unopened" and result["kind"] == "markdown"
    assert result["title"] == "Notes" and result["sender_bot_id"] == "vex"
    assert "picture=true" not in result["notice"] and "bh-playground pull" in result["notice"]
    page = _run(bot_id="vex", title="Page", content="<p>Hi</p>", format="html")
    tool.remove(page["id"])
    assert "playground_read" in page["notice"] and "picture=true" in page["notice"]
    assert "bh-playground pull" in playground_tools.playground_send.__doc__
    # TASK-3034: the receipt links this artifact, for reuse in a later reply.
    assert result["link"] == f"/media/playground?open={result['id']}"
    assert "[Title](link)" in playground_tools.playground_send.__doc__
    assert tool == [result["id"]]
    assert pg.store.get(result["id"], USER)["sender_bot_id"] == "vex"


def test_a_private_chat_sends_only_what_the_user_asked_to_keep(tool, pg, monkeypatch):
    """TASK-4167: the Playground outlives the session, for a new artifact and a revision."""
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    kept = _run(bot_id="vex", title="Before", content="old", format="text")
    monkeypatch.setattr(playground_tools, "current_private_session", lambda: "sess-1")
    for extra in ({"content": "secret", "format": "text"}, {"asset_id": "ma_1"},
                  {"content": "secret", "format": "text", "replaces": kept["id"]}):
        assert "keep=true" in _run(bot_id="vex", title="x", **extra)["error"]
    assert [row["title"] for row in pg.store.list(USER)] == ["Before"] and tool == [kept["id"]]
    asked = _run(bot_id="vex", title="Asked", content="keep me", format="text", keep=True)
    assert asked["status"] == "unopened"


@pytest.mark.parametrize("caller,error,expected", [
    (None, False, "caller_unverified"),
    (None, True, "caller_unverified"),
    (SimpleNamespace(bot_id="byte", user_id=USER), False, "caller_mismatch"),
])
def test_tool_refuses_unverified_or_mismatched_callers(tool, pg, monkeypatch, caller, error,
                                                       expected):
    _caller(monkeypatch, caller, error)
    assert _run(bot_id="vex", title="x", content="y", format="text") == {"error": expected}
    assert pg.store.list(USER) == [] and tool == []


def test_tool_requires_exactly_one_source(tool, monkeypatch):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    assert "exactly one" in _run(bot_id="vex", title="x")["error"]
    assert "exactly one" in _run(bot_id="vex", title="x", asset_id="ma_1", content="y",
                                 format="text")["error"]
    assert "format" in _run(bot_id="vex", title="x", content="y")["error"]


def test_tool_validates_title_and_note_lengths(tool, monkeypatch):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    assert "title" in _run(bot_id="vex", title=" ", content="y", format="text")["error"]
    assert "title" in _run(bot_id="vex", title="t" * 201, content="y", format="text")["error"]
    assert "note" in _run(bot_id="vex", title="t", note="n" * 301, content="y",
                          format="text")["error"]


def test_sweep_never_purges_an_item_restored_after_inventory(pg, monkeypatch):
    """Codex TASK-2195: restore between the work list and the purge wins."""
    row = _send_png(pg)
    pg.store.set_state(row["id"], USER, "trash")
    with pg.store.engine.begin() as conn:
        conn.execute(update(artifacts).where(artifacts.c.id == row["id"])
                     .values(trashed_at=datetime.now(timezone.utc) - timedelta(days=40)))
    real = pg.store.trashed_before

    def inventory_then_restore(cutoff):
        ids = real(cutoff)
        pg.store.set_state(row["id"], USER, "restore")
        return ids

    monkeypatch.setattr(pg.store, "trashed_before", inventory_then_restore)
    assert pg.sweep(30)["purged"] == 0
    kept = pg.store.get(row["id"], USER)
    assert kept["expired_at"] is None and kept["trashed_at"] is None
    assert _blob_path(pg, kept).read_bytes() == PNG


def test_delete_forever_refuses_an_item_restored_after_the_check(client, pg, monkeypatch):
    row = _send_png(pg)
    pg.store.set_state(row["id"], USER, "trash")
    real = pg.store.get

    def get_then_restore(*a, **k):
        found = real(*a, **k)
        pg.store.set_state(row["id"], USER, "restore")
        return found

    monkeypatch.setattr(pg.store, "get", get_then_restore)
    r = client.post(f"/v1/playground/{row['id']}/delete")
    monkeypatch.setattr(pg.store, "get", real)
    assert r.status_code == 409
    kept = pg.store.get(row["id"], USER)
    assert kept["expired_at"] is None
    assert _blob_path(pg, kept).read_bytes() == PNG


# -- revisions (TASK-2625) ----------------------------------------------------


def _inline(text, fmt="html"):
    return source_from_inline(text, fmt)


def test_revise_swaps_content_and_returns_to_the_inbox_unread(pg):
    row = pg.send(user_id=USER, bot_id="vex", title="Mock", note=None, source=_inline("<p>1</p>"))
    assert public_view(row)["revision"] == 1
    opened, token = pg.open(row["id"], USER)
    pg.store.set_state(row["id"], USER, "archive")
    revised = pg.revise(row["id"], user_id=USER, bot_id="vex", title="Mock v2", note="n",
                        source=_inline("<p>2</p>"))
    view = public_view(revised)
    assert view["revision"] == 2 and view["updated_at"] and view["title"] == "Mock v2"
    # A revision is unread again (TASK-3487), in the Inbox (TASK-4547).
    assert view["status"] == "unopened" and view["folder"] == "inbox"
    # The open viewer's token still reads, and now gets the new content.
    live = pg.store.viewable(row["id"], USER, token)
    assert pg.read(live, None) == "<p>2</p>"
    again = pg.revise(row["id"], user_id=USER, bot_id="vex", title="Mock", note=None,
                      source=_inline("# three", "markdown"))
    assert public_view(again)["revision"] == 3 and again["kind"] == "markdown"


def _age_retired(pg, minutes=11):
    from llm_bawt.playground.store import retired_blobs

    with pg.store.engine.begin() as conn:
        conn.execute(update(retired_blobs).values(
            retired_at=datetime.now(timezone.utc) - timedelta(minutes=minutes)))


def test_revise_keeps_every_earlier_version_readable(pg):
    """TASK-3487: replaced content stays recoverable, with who made each version."""
    row = _send_png(pg)
    first_blob = _blob_path(pg, row)
    revised = pg.revise(row["id"], user_id=USER, bot_id="nyx", title="t2", note=None,
                        source=Source(kind="image", mime="image/png", filename="b.png",
                                      data=PNG + b"2"))
    assert revised["blob_key"] != row["blob_key"]
    assert revised["sender_bot_id"] == "vex" and revised["revised_by_bot_id"] == "nyx"
    assert public_view(revised)["revised_by_bot_id"] == "nyx"
    inline = pg.revise(row["id"], user_id=USER, bot_id="byte", title="t3", note=None,
                       source=_inline("text", "text"))
    assert inline["blob_key"] is None and pg.read(inline, None) == "text"
    history = pg.store.versions(row["id"], USER)
    assert [(v["revision"], v["author_bot_id"], v["title"]) for v in history] == [
        (1, "vex", "A picture"), (2, "nyx", "t2")]
    assert pg.read(pg.store.version(row["id"], USER, 1), None).data == PNG
    assert pg.read(pg.store.version(row["id"], USER, 2), None).data == PNG + b"2"
    assert pg.store.version(row["id"], USER, 3) is None  # current lives on the row
    assert pg.store.versions(row["id"], "someone-else") is None
    assert pg.store.version(row["id"], "someone-else", 1) is None
    _age_retired(pg)
    assert pg.sweep(30)["retired_blobs_deleted"] == 0  # versions own their blobs
    assert first_blob.exists()


def test_delete_forever_retires_version_blobs_and_retries_failures(pg, monkeypatch):
    row = _send_png(pg)
    revised = pg.revise(row["id"], user_id=USER, bot_id="vex", title="t", note=None,
                        source=Source(kind="image", mime="image/png", filename="b.png",
                                      data=PNG + b"2"))
    pg.store.set_state(row["id"], USER, "trash")
    pg.expire(row["id"], USER, in_trash=True)
    assert pg.store.versions(row["id"], USER) == []
    assert not _blob_path(pg, revised).exists()
    assert _blob_path(pg, row).exists()  # retired, still in grace
    _age_retired(pg)
    real_delete = pg.backend.delete

    def down(key):
        raise BlobBackendUnavailable("down")

    monkeypatch.setattr(pg.backend, "delete", down)
    assert pg.sweep(30)["blob_delete_failures"] == 1
    assert _blob_path(pg, row).exists()
    monkeypatch.setattr(pg.backend, "delete", real_delete)
    assert pg.sweep(30)["retired_blobs_deleted"] == 1
    assert not list((pg.backend.root / "playground").glob("*"))


def test_batch_delete_retires_version_blobs(client, pg):
    row = _send_png(pg)
    pg.revise(row["id"], user_id=USER, bot_id="vex", title="t", note=None,
              source=_inline("v2", "text"))
    pg.store.set_state(row["id"], USER, "trash")
    assert client.post("/v1/playground/batch", json={
        "view": "trash", "action": "delete", "ids": [row["id"]]}).status_code == 200
    assert pg.store.versions(row["id"], USER) == []
    _age_retired(pg)
    pg.sweep(30)
    assert not list((pg.backend.root / "playground").glob("*"))


def test_another_bot_can_revise_but_another_user_cannot(pg):
    from llm_bawt.playground.store import ReviseRefused

    row = pg.send(user_id=USER, bot_id="vex", title="Mock", note=None, source=_inline("<p>1</p>"))
    with pytest.raises(ReviseRefused) as refused:
        pg.revise(row["id"], user_id="someone-else", bot_id="vex", title="x", note=None,
                  source=_inline("<p>x</p>"))
    assert refused.value.code == "not_found"
    assert pg.read(pg.store.get(row["id"], USER), None) == "<p>1</p>"
    revised = pg.revise(row["id"], user_id=USER, bot_id="byte", title="Mock", note=None,
                        source=_inline("<p>2</p>"))
    assert revised["sender_bot_id"] == "vex" and revised["revised_by_bot_id"] == "byte"


def test_source_route_serves_any_revision_without_marking_read(client, pg):
    row = pg.send(user_id=USER, bot_id="vex", title="Mock", note=None, source=_inline("<p>1</p>"))
    pg.revise(row["id"], user_id=USER, bot_id="nyx", title="Mock", note=None,
              source=_inline("<p>2</p>"))
    current = client.get(f"/v1/playground/{row['id']}/source")
    assert current.status_code == 200 and current.text == "<p>2</p>"
    assert current.headers["x-playground-revision"] == "2"
    assert current.headers["x-playground-kind"] == "html"
    assert current.headers["content-security-policy"] == "sandbox"
    old = client.get(f"/v1/playground/{row['id']}/source?revision=1")
    assert old.text == "<p>1</p>" and old.headers["x-playground-revision"] == "1"
    assert client.get(f"/v1/playground/{row['id']}/source?revision=2").text == "<p>2</p>"
    assert client.get(f"/v1/playground/{row['id']}/source?revision=9").status_code == 404
    assert client.get("/v1/playground/pg_missing/source").status_code == 404
    assert pg.store.get(row["id"], USER)["opened_at"] is None
    listed = client.get(f"/v1/playground/{row['id']}/versions").json()["items"]
    assert [(v["revision"], v["author_bot_id"]) for v in listed] == [(1, "vex")]
    assert "inline_content" not in listed[0] and "blob_key" not in listed[0]
    assert client.get("/v1/playground/pg_missing/versions").status_code == 404
    image = _send_png(pg)
    raw = client.get(f"/v1/playground/{image['id']}/source")
    assert raw.content == PNG and raw.headers["content-type"] == "image/png"
    pg.store.set_state(image["id"], USER, "trash")
    pg.expire(image["id"], USER, in_trash=True)
    assert client.get(f"/v1/playground/{image['id']}/source").status_code == 410


def test_content_route_shows_an_earlier_version_with_the_view_token(client, pg):
    row = pg.send(user_id=USER, bot_id="vex", title="Mock", note=None, source=_inline("<p>1</p>"))
    pg.revise(row["id"], user_id=USER, bot_id="nyx", title="Mock", note=None,
              source=_inline("<p>2</p>"))
    token = client.post(f"/v1/playground/{row['id']}/open").json()["token"]
    base = f"/v1/playground/{row['id']}/content?token={token}"
    assert client.get(base).text == "<p>2</p>"
    old = client.get(f"{base}&version=1")
    assert old.status_code == 200 and old.text == "<p>1</p>"
    assert old.headers["content-security-policy"] == "sandbox"
    assert client.get(f"{base}&version=2").text == "<p>2</p>"
    assert client.get(f"{base}&version=9").status_code == 404
    assert client.get(f"/v1/playground/{row['id']}/content?token=nope&version=1").status_code == 403


def test_revise_refuses_trash_and_deleted_and_removes_the_new_blob(pg):
    from llm_bawt.playground.store import ReviseRefused

    row = _send_png(pg)
    pg.store.set_state(row["id"], USER, "trash")
    png = Source(kind="image", mime="image/png", filename="b.png", data=PNG)
    with pytest.raises(ReviseRefused) as refused:
        pg.revise(row["id"], user_id=USER, bot_id="vex", title="t", note=None, source=png)
    assert refused.value.code == "trashed"
    assert sorted(p.name for p in (pg.backend.root / "playground").iterdir()) == [row["id"]]
    pg.expire(row["id"], USER, in_trash=True)
    with pytest.raises(ReviseRefused) as refused:
        pg.revise(row["id"], user_id=USER, bot_id="vex", title="t", note=None, source=png)
    assert refused.value.code == "expired"


def test_tool_revises_in_place_and_reports_the_new_version(tool, pg, monkeypatch):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    sent = _run(bot_id="vex", title="Mock", content="<p>1</p>", format="html")
    newer = _run(bot_id="vex", title="Newer", content="<p>n</p>", format="html")
    assert sent["revision"] == 1 and tool == [sent["id"], newer["id"]]
    assert [r["id"] for r in pg.store.list(USER)] == [newer["id"], sent["id"]]
    pg.open(sent["id"], USER)
    pg.store.set_state(sent["id"], USER, "archive")
    revised = _run(bot_id="vex", title="Mock", content="<p>2</p>", format="html",
                   replaces=f" {sent['id']} ")
    assert revised["id"] == sent["id"] and revised["revision"] == 2
    # A revision is unread again, back in the Inbox (TASK-4547), carries its
    # modified time and sorts by it.
    assert revised["status"] == "unopened"
    row = public_view(pg.store.get(sent["id"], USER))
    assert row["status"] == "unopened" and row["folder"] == "inbox"
    assert row["updated_at"] and row["updated_at"] > row["created_at"]
    assert [r["id"] for r in pg.store.list(USER)] == [sent["id"], newer["id"]]
    # BawtHub gets the version, which adds no second bell (TASK-4144).
    assert tool == [sent["id"], newer["id"], (sent["id"], 2)]
    assert "replaces" in playground_tools.playground_send.__doc__


def test_tool_revise_refusals_are_clear(tool, pg, monkeypatch):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    assert "no artifact" in _run(bot_id="vex", title="t", content="x", format="text",
                                 replaces="pg_missing")["error"]
    assert "no artifact" in _run(bot_id="vex", title="t", content="x", format="text",
                                 replaces="p" * 65)["error"]
    sent = _run(bot_id="vex", title="t", content="x", format="text")
    pg.store.set_state(sent["id"], USER, "trash")
    error = _run(bot_id="vex", title="t", content="y", format="text", replaces=sent["id"])["error"]
    assert "Trash" in error and "without replaces" in error
    assert tool == [sent["id"]]


def test_tool_links_the_artifact_to_a_card(tool, pg, monkeypatch):
    """TASK-3631: task_id, else the turn's card on a new send; a revision keeps it."""
    from llm_bawt.mcp_server import schedule_tools

    async def short(ref):
        return {"TASK-7": "TASK-7", "cabcdefghijklmnopqrstuvw": "TASK-9", "TASK-5": "TASK-5"}.get(ref)

    monkeypatch.setattr(schedule_tools, "short_task_id", short)
    monkeypatch.setattr(schedule_tools, "current_turn_task", lambda: "TASK-5")
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    given = _run(bot_id="vex", title="A", content="a", format="text", task_id="task-7")
    assert given["task_id"] == "TASK-7" and pg.store.get(given["id"], USER)["task_id"] == "TASK-7"
    assert _run(bot_id="vex", title="B", content="b", format="text",
                task_id="cabcdefghijklmnopqrstuvw")["task_id"] == "TASK-9"
    assert _run(bot_id="vex", title="C", content="c", format="text")["task_id"] == "TASK-5"
    assert _run(bot_id="vex", title="D", content="d", format="text", task_id="TASK-404")["error"]
    assert _run(bot_id="vex", title="E", content="e", format="text", task_id="nope!")["error"]
    revised = _run(bot_id="vex", title="A2", content="a2", format="text", replaces=given["id"])
    assert revised["task_id"] == "TASK-7"
    monkeypatch.setattr(schedule_tools, "current_turn_task", lambda: None)
    assert _run(bot_id="vex", title="F", content="f", format="text")["task_id"] is None


APP_META = '<meta name="bawthub-styles" content="app">'
OWN_CSS = "".join(f".card{i}{{display:flex;padding:8px;border-radius:12px;color:#edf5ff}}" for i in range(40))
OWN_BODY = "".join(f'<div class="card{i} flex">x</div>' for i in range(40))
APP_BODY = '<div class="card0 flex items-center gap-2 rounded-xl border px-3">x</div>' * 10


def _page(css, body, meta=APP_META):
    return f"<html><head>{meta}<style>{css}</style></head><body>{body}</body></html>"


@pytest.mark.parametrize(("html", "flagged"), [
    (_page(OWN_CSS, OWN_BODY), True),
    (_page(OWN_CSS, OWN_BODY, "<META content='app' name='bawthub-styles' />"), True),
    (_page(OWN_CSS, f"<script>root.innerHTML=`{OWN_BODY}`</script>"), True),
    (_page("#demo p{margin:0;color:#edf5ff}" * 60, "<main id=demo><p>x</p></main>"), True),
    (_page(OWN_CSS, APP_BODY), False),  # real markup plus page layout CSS
    (_page(OWN_CSS, "<bh-page>" + '<bh-row label="Voice"><bh-switch on/></bh-row>' * 6 + OWN_BODY[:900]), False),
    (_page(OWN_CSS, f'<bh-page><bh-state name="After">{OWN_BODY}</bh-state></bh-page>'), True),
    (_page(".card0{margin:auto}", '<div class="card0">x</div>'), False),  # small scaffolding
    (_page(f"/*{OWN_CSS}*/", OWN_BODY), False),
    (_page(OWN_CSS, OWN_BODY, meta=""), False),  # an ordinary page is free to style itself
    (_page(OWN_CSS, OWN_BODY, '<meta name="bawthub-styles" content="none">'), False),
])
def test_own_css_warning_only_for_app_mockups_that_style_themselves(html, flagged):
    assert bool(own_css_warning(html)) is flagged


def test_tool_warns_about_a_made_up_mockup_and_still_sends_it(tool, pg, monkeypatch):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    made_up, real = _page(OWN_CSS, OWN_BODY), _page(OWN_CSS, APP_BODY)
    sent = _run(bot_id="vex", title="Mockup", content=made_up, format="html")
    assert "references/mockup-tags.md" in sent["warning"] and pg.store.get(sent["id"], USER)
    fixed = _run(bot_id="vex", title="Mockup", content=real, format="html", replaces=sent["id"])
    assert fixed["revision"] == 2 and "warning" not in fixed

    data = made_up.encode()
    media = SimpleNamespace(
        stat=lambda _: SimpleNamespace(size_bytes=len(data), filename="mockup.html"),
        read_variant=lambda *_: (data, "text/html"))
    monkeypatch.setattr("llm_bawt.media.get_media_store", lambda: media)
    pushed = _run(bot_id="vex", title="Mockup", asset_id="ma_1", replaces=sent["id"])
    assert pushed["revision"] == 3 and "warning" in pushed
    assert "warning" not in _run(bot_id="vex", title="Notes", content=made_up, format="text")


# -- What a page saves (TASK-4926) ---------------------------------------------


def _send_page(pg, user=USER):
    return pg.send(user_id=user, bot_id="vex", title="Chores", note=None,
                   source=source_from_inline("<p>chores</p>", "html"))


@pytest.fixture
def frames(client, monkeypatch):
    sent = []

    async def publish(user_id, event):
        sent.append((user_id, event))

    service = SimpleNamespace(config=None, _redis_subscriber=SimpleNamespace(publish_user_rows_event=publish))
    monkeypatch.setattr(routes, "get_service", lambda: service)
    return sent


def test_a_page_saves_key_by_key_and_tells_the_users_other_windows(client, frames, pg):
    row = _send_page(pg)
    path = f"/v1/playground/{row['id']}/saved"
    assert client.get(path).json() == {"version": 0, "data": {}}
    odd = 'a "tick" \x00 ✓'
    assert client.post(path, json={"client": "phone", "batches": [{"seq": 1, "changes": {"ella": odd, "sam": "0"}}]}).json() == {"version": 1}
    assert client.post(path, json={"client": "tablet", "batches": [{"seq": 1, "changes": {"sam": None, "__proto__": ""}}]}).json() == {"version": 2}
    assert client.get(path).json() == {"version": 2, "data": {"ella": odd, "__proto__": ""}}
    assert frames[0] == (USER, {"_type": "playground_saved", "user_id": USER, "id": row["id"], "version": 1,
                                "client": "phone", "changes": {"ella": odd, "sam": "0"}})
    # Too big for a frame: the other windows read it instead.
    client.post(path, json={"client": "phone", "batches": [{"seq": 2, "changes": {"big": "x" * 70_000}}]})
    assert frames[-1][1]["changes"] is None and frames[-1][1]["version"] == 3


def test_a_page_keeps_its_saves_through_a_revision_and_loses_them_when_deleted_forever(client, frames, pg):
    row, trashed = _send_page(pg), _send_page(pg)
    for item in (row, trashed):
        pg.store.save(item["id"], USER, "phone", [(1, {"done": "1"})])
    pg.revise(row["id"], user_id=USER, bot_id="nyx", title="Chores", note=None,
              source=source_from_inline("<p>new</p>", "html"))
    assert pg.store.saved(row["id"]) == (1, {"done": "1"})
    pg.expire(row["id"], USER)
    pg.store.set_state(trashed["id"], USER, "trash")
    assert pg.batch(USER, "trash", [trashed["id"]], "delete")
    assert pg.store.saved(row["id"]) == pg.store.saved(trashed["id"]) == (0, {})
    path = f"/v1/playground/{row['id']}/saved"
    assert client.get(path).status_code == 410
    assert client.post(path, json={"client": "phone", "batches": [{"seq": 1, "changes": {"done": "1"}}]}).status_code == 410


def test_only_the_pages_own_user_saves_and_only_up_to_the_limit(client, frames, pg):
    row = _send_page(pg)
    path = f"/v1/playground/{row['id']}/saved"
    body = {"client": "phone", "batches": [{"seq": 1, "changes": {"done": "1"}}]}
    assert client.get(path, params={"user": "other"}).status_code == 404
    assert client.post(path, params={"user": "other"}, json=body).status_code == 404
    pg.store.save(row["id"], USER, "tablet", [(1, {"a": "x" * 999_990})])
    assert client.post(path, json={"client": "phone", "batches": [{"seq": 1, "changes": {"b": "y" * 100}}]}).status_code == 413
    assert client.post(path, json={"client": "phone", "batches": [{"seq": 1, "changes": {"a": None, "b": "y" * 100}}]}).status_code == 200
    assert pg.store.saved(row["id"]) == (2, {"b": "y" * 100})
    assert client.post(path, json={"client": "phone", "batches": [{"seq": 1, "changes": {"a": 1}}]}).status_code == 422
    assert len(frames) == 1


def test_a_batch_sent_again_lands_once_and_never_over_a_later_change(client, frames, pg):
    row = _send_page(pg)
    path = f"/v1/playground/{row['id']}/saved"

    def save(window, *batches):
        body = {"client": window, "batches": [{"seq": seq, "changes": changes} for seq, changes in batches]}
        return client.post(path, json=body).json()["version"]
    # Closing: the second request carries the first, and overtakes it.
    assert save("phone", (1, {"ella": "old", "zoe": "1"}), (2, {"ella": "new"})) == 1
    assert save("tablet", (1, {"ella": "theirs"})) == 2
    assert save("phone", (1, {"ella": "old", "zoe": "1"})) == 1  # where it landed
    assert len(frames) == 2
    # Closing again, when the first of the two had landed.
    assert save("phone", (2, {"ella": "new"}), (3, {"sam": "1"})) == 3
    assert frames[-1][1]["changes"] == {"sam": "1"}
    assert client.get(path).json() == {"version": 3, "data": {"ella": "theirs", "zoe": "1", "sam": "1"}}
