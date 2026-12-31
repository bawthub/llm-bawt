"""TASK-4126: Studio lists the pictures bots make in chat, linked to the stored picture."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image as Pillow
from sqlalchemy import text

from llm_bawt.media.assets import MediaAssetStore
from llm_bawt.media.db import MediaGenerationStore
from llm_bawt.media.object_store import FsBlobBackend
from llm_bawt.media.store import MediaStore
from llm_bawt.service.jobs.media_gc import run_media_gc
from llm_bawt.service.routes import history_pages, media
from llm_bawt.service.routes.service_auth import WEB_USER_HEADER, web_user
from llm_bawt.utils import alembic_state
from tests.bot_purge_rows import purge_rows
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration


@pytest.fixture
def studio(private_app_pg, tmp_path, monkeypatch):  # noqa: F811
    gallery = MediaGenerationStore(private_app_pg)
    with gallery.engine.begin() as conn:
        for table in ("media_generations", "tool_call_records", "media_assets"):
            conn.execute(text(f"DELETE FROM {table}"))
    pictures = MediaStore(db=MediaAssetStore(private_app_pg), backend=FsBlobBackend(tmp_path))
    monkeypatch.setattr("llm_bawt.media.get_media_store", lambda: pictures)
    monkeypatch.setattr(media, "_get_store", lambda: gallery)
    asking = SimpleNamespace(bot=None, user="sam")
    monkeypatch.setattr(media, "signed_bot", lambda request: asking.bot)
    monkeypatch.setattr(media, "web_user", lambda request: asking.user)
    app = FastAPI()
    app.include_router(media.router)
    return SimpleNamespace(config=private_app_pg, gallery=gallery, engine=gallery.engine, pictures=pictures,
                           asking=asking, api=TestClient(app))


def store_picture(studio, private=None, owner="sam"):
    raw = io.BytesIO()
    Pillow.effect_noise((64, 96), 80).convert("RGB").save(raw, "PNG")
    return studio.pictures.upload(raw.getvalue(), "image/png", "tool_generated", owner, private_bot_id=private)


def make(studio, private=None, owner="sam", **over):
    asset = store_picture(studio, private, owner)
    studio.gallery.link_picture(asset, **{"prompt": "a pier", "provider": "openai", "model": "m", **over})
    return asset


def listed(studio):
    return studio.api.get("/v1/media/generations?media_type=image").json()["items"]


def count(studio, table):
    with studio.engine.connect() as conn:
        return conn.execute(text(f"SELECT count(*) FROM {table}")).scalar_one()


def test_a_chat_picture_opens_in_studio_without_a_copy(studio):
    asset = make(studio, aspect_ratio="2:3")
    studio.gallery.link_picture(asset, prompt="again", provider="openai", model="m")
    [item] = listed(studio)
    assert (item["prompt"], item["provider"], item["model"], item["status"]) == ("a pier", "openai", "m", "completed")
    assert (item["outputs"][0]["width"], item["outputs"][0]["height"]) == (64, 96)
    content = studio.api.get(item["outputs"][0]["content_url"])
    assert content.content == studio.pictures.read_variant(asset.id, "original")[0]
    assert content.headers["content-type"] == item["outputs"][0]["mime_type"] == "image/webp"
    assert Pillow.open(io.BytesIO(studio.api.get(item["outputs"][0]["thumbnail_url"]).content)).size == (64, 96)
    assert studio.gallery.unfinished() == []


def test_removing_it_in_studio_leaves_the_chat_and_deleting_the_picture_takes_it(studio):
    asset = make(studio)
    [item] = listed(studio)
    assert studio.api.delete(f"/v1/media/generations/{item['id']}").status_code == 200
    assert listed(studio) == [] and studio.pictures.read_variant(asset.id, "original")[0]

    other = make(studio)
    studio.pictures.delete(other.id)
    assert listed(studio) == []


@pytest.fixture
def admin_window(studio, monkeypatch):
    from llm_bawt.service.routes import service_auth

    monkeypatch.setattr(service_auth, "web_user", lambda request: studio.asking.user)
    studio.api.headers[service_auth.WEB_ADMIN_HEADER] = "1"


def test_a_private_bots_picture_is_for_it_and_its_person_only(studio, admin_window):
    make(studio, private="quiet")
    [item] = listed(studio)
    url = f"/v1/media/generations/{item['id']}"
    for bot, user, sees in (("other", None, False), ("quiet", None, True), (None, "sam", True), (None, "ana", False),
                             (None, None, False)):
        studio.asking.bot, studio.asking.user = bot, user
        assert len(listed(studio)) == sees
        assert {studio.api.get(url + part).status_code for part in ("", "/content", "/thumbnail")} == {200 if sees else 404}
        if not sees:
            reuse = studio.api.post("/v1/media/generations", json={
                "prompt": "again", "media_type": "image", "reference_generation_id": item["id"]})
            assert reuse.status_code == studio.api.delete(url).status_code == 404
    assert count(studio, "media_generations") == 1


def test_a_name_the_web_server_did_not_vouch_for_opens_nothing_private(studio, monkeypatch):
    make(studio)
    make(studio, private="quiet")
    # API auth off, or another program's key: no web-server principal on the request.
    monkeypatch.setattr(media, "web_user", web_user)
    assert len(studio.api.get("/v1/media/generations", headers={WEB_USER_HEADER: "sam"}).json()["items"]) == 1


def test_what_is_made_from_a_private_picture_stays_private(studio, monkeypatch, admin_window):
    make(studio, private="quiet")
    [item] = listed(studio)
    sent = []

    async def refuse(**kwargs):
        sent.append(kwargs["source_image"])
        raise RuntimeError("no provider here")

    monkeypatch.setattr(media._generation_service, "generate_image", refuse)
    studio.api.post("/v1/media/generations", json={
        "prompt": "again", "media_type": "image", "provider": "openai", "reference_generation_id": item["id"]})
    assert sent[0].startswith("data:image/webp;base64,")
    assert len(listed(studio)) == 2
    studio.asking.bot = "other"
    assert listed(studio) == []


def _collect(studio):
    with studio.engine.begin() as conn:
        conn.execute(text("UPDATE media_assets SET created_at = now() - interval '30 days', last_used_at = NULL"))
        # The cleanup refuses to run with no reference at all.
        conn.execute(text("INSERT INTO tool_call_records (created_at, tool_name, iteration, result_text,"
                          " result_payload_available) VALUES (now(), 'x', 1, :id, FALSE)"), {"id": "ma_" + "Z" * 26})
    result = run_media_gc(studio.config, media_store=studio.pictures, fetch_remote=lambda: ({"ma_" + "Y" * 26}, 1))
    assert "aborted_reason" not in result


def test_cleanup_keeps_what_studio_shows_but_not_a_private_bots_leftovers(studio):
    kept, private = make(studio), make(studio, private="quiet")
    _collect(studio)
    assert studio.pictures.stat(kept.id) and studio.pictures.stat(private.id) is None
    assert len(listed(studio)) == 1


def test_clearing_a_private_chat_empties_studio_of_it(studio, monkeypatch):
    make(studio)
    make(studio, private="quiet", owner="ana")
    make(studio, private="quiet")
    client = SimpleNamespace(clear_messages=lambda user_id=None: 1)
    monkeypatch.setattr(history_pages, "get_service", lambda: SimpleNamespace(
        config=studio.config, get_memory_client=lambda *a: client, invalidate_bot_instances=lambda bot: None))
    history_pages.clear_history(bot_id="quiet", user_id="ana")
    assert count(studio, "media_generations") == 2
    history_pages.clear_history(bot_id="quiet", user_id=None)
    assert count(studio, "media_generations") == 1


def test_deleting_a_private_bot_takes_its_entries_not_what_the_user_made(studio):
    make(studio)
    make(studio, private="quiet")
    studio.gallery.insert({"id": "mine", "prompt": "from it", "private_bot_id": "quiet", "owner_user_id": "sam"})
    purge_rows(studio.engine, "quiet")
    assert count(studio, "media_generations") == 2
    with studio.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM media_generations WHERE id = 'mine'")).scalar_one() == 1


def _called(studio, asset_id, result, arguments, bot="pixel", error=None, tool="generate_image"):
    with studio.engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO tool_call_records (created_at, bot_id, user_id, tool_name, arguments_json, result_text,"
            " is_error, iteration, result_payload_available)"
            " VALUES ('2026-01-02', :bot, 'sam', :tool, :arguments, :result, :error, 1, FALSE)"),
            {"bot": bot, "tool": tool, "arguments": arguments, "error": error,
             "result": result({"asset_id": asset_id, "prompt": "a sign", "provider": "openai",
                               "model": "gpt-image-2"})})


def test_earlier_pictures_are_linked_once(studio, admin_window):
    link = alembic_state._script().get_revision("0046_studio_links").module.link_earlier_pictures
    plain = lambda info: json.dumps(info, indent=2)  # noqa: E731
    wrapped = lambda info: json.dumps([{"type": "text", "text": json.dumps(info)}])  # noqa: E731
    oldest = lambda info: json.dumps({"asset_id": info["asset_id"], "reference_asset_id": "ma_" + "1" * 26})  # noqa: E731
    a, b, c, d, e = (store_picture(studio) for _ in range(5))
    with studio.engine.begin() as conn:
        conn.execute(text("INSERT INTO bot_profile_tags (bot_slug, tag_slug) VALUES ('quiet', 'private')"
                          " ON CONFLICT DO NOTHING"))
    _called(studio, a.id, plain, '{"prompt": "one", "aspect_ratio": "2:3"}')
    _called(studio, b.id, wrapped, '{"prompt": "two"}', bot="quiet", tool="mcp__bawthub__generate_image")
    _called(studio, c.id, oldest, '{"prompt": "three"}')
    _called(studio, d.id, plain, '{"prompt": "cut off')
    _called(studio, e.id, plain, '{"prompt": "failed"}', error=True)
    _called(studio, "ma_" + "9" * 26, plain, '{"prompt": "deleted"}')
    with studio.engine.begin() as conn:
        assert link(conn) == 3
        assert link(conn) == 0
    rows = {item["prompt"]: item for item in listed(studio)}
    assert {p: (r["provider"], r["model"], r["aspect_ratio"]) for p, r in rows.items()} == {
        "one": ("openai", "gpt-image-2", "2:3"), "two": ("openai", "gpt-image-2", None),
        "three": ("grok", "grok-imagine-image", None)}
    assert rows["one"]["created_at"].startswith("2026-01-02")
    studio.asking.bot = "pixel"
    assert "two" not in {item["prompt"] for item in listed(studio)}


def test_a_picture_is_deleted_only_by_its_maker_or_an_admin(studio, monkeypatch):
    from llm_bawt.service.routes import service_auth

    monkeypatch.setattr(service_auth, "web_user", lambda request: studio.asking.user)
    make(studio)
    make(studio)
    studio.asking.user = "ana"
    first, second = (f"/v1/media/generations/{item['id']}" for item in listed(studio))
    assert studio.api.delete(first).status_code == 403
    assert studio.api.get(first).status_code == 200  # Studio stays shared
    assert studio.api.delete(first, headers={service_auth.WEB_ADMIN_HEADER: "1"}).status_code == 200
    studio.asking.user = "sam"
    assert studio.api.delete(second).status_code == 200
    assert listed(studio) == []


@pytest.mark.parametrize("reuse", [False, True])
def test_the_person_who_makes_a_picture_in_studio_can_delete_it(studio, monkeypatch, reuse):
    from llm_bawt.service.routes import service_auth

    async def refuse(**kwargs):
        raise RuntimeError("no provider here")

    monkeypatch.setattr(service_auth, "web_user", lambda request: studio.asking.user)
    monkeypatch.setattr(media._generation_service, "generate_image", refuse)
    body = {"prompt": "a pier", "media_type": "image", "provider": "openai"}
    if reuse:  # someone else's picture as the start
        make(studio, owner="sam")
        body["reference_generation_id"] = listed(studio)[0]["id"]
    studio.asking.user = "ana"
    url = f"/v1/media/generations/{studio.api.post('/v1/media/generations', json=body).json()['id']}"
    studio.asking.user = "sam"
    assert studio.api.delete(url).status_code == 403
    studio.asking.user = "ana"
    assert studio.api.delete(url).status_code == 200
