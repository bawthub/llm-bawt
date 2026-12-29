"""TASK-4121: a bot's portrait, and the selfies it makes from it."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image as Pillow
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool
from sqlmodel import Session

from llm_bawt.core.base import BaseLLMBawt
from llm_bawt.media import bot_portraits
from llm_bawt.mcp_server import attachment_tools, media_generation_tools as tools
from llm_bawt.media import step_pictures
from llm_bawt.mcp_server.task_images import ImageRefError
from llm_bawt.models.message import Message
from llm_bawt.prompts.synced_defaults import synced_body
from llm_bawt.service.routes import profiles
from llm_bawt.tools.parser import format_tool_result
from llm_bawt.tools.tool_round import native_call, run_round
from tests.full_store_fixture import full_store_db  # noqa: F401  (pytest fixture)
from tests.media_library import Library, STOCK

ASSET = "ma_" + "0" * 26


def picture(color="red", fmt="PNG") -> bytes:
    out = io.BytesIO()
    Pillow.new("RGB", (40, 60), color).save(out, fmt)
    return out.getvalue()


@pytest.fixture
def store(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE bot_portraits (bot_id TEXT PRIMARY KEY, image BLOB, sha256 TEXT,"
                          " previous_image BLOB, previous_sha256 TEXT,"
                          " updated_at TEXT DEFAULT CURRENT_TIMESTAMP)"))
    made = bot_portraits.BotPortraitStore(engine)
    monkeypatch.setattr(bot_portraits, "portrait_store", lambda config=None: made)
    monkeypatch.setattr(tools, "portrait_store", lambda: made)
    return made


# --- storing it -----------------------------------------------------------


def test_a_portrait_is_kept_as_webp_replaced_and_removed(store):
    store.save("pixel", picture("red"))
    first = store.get("pixel")
    assert Pillow.open(io.BytesIO(first.image)).format == "WEBP"
    store.save("pixel", picture("blue", "JPEG"))
    assert store.get("pixel").sha256 != first.sha256
    assert store.exists("pixel") and not store.exists("other")
    assert store.versions() == {"pixel": store.get("pixel").sha256[:12]}
    assert store.delete("pixel") and not store.exists("pixel")


def test_undo_swaps_back_to_the_portrait_that_was_replaced(store):
    assert not store.undo("pixel")
    store.save("pixel", picture("red"))
    assert not store.undo("pixel") and store.exists("pixel")
    red = store.get("pixel")
    store.save("pixel", picture("blue"))
    store.save("pixel", picture("blue"))
    blue = store.get("pixel")
    assert store.undo("pixel") and store.get("pixel") == red
    assert store.undo("pixel") and store.get("pixel") == blue
    store.delete("pixel")
    assert not store.undo("pixel")


@pytest.fixture
def api(store, monkeypatch):
    monkeypatch.setattr("llm_bawt.bots.get_bot", lambda slug: slug if slug in ("pixel", "quiet") else None)
    monkeypatch.setattr(profiles, "get_service", lambda: SimpleNamespace(config=None))
    monkeypatch.setattr(profiles, "bot_is_private", lambda bot: bot == "quiet")
    told = AsyncMock()
    monkeypatch.setattr(profiles, "_publish_bot_profile_changed", told)
    caller = [None]
    monkeypatch.setattr(profiles, "signed_bot", lambda request: caller[0])
    app = FastAPI()
    app.include_router(profiles.router)
    client = TestClient(app)
    client.caller, client.told = caller, told
    return client


def _data_url(raw, mime="image/png"):
    return {"data_url": f"data:{mime};base64,{base64.b64encode(raw).decode()}"}


def test_the_profile_page_can_set_see_and_remove_it(api):
    url = "/v1/profiles/bot/Pixel/portrait"
    assert api.get(url).status_code == 404
    saved = api.put(url, json=_data_url(picture())).json()
    assert saved["ok"] and saved["portrait"]
    seen = api.get(url)
    assert seen.headers["content-type"] == "image/webp" and seen.headers["cache-control"] == "no-store"
    assert api.post(f"{url}/undo").status_code == 409
    blue = api.put(url, json=_data_url(picture("blue"))).json()["portrait"]
    assert api.post(f"{url}/undo").json() == saved
    assert api.get(url).content == seen.content
    assert api.delete(url).json() == {"ok": True, "portrait": None}
    assert api.get(url).status_code == 404
    # Two saves, an undo and a removal: every open window is given the version of each.
    assert [(call.args[1], call.kwargs) for call in api.told.await_args_list] == [
        ("pixel", {"portrait": version}) for version in (saved["portrait"], blue, saved["portrait"], None)]


def test_what_is_not_a_picture_or_a_bot_is_refused(api, monkeypatch):
    assert api.put("/v1/profiles/bot/pixel/portrait", json=_data_url(b"hello")).status_code == 415
    assert api.put("/v1/profiles/bot/nobody/portrait", json=_data_url(picture())).status_code == 404
    monkeypatch.setattr(profiles, "MAX_RAW_UPLOAD_BYTES", 10)
    assert api.put("/v1/profiles/bot/pixel/portrait", json=_data_url(picture())).status_code == 413


def test_a_private_bots_portrait_is_out_of_other_bots_reach(api, store):
    store.save("quiet", picture())
    url = "/v1/profiles/bot/quiet/portrait"
    api.caller[0] = "pixel"
    assert api.get(url).status_code == api.put(url, json=_data_url(picture())).status_code == 403
    assert api.delete(url).status_code == api.post(f"{url}/undo").status_code == 403
    api.caller[0] = "quiet"
    assert api.get(url).status_code == 200


# --- making a selfie ------------------------------------------------------


@pytest.fixture
def studio(store, monkeypatch):
    """generate_image with the provider and the media store faked; ``bot`` calls it."""
    made = SimpleNamespace(data=picture("green"), provider="grok", model="m",
                           result=SimpleNamespace(revised_prompt=None))
    service = MagicMock(generate_image=AsyncMock(return_value=made), library=lambda: Library(*STOCK))
    media = MagicMock()
    media.upload.return_value = SimpleNamespace(id=ASSET)
    media.stat.return_value = None
    state = SimpleNamespace(bot="pixel", service=service, media=media, gallery=MagicMock())
    monkeypatch.setattr(tools, "_generation_service", service)
    monkeypatch.setattr(tools, "get_media_store", lambda: media)
    monkeypatch.setattr(tools, "MediaGenerationStore", lambda config: state.gallery)
    monkeypatch.setattr(tools, "current_turn_id", lambda bot, user: "turn-1")
    monkeypatch.setattr(tools, "resolve_user_id", lambda user: "sam")
    monkeypatch.setattr(tools.availability, "configured_providers", lambda kind: ["grok"])
    monkeypatch.setattr(step_pictures, "bot_is_private", lambda bot: bot == "quiet")
    monkeypatch.setattr(tools, "trusted_caller",
                        lambda: SimpleNamespace(bot_id=state.bot, user_id="sam") if state.bot else None)
    return state


def _make(**kw):
    return asyncio.run(tools.generate_image(prompt="on a pier", **kw))


def test_a_selfie_starts_from_the_calling_bots_own_portrait(studio, store):
    store.save("pixel", picture("red"))
    store.save("other", picture("blue"))
    assert _make(use_my_portrait=True)[1]["asset_id"] == ASSET
    sent = studio.service.generate_image.call_args.kwargs["source_image"]
    assert sent == store.get("pixel").data_url()
    assert studio.media.upload.call_args.kwargs["private_bot_id"] is None


def test_a_private_bots_picture_is_marked_as_its_own(studio, store):
    store.save("quiet", picture())
    studio.bot = "quiet"
    _make(use_my_portrait=True)
    _make()
    assert [c.kwargs["private_bot_id"] for c in studio.media.upload.call_args_list] == ["quiet", "quiet"]


def test_a_picture_is_listed_in_studio_and_never_lost_to_that(studio):
    assert _make(aspect_ratio="2:3")[1]["asset_id"] == ASSET
    link = studio.gallery.link_picture.call_args
    assert link.args == (studio.media.upload.return_value,)
    assert link.kwargs == {"prompt": "on a pier", "provider": "grok", "model": "m", "revised_prompt": None,
                           "aspect_ratio": "2:3", "resolution": None, "turn_id": "turn-1", "started_at": ANY}
    studio.gallery.link_picture.side_effect = RuntimeError("database down")
    assert _make()[1]["asset_id"] == ASSET


def test_a_picture_goes_to_the_phone_only_when_the_bot_says_so(studio, store, monkeypatch):
    store.save("pixel", picture())
    push = AsyncMock(return_value="sent")
    monkeypatch.setattr(tools, "push_picture", push)
    assert "phone" not in _make(use_my_portrait=True)[1]
    assert "phone" not in _make(use_my_portrait=True, phone_text="  ")[1]
    push.assert_not_called()
    assert _make(use_my_portrait=True, phone_text=" look! ")[1]["phone"] == "sent"
    push.assert_awaited_once_with("pixel", "look!", ASSET)
    # The picture is kept whatever happens to the notification.
    push.side_effect = RuntimeError("push down")
    made = _make(phone_text="look!")[1]
    assert made["asset_id"] == ASSET and made["phone"].startswith("not sent")
    studio.bot = None
    assert _make(phone_text="look!")[1]["phone"].startswith("not sent")


@pytest.mark.parametrize("bot, args, reason", [
    ("pixel", {"use_my_portrait": True}, "no portrait yet"),
    (None, {"use_my_portrait": True}, "own turn"),
    ("pixel", {"use_my_portrait": True, "reference_asset_id": ASSET}, "not both"),
])
def test_a_selfie_that_cannot_be_made_says_why_without_paying(studio, bot, args, reason):
    studio.bot = bot
    assert reason in _make(**args)[0]["error"]
    studio.service.generate_image.assert_not_called()


@pytest.mark.parametrize("body", [{"error": "Content violates the rules."},
                                  {"error": {"message": "Content violates the rules."}}])
def test_a_refusal_carries_the_providers_words(studio, body):
    response = httpx.Response(400, json=body, request=httpx.Request("POST", "https://api.example/images"))
    studio.service.generate_image.side_effect = httpx.HTTPStatusError("400", request=response.request, response=response)
    assert "Content violates the rules." in _make()[0]["error"]


def test_a_refusal_about_the_api_key_is_not_quoted(studio):
    response = httpx.Response(400, json={"error": "Incorrect API key provided: abcd****wxyz"},
                              request=httpx.Request("POST", "https://api.example/images"))
    studio.service.generate_image.side_effect = httpx.HTTPStatusError("400", request=response.request, response=response)
    error = _make()[0]["error"]
    assert "(error 400)" in error and "wxyz" not in error


def test_another_bot_cannot_open_or_reuse_a_private_picture(studio, monkeypatch):
    studio.media.stat.return_value = SimpleNamespace(
        private_bot_id="quiet", width=8, height=8, original_mime_type="image/png")
    studio.media.read_variant.return_value = (b"x", "image/webp")
    monkeypatch.setattr("llm_bawt.media.get_media_store", lambda: studio.media)
    assert "private bot" in _make(reference_asset_id=ASSET)[0]["error"]
    with pytest.raises(ImageRefError, match="private bot"):
        attachment_tools._read_chat_upload(ASSET)
    studio.bot = "quiet"
    assert attachment_tools._read_chat_upload(ASSET) == (b"x", "image/png")


# --- showing it in the chat -----------------------------------------------


def _events(name, raw):
    executor = SimpleNamespace(execute=lambda call: raw, is_read_only=lambda name: False)
    call = native_call({"id": "c1", "function": {"name": name, "arguments": "{}"}})
    return [e for e in run_round(executor, [call]) if e["event"] != "tool_call"]


def test_a_picture_the_bot_made_is_on_its_card_and_its_reply():
    info = json.dumps({"asset_id": ASSET, "prompt": 'a sign: "asset_id": "ma_' + "1" * 26 + '"',
                       "reference_asset_id": "ma_" + "2" * 26}, indent=2)
    card, reply = _events("generate_image", format_tool_result("generate_image", info))
    assert card["attachments"] == reply["attachments"] == [{"asset_id": ASSET, "kind": "image"}]
    assert reply["event"] == "attachments"


def test_failures_and_other_tools_attach_nothing():
    failed = format_tool_result("generate_image", None, error=f'"asset_id": "{ASSET}"')
    looked_up = format_tool_result("media_lookup", f'"asset_id": "{ASSET}"')
    for events in (_events("generate_image", failed), _events("media_lookup", looked_up)):
        assert len(events) == 1 and "attachments" not in events[0]


@pytest.mark.integration
def test_only_removing_it_or_deleting_the_profile_takes_the_portrait(full_store_db):
    from llm_bawt.bot_purge_execute import execute_bot_purge
    from llm_bawt.bot_purge_preview import preview_bot_purge
    from llm_bawt.runtime_settings import BotProfile, BotProfileStore
    from llm_bawt.schema_bootstrap import bootstrap_full_store
    from llm_bawt.sessions import private_records

    config, engine = full_store_db
    bootstrap_full_store(config, engine)
    profiles_db, portraits = BotProfileStore(config), bot_portraits.BotPortraitStore(engine)
    bots = ("quiet", "hush")
    with Session(engine) as session:
        for slug in bots:
            session.add(BotProfile(slug=slug, name=slug, description="d", system_prompt="p"))
        session.commit()
    with engine.begin() as conn:
        for slug in bots:
            conn.execute(text("INSERT INTO bot_profile_tags (bot_slug, tag_slug) VALUES (:b, 'private')"), {"b": slug})
    for slug in bots:
        portraits.save(slug, picture())
        portraits.save(slug, picture("blue"))
        assert portraits.undo(slug)

    def purge(slug, delete_profile):
        digest = preview_bot_purge(engine, slug, delete_profile=delete_profile)["manifest_digest"]
        execute_bot_purge(engine, slug, manifest_digest=digest, delete_profile=delete_profile)

    private_records.sweep(engine, holds=lambda *_: False, publish=lambda *_: None)
    purge("quiet", False)
    assert all(portraits.exists(slug) for slug in bots)
    purge("quiet", True)
    assert not portraits.exists("quiet") and portraits.exists("hush")
    assert profiles_db.delete("hush")  # the profile alone, its data kept
    assert not portraits.exists("hush")


# --- the bot knowing about it ---------------------------------------------


def _chat_bot(catalog, *, allowlist=None):
    from llm_bawt.integrations.bawthub_mcp.client import McpToolDefinition

    tools_listed = [McpToolDefinition(n, n) for n in catalog]
    bot = SimpleNamespace(
        _web_search_on=lambda: False, web_fetch_client=None, model_lifecycle=None, ha_native_client=None,
        bot_id="pixel", config=None, _db_available=True, bot=SimpleNamespace(uses_tools=True), tool_format="native",
        _prompt_bot_type="chat", model_definition={},
        bawthub_mcp=SimpleNamespace(cached_catalog=lambda: tools_listed, allowlist=allowlist),
        config_resolver=SimpleNamespace(
            resolve_body=lambda key, **k: SimpleNamespace(body=synced_body(key), source="default")))
    for name in ("_has_portrait", "_get_tool_definitions", "_offers_tool", "_lacks_image_provider"):
        setattr(bot, name, getattr(BaseLLMBawt, name).__get__(bot))
    return bot


def _selfie_prompt(bot):
    from llm_bawt.core.prompt_builder import PromptBuilder

    builder = PromptBuilder()
    BaseLLMBawt._sec_selfie_guidance(bot, builder, "hi")
    return builder.build()


PORTRAIT_LINK, KEY_LINK = "(/bots?bot=pixel)", "(/settings/models)"


@pytest.mark.parametrize("portrait", [True, False])
@pytest.mark.parametrize("provider", [True, False])
def test_a_bot_knows_what_a_selfie_still_needs(store, monkeypatch, portrait, provider):
    monkeypatch.setattr("llm_bawt.media.availability.provider_configured", lambda name: provider)
    if portrait:
        store.save("pixel", picture())
    bot = _chat_bot(["bots_list_available", *(["generate_image"] if provider else [])])
    prompt = _selfie_prompt(bot)
    assert ("use_my_portrait=true" in prompt) == (portrait and provider)
    assert (PORTRAIT_LINK in prompt) == (not portrait)
    assert (KEY_LINK in prompt) == (not provider)
    names = [t.name for t in bot._get_tool_definitions()]
    assert ("generate_image" in names) == (portrait and provider)
    # Without a portrait the tool is still there to be searched for.
    assert ("generate_image" in bot.advertised_tools["tool_search_lists"]) == (provider and not portrait)


@pytest.mark.parametrize("change", [
    {"allowlist": frozenset({"bots_list_available"})},  # not a tool this bot may have
    {"tool_format": "none"},
    {"provider": True},  # connected, but the server doesn't offer it to this bot
])
def test_a_bot_that_could_never_send_one_promises_nothing(store, monkeypatch, change):
    monkeypatch.setattr("llm_bawt.media.availability.provider_configured", lambda name: "provider" in change)
    bot = _chat_bot(["bots_list_available"], allowlist=change.get("allowlist"))
    bot.tool_format = change.get("tool_format", "native")
    assert _selfie_prompt(bot) == ""


NO_PORTRAIT, NO_KEY = f"Add a photo on [my profile]{PORTRAIT_LINK}.", f"Add a key in [Settings]{KEY_LINK}."


def _sent(monkeypatch, history, *, tools_offered=("generate_image",)):
    from tests.test_delivery_context_prefix import _chat_bot as context_bot

    bot = context_bot(monkeypatch)
    for name, value in vars(_chat_bot(tools_offered)).items():
        if name != "config_resolver":
            setattr(bot, name, value)
    bot.history_manager = SimpleNamespace(
        build_context_payload=lambda **_: SimpleNamespace(inline_history=list(history)))
    return [m.content for m in BaseLLMBawt._build_context_messages(bot, history[-1].content)][1:]


@pytest.fixture
def ready(store, monkeypatch):
    """Portrait saved at 100, the image provider connected at 200."""
    store.save("pixel", picture())
    with store.engine.begin() as conn:
        conn.execute(text("UPDATE bot_portraits SET updated_at = '1970-01-01 00:01:40'"))
    monkeypatch.setattr("llm_bawt.media.availability.connected_since", lambda media_type: 200.0)


def _setup(portrait, provider):
    note = synced_body("chat.selfie_setup_marker").format(bot_slug="pixel", portrait=portrait, provider=provider)
    assert PORTRAIT_LINK in note and KEY_LINK in note  # or it takes its links back as made up
    return note


def test_a_right_answer_keeps_what_it_was_based_on(ready, monkeypatch):
    first, second = f"{NO_PORTRAIT} {NO_KEY}", NO_KEY
    asked = [Message("user", "hi", timestamp=5), Message("assistant", "hey", timestamp=6),
             Message("user", "selfie?", timestamp=10), Message("assistant", first, timestamp=11),
             Message("user", "added the picture", timestamp=110), Message("assistant", second, timestamp=111)]
    half = ["hi", "hey", _setup("missing", "missing"), "selfie?", first,
            _setup("there", "missing"), "added the picture"]
    assert _sent(monkeypatch, asked[:5], tools_offered=("bots_list_available",)) == half
    asked.append(Message("user", "selfie now?", timestamp=210))
    whole = [*half, second, _setup("there", "connected"), "selfie now?"]
    assert _sent(monkeypatch, asked) == whole
    # They stay where they were on later turns, so the cached prompt keeps matching.
    later = [Message("assistant", "here!", timestamp=211), Message("user", "another?", timestamp=220)]
    assert _sent(monkeypatch, asked + later) == [*whole, "here!", "another?"]


def test_two_pieces_added_between_messages_make_one_note(ready, monkeypatch):
    history = [Message("user", "selfie?", timestamp=10), Message("assistant", NO_PORTRAIT, timestamp=11),
               Message("user", "now?", timestamp=210)]
    assert _sent(monkeypatch, history) == [
        _setup("missing", "missing"), "selfie?", NO_PORTRAIT, _setup("there", "connected"), "now?"]


@pytest.mark.parametrize("history", [
    [("user", "hi", 10), ("assistant", "hey", 11), ("user", "selfie?", 210)],  # never named a missing piece
    [("user", "swap it?", 101), ("assistant", NO_PORTRAIT, 102), ("user", "selfie?", 210)],  # it had one by then
    [("user", "keys?", 210), ("assistant", NO_KEY, 211), ("user", "selfie?", 220)],
    [("user", "selfie?", 10), ("assistant", NO_KEY, 11), ("user", "ok", 90)],  # nothing added yet
])
def test_a_chat_the_setup_did_not_change_gets_no_notes(ready, monkeypatch, history):
    assert _sent(monkeypatch, [Message(role, said, timestamp=at) for role, said, at in history]) == [
        said for _, said, _ in history]


def test_an_image_provider_counts_from_the_first_one_connected(monkeypatch):
    from llm_bawt.media import availability

    records = {"xai": "1970-01-01T00:05:00+00:00", "openai-api": "1970-01-01T00:03:20.500000+00:00"}
    monkeypatch.setattr("llm_bawt.providers.base.CredentialStore", lambda config: SimpleNamespace(
        load=lambda name: SimpleNamespace(connected_at=records[name]) if name in records else None))
    monkeypatch.setattr(availability, "configured_providers", lambda media_type: ["grok", "openai"])
    assert availability.connected_since("image") == 200.5
    del records["openai-api"]  # runs on a key from the environment: nothing says since when
    assert availability.connected_since("image") == 0
    monkeypatch.setattr(availability, "configured_providers", lambda media_type: [])
    assert availability.connected_since("image") is None


def test_a_key_change_lists_the_tools_again_at_once(monkeypatch):
    from llm_bawt.integrations.bawthub_mcp import client as mcp_client
    from llm_bawt.providers.xai import XaiAdapter

    offered = ["bots_list_available"]

    async def listed(self, headers):
        return [SimpleNamespace(name=n, description="", annotations=None) for n in offered]

    monkeypatch.setattr(mcp_client.BawtHubMcpClient, "_list_async", listed)
    client = mcp_client.BawtHubMcpClient(None)
    names = lambda: [t.name for t in client.catalog("turn")]
    assert names() == ["bots_list_available"]
    offered.append("generate_image")
    assert names() == ["bots_list_available"]  # cached

    adapter = XaiAdapter.__new__(XaiAdapter)
    adapter.config = None
    saved = []
    adapter.store = SimpleNamespace(
        available=True, load=lambda _id, connection=None: saved[-1] if saved else None,
        save_in=lambda _conn, record: saved.append(record),
    )
    monkeypatch.setattr("llm_bawt.providers.key_accounts.writing", lambda *_: contextlib.nullcontext())
    monkeypatch.setattr("llm_bawt.providers.key_accounts.key_in_use", lambda *_, **__: None)
    monkeypatch.setattr(adapter, "_probe_with_metadata", lambda key: ("Sam", None, {}), raising=False)
    assert adapter.set_api_key("sample").ok
    assert "generate_image" in names()
    offered.remove("generate_image")
    adapter.disconnect()
    assert "generate_image" not in names()


# --- the same picture stored twice ----------------------------------------


@pytest.mark.parametrize("order", [(None, "quiet", "hush"), ("quiet", None, "hush"), ("hush", "quiet", None)])
def test_the_same_bytes_never_share_a_private_bots_record(tmp_path, order):
    from tests.test_media_store import FakeMediaAssetStore
    from llm_bawt.media.store import MediaStore

    media = MediaStore(root=tmp_path, db=FakeMediaAssetStore())

    def save(owner):
        return media.upload(picture(), "image/png", "tool_generated", "sam", private_bot_id=owner)

    saved = {owner: save(owner) for owner in order}
    assert len({asset.id for asset in saved.values()}) == 3
    assert {owner: asset.private_bot_id for owner, asset in saved.items()} == {o: o for o in order}
    assert {save(owner).id for owner in order} == {asset.id for asset in saved.values()}
    media.delete(saved["quiet"].id)
    for owner in (None, "hush"):  # deleting one copy leaves the others' files
        assert media.read_variant(saved[owner].id, "thumb")


def test_a_bridge_upload_names_its_bot_and_a_private_one_stays_private(monkeypatch):
    from llm_bawt.service.routes import uploads

    media = MagicMock()
    media.upload.side_effect = ValueError("stop here")
    monkeypatch.setattr(uploads, "_store", lambda: media)
    monkeypatch.setattr("llm_bawt.sessions.private_attachments.bot_is_private", lambda bot: bot == "quiet")
    app = FastAPI()
    app.include_router(uploads.router)
    client = TestClient(app)
    for bot in ("quiet", "pixel"):
        client.post(f"/v1/uploads?source=agent_attachment&made_by={bot}", json=_data_url(picture()),
                    headers={"X-Entity-Id": "sam"})
    assert [c.kwargs["private_bot_id"] for c in media.upload.call_args_list] == ["quiet", None]
    # The library lists everything in it, so only the other bot can add to it.
    media.add_to_library.side_effect = ValueError("stop here")
    replies = [client.post(f"/v1/uploads?library=true&made_by={bot}", json=_data_url(picture()),
                           headers={"X-Entity-Id": "sam"}) for bot in ("quiet", "pixel")]
    assert (replies[0].status_code, replies[0].json()["detail"]) == (409, "private_maker")
    assert media.add_to_library.call_count == 1
