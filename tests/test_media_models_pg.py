"""TASK-4127: picture and video models are added, made default and removed without a code change."""

from __future__ import annotations

import asyncio
import base64
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from llm_bawt.media import availability, models
from llm_bawt.media.clients import GrokMediaClient, OpenAIImageClient, media_provider_registry, provider_reason
from llm_bawt.media.db import MediaGenerationStore
from llm_bawt.media.generation_service import MediaGenerationService
from llm_bawt.service.routes import media, media_models
from llm_bawt.service.routes.service_auth import require_service_token
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 16
SEEDED = ["grok-imagine-image-2.0", "gpt-image-2", "grok-imagine-image", "gpt-image-2.6-sunburst",
          "gpt-image-2.6-flare", "grok-imagine-video", "wan2.2-ti2v-5b"]


class Providers:
    """Both companies' APIs, as their model lists answered on 2026-12-25."""

    def __init__(self):
        self.xai = {
            "image": [{"id": "grok-imagine-image-2.0", "aliases": ["grok-imagine-image"], "image_price": 600_000_000,
                       "input_modalities": ["text", "image"]}],
            "video": [{"id": "grok-imagine-video", "input_modalities": ["text", "image"]},
                      {"id": "grok-imagine-video-9", "input_modalities": ["text"]}],
        }
        self.openai = [{"id": "gpt-image-2"}, {"id": "gpt-image-2.6-sunburst"}, {"id": "gpt-image-2.6-flare"},
                       {"id": "gpt-image-9"}, {"id": "gpt-words", "shutdown_date": "2099-01-31"}]
        self.sent: list[httpx.Request] = []
        self.refusal = (404, {"message": "no such picture model"})

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(request)
        path = request.url.path
        if path.endswith("-generation-models"):
            return httpx.Response(200, json={"models": self.xai["video" if "video" in path else "image"]})
        if path.endswith("/models"):
            return httpx.Response(200, json={"data": self.openai})
        if path.endswith("/images/edits") and b"gpt-image-9" in request.content:
            return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(PNG).decode()}]})
        return httpx.Response(self.refusal[0], json={"error": self.refusal[1]})


@pytest.fixture
def rig(private_app_pg, monkeypatch):  # noqa: F811
    gallery = MediaGenerationStore(private_app_pg)
    with gallery.engine.begin() as conn:
        before = conn.execute(text("SELECT * FROM media_models ORDER BY id")).mappings().all()
        conn.execute(text("DELETE FROM media_generations"))
    providers = Providers()

    def client(kind, base):
        made = kind(api_key="test", base_url=base)
        made._client._transport = httpx.MockTransport(providers.answer)
        return made

    clients = {"grok": lambda: client(GrokMediaClient, "https://xai.test/v1"),
               "openai": lambda: client(OpenAIImageClient, "https://openai.test/v1")}
    real = media_provider_registry.create_client
    monkeypatch.setattr(media_provider_registry, "create_client",
                        lambda provider, kind: clients[provider]() if provider in clients else real(provider, kind))
    keyed = {"grok", "openai"}
    monkeypatch.setattr(availability, "provider_configured", lambda p: p in keyed or p == "local-video")
    monkeypatch.setattr(models, "Config", lambda: private_app_pg)
    monkeypatch.setattr(models, "_last_asked", {})
    monkeypatch.setattr(OpenAIImageClient, "record_spend", AsyncMock())
    monkeypatch.setattr(GrokMediaClient, "record_spend", AsyncMock())
    monkeypatch.setattr(media, "_get_store", lambda: gallery)
    monkeypatch.setattr(media, "_video_clients", {})
    monkeypatch.setattr(media, "signed_bot", lambda request: None)
    monkeypatch.setattr(media, "web_user", lambda request: "sam")
    events = AsyncMock()
    monkeypatch.setattr(media_models, "get_service",
                        lambda: SimpleNamespace(_redis_subscriber=SimpleNamespace(publish_global_config_event=events)))
    app = FastAPI()
    app.include_router(media.router)
    app.dependency_overrides[require_service_token] = lambda: None
    yield SimpleNamespace(api=TestClient(app), store=models.MediaModelStore(), providers=providers, keyed=keyed,
                          events=events, engine=gallery.engine)
    with gallery.engine.begin() as conn:
        conn.execute(text("DELETE FROM media_models WHERE NOT id = ANY(:ids)"), {"ids": [r["id"] for r in before]})
        conn.execute(text("UPDATE media_models SET is_default = false, added_at = now(), gone_at = NULL,"
                          " shutdown_date = NULL, checked_at = NULL, price_usd = NULL"))


def named(library, model_id):
    return next(m for m in library["models"] if m["model_id"] == model_id)


def add(rig, kind, provider, model_id, **more):
    return rig.api.post("/v1/media/models", json={"kind": kind, "provider": provider, "model_id": model_id, **more})


def test_an_install_keeps_the_models_it_had_and_the_first_with_a_key_is_the_default(rig):
    assert [m.model_id for m in rig.store.rows()] == SEEDED
    assert rig.store.pick("image").model_id == "grok-imagine-image-2.0"
    rig.keyed.discard("grok")
    assert rig.store.pick("image").model_id == "gpt-image-2"
    assert rig.store.pick("video").model_id == "wan2.2-ti2v-5b"


def test_add_set_default_use_and_remove_a_model_the_code_never_names(rig):
    added = add(rig, "video", "grok", "grok-imagine-video-9", make_default=True)
    assert added.status_code == 200, added.text
    new = named(added.json(), "grok-imagine-video-9")
    assert new["display_name"] == "Grok Imagine Video 9" and new["image_input"] is False
    assert added.json()["defaults"]["video"] == new["id"]
    sent = rig.events.await_args.args[0]
    assert sent == {"_type": "media_models_changed", **added.json()}, "the event carries the library itself"

    service = MediaGenerationService()
    asked = {"media_type": "video", "model": None, "aspect_ratio": None, "resolution": None}
    assert service.resolve_request(provider=None, **asked)[0].model_id == "grok-imagine-video-9"
    with pytest.raises(ValueError, match="can't use a reference image"):
        service.resolve_request(provider=None, has_source_image=True, **asked)
    listing = rig.api.get("/v1/media/providers?media_type=video").json()
    grok = next(p for p in listing["providers"] if p["provider"] == "grok")
    assert listing["default_provider"] == "grok" and grok["default_models"]["video"] == "grok-imagine-video-9"

    url = f"/v1/media/models/{new['id']}"
    refused = rig.api.delete(url)
    assert refused.status_code == 409 and "Pick another default" in refused.json()["detail"]
    old = named(added.json(), "grok-imagine-video")["id"]
    assert rig.api.patch(f"/v1/media/models/{old}", json={"is_default": True}).json()["defaults"]["video"] == old
    left = rig.api.delete(url)
    assert left.status_code == 200 and all(m["id"] != new["id"] for m in left.json()["models"])
    with pytest.raises(ValueError, match="is not one of your video models"):
        rig.store.pick("video", model="grok-imagine-video-9")


def test_an_openai_model_needs_one_passed_test_picture_and_only_one(rig):
    ref = {"kind": "image", "provider": "openai", "model_id": "gpt-image-9"}
    assert add(rig, **ref).status_code == 409
    passed = rig.api.post("/v1/media/models/test", json=ref).json()
    assert passed["ok"] and passed["sample"].startswith("data:image/png") and passed["result"].startswith("data:image/png")
    assert "gpt-image-9" not in [m.model_id for m in rig.store.rows()], "a test adds nothing"
    new = named(add(rig, **ref).json(), "gpt-image-9")
    assert new["image_input"] is True and new["seconds"] is not None
    assert rig.api.delete(f"/v1/media/models/{new['id']}").status_code == 200
    offered = rig.api.get("/v1/media/models/available?provider=openai&kind=image").json()
    row = named(offered, "gpt-image-9")
    assert row["proven"] and not row["added"]
    assert add(rig, **ref).status_code == 200


def test_a_model_that_makes_no_picture_is_not_added(rig):
    ref = {"kind": "image", "provider": "openai", "model_id": "gpt-words"}
    failed = rig.api.post("/v1/media/models/test", json=ref).json()
    assert failed["ok"] is False and "the provider doesn't offer it to this API key" in failed["message"]
    assert failed["message"].endswith("Nothing was added.")
    assert add(rig, **ref).status_code == 409
    assert add(rig, "image", "openai", "made-up").status_code == 404


def test_a_default_missing_from_the_list_is_warned_about_and_still_tried(rig):
    first = rig.store.pick("image")
    rig.store.change(first.id, make_default=True)
    rig.providers.xai["image"] = [{"id": "something-else"}]
    assert rig.api.get("/v1/media/models").status_code == 200  # asks the provider after replying
    library = rig.events.await_args.args[0]
    assert named(library, first.model_id)["gone"] is True and library["defaults"]["image"] == first.id
    assert rig.store.pick("image").id == first.id, "an incomplete list stops nothing"
    listing = rig.api.get("/v1/media/providers?media_type=image").json()
    grok = next(p for p in listing["providers"] if p["provider"] == "grok")
    assert grok["default_models"]["image"] == first.model_id


def test_a_model_past_its_shutdown_date_is_refused_and_cannot_be_the_default(rig):
    first = rig.store.pick("image")
    rig.store.change(first.id, make_default=True)
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE media_models SET shutdown_date = '2026-01-01' WHERE id = :id"), {"id": first.id})
    with pytest.raises(models.MediaModelGone, match="xAI no longer offers Grok Imagine Image 2.0. Pick another picture"):
        rig.store.pick("image")
    again = rig.api.patch(f"/v1/media/models/{first.id}", json={"display_name": "Mine", "is_default": True})
    assert again.status_code == 410
    assert rig.store.get(first.id).display_name == "Grok Imagine Image 2.0", "a refused change saves no part of itself"


def test_adding_as_default_saves_both_or_neither(rig, monkeypatch):
    def broken(self, conn, row_id):
        raise models.MediaModelGone("no")

    monkeypatch.setattr(models.MediaModelStore, "_make_default", broken)
    assert add(rig, "video", "grok", "grok-imagine-video-9", make_default=True).status_code == 410
    assert "grok-imagine-video-9" not in [m.model_id for m in rig.store.rows()]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429, 500])
def test_the_providers_own_error_text_is_never_shown(rig, monkeypatch, status):
    rig.providers.refusal = (status, {"message": "Incorrect API key provided: abcd****wxyz"})
    ref = {"kind": "image", "provider": "openai", "model_id": "gpt-words"}
    failed = rig.api.post("/v1/media/models/test", json=ref).json()
    assert f"(error {status})" in failed["message"] and "wxyz" not in failed["message"]
    monkeypatch.setattr(rig.providers, "answer",
                        lambda request: httpx.Response(status, json={"error": rig.providers.refusal[1]}))
    listing = rig.api.get("/v1/media/models/available?provider=openai&kind=image")
    assert listing.status_code == 502 and f"(error {status})" in listing.text and "wxyz" not in listing.text


def test_a_safety_refusal_is_not_taken_for_a_dropped_model(rig):
    chosen = next(m for m in rig.store.rows() if m.model_id == "gpt-image-2")
    rig.providers.openai = [{"id": "gpt-image-9"}]
    refused = httpx.HTTPStatusError("no", request=httpx.Request("POST", "https://openai.test"), response=httpx.Response(
        400, json={"error": {"code": "moderation_blocked", "message": "secret"}}))
    asyncio.run(models.raise_if_dropped(chosen, refused))
    assert rig.providers.sent == []
    assert provider_reason(refused) == "the provider's safety check blocked it (error 400)"


def test_a_generation_refused_because_the_model_is_gone_leaves_no_failed_picture(rig):
    rig.providers.openai = [m for m in rig.providers.openai if m["id"] != "gpt-image-2"]
    made = rig.api.post("/v1/media/generations", json={
        "media_type": "image", "prompt": "a pier", "provider": "openai", "model": "gpt-image-2"})
    assert made.status_code == 400 and "OpenAI no longer offers GPT Image 2" in made.json()["detail"]
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM media_generations")).scalar_one() == 0


@pytest.mark.parametrize("kind, provider, model, refusal, shown", [
    ("image", "openai", "gpt-image-2", (400, {"code": "moderation_blocked", "message": "Request req_1 was rejected"}),
     "The provider's safety check blocked it (error 400)."),
    ("image", "grok", "grok-imagine-image-2.0", (400, "The prompt is too long"),
     "The provider refused it (400): The prompt is too long."),
    ("video", "grok", "grok-imagine-video", (400, "The prompt is too long."),
     "The provider refused it (400): The prompt is too long."),
    ("image", "openai", "gpt-image-2", (400, {"message": "Incorrect API key provided: abcd****wxyz"}),
     "The provider didn't accept the request (error 400)."),
    ("image", "openai", "gpt-image-2", (500, {"message": "oops"}), "The provider had a problem (error 500)."),
])
def test_a_refused_generation_says_why_in_plain_words(rig, kind, provider, model, refusal, shown):
    rig.providers.refusal = refusal
    made = rig.api.post("/v1/media/generations", json={
        "media_type": kind, "prompt": "a pier", "provider": provider, "model": model}).json()
    assert (made["status"], made["error"]) == ("failed", shown)


def test_the_provider_list_fills_price_and_shutdown_date_and_an_alias_counts(rig):
    rig.providers.openai[0]["shutdown_date"] = (date.today() + timedelta(days=30)).isoformat()
    assert asyncio.run(models.refresh_stale(rig.store.rows())) is True
    by_name = {m.model_id: m for m in rig.store.rows()}
    assert by_name["grok-imagine-image-2.0"].price_usd == 0.06
    assert not by_name["grok-imagine-image"].gone, "xAI lists it as another name"
    assert by_name["gpt-image-2"].shutdown_date and not by_name["gpt-image-2"].gone
    rig.providers.sent.clear()
    assert asyncio.run(models.refresh_stale(rig.store.rows())) is False and rig.providers.sent == []


def test_a_dated_snapshot_costs_what_its_model_costs(rig):
    rates = rig.store.token_rates("openai", "gpt-image-2")
    assert rates and rig.store.token_rates("openai", "gpt-image-2-2026-04-21") == rates
    assert rig.store.token_rates("openai", "gpt-image-7-2026-04-21") is None


def test_two_defaults_for_one_kind_are_impossible(rig):
    from sqlalchemy.exc import IntegrityError

    with pytest.raises(IntegrityError), rig.engine.begin() as conn:
        conn.execute(text("UPDATE media_models SET is_default = true WHERE kind = 'image'"))
