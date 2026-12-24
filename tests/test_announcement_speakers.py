"""TASK-3818: choosing announcement speakers on the Home Assistant page. Fake homes only."""
from __future__ import annotations

import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.api_auth import playback
from llm_bawt.integrations import home_audio
from llm_bawt.integrations.home_audio import HomeAudioSettings
from llm_bawt.mcp_server import home_audio_tools as tools
from llm_bawt.service.routes import integrations as routes
from llm_bawt.service.routes import uploads
from llm_bawt.service.routes.service_auth import require_service_token
from tests.test_ha_credentials import forms, store  # noqa: F401  (fixtures)

KITCHEN, STUDY, OLD = "media_player.kitchen", "media_player.study", "media_player.old_radio"
CONFIG = SimpleNamespace(PUBLIC_ORIGIN="https://hub.example", VOICE_URL="http://voice-backend:80")


def player(entity_id, name, features=512, state="idle"):
    return {"entity_id": entity_id, "state": state,
            "attributes": {"friendly_name": name, "supported_features": features}}


@pytest.fixture
def home(monkeypatch, store, forms):  # noqa: F811
    """A connected fake Home Assistant; ``answer`` is what it replies."""
    fake = SimpleNamespace(seen=[], answer=lambda: httpx.Response(200, json=[
        player(STUDY, "Study"), player(KITCHEN, "Kitchen", state="unavailable"),
        player(OLD, "Old radio", features=1), {"entity_id": "light.hall", "state": "on"}]))

    def respond(request):
        fake.seen.append((request.method, request.url.path))
        return fake.answer()

    real = httpx.AsyncClient
    monkeypatch.setattr(routes.httpx, "AsyncClient", lambda **_: real(transport=httpx.MockTransport(respond)))
    monkeypatch.setattr(home_audio, "RuntimeSettingsStore", lambda config: store._store)
    monkeypatch.setattr(routes, "get_service", lambda: SimpleNamespace(config=CONFIG))
    monkeypatch.setattr(routes, "CredentialIntegrations", lambda config: forms)
    forms.configure("home-assistant", {"url": "https://ha.example", "token": "fixture-token"})
    fake.setting = lambda: store._store.get_value("global", "*", "home_audio")
    fake.store_setting = lambda value: store._store.set_value("global", "*", "home_audio", value)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[require_service_token] = lambda: None
    fake.client = TestClient(app)
    fake.get = lambda: fake.client.get("/v1/integrations/home-assistant/speakers").json()
    fake.put = lambda *targets: fake.client.put("/v1/integrations/home-assistant/speakers",
                                                json={"targets": list(targets), "home": fake.home})
    fake.home = "https://ha.example"
    fake.connect = lambda url: fake.client.put("/v1/integrations/home-assistant/credentials",
                                               json={"values": {"url": url, "token": "fixture-token-2"}})
    return fake


def test_lists_compatible_players_and_allows_none_by_default(home):
    body = home.get()
    assert body == {"home": "https://ha.example", "allowed": [], "error": None, "problem": None, "speakers": [
        {"entity_id": KITCHEN, "name": "Kitchen", "available": False},
        {"entity_id": STUDY, "name": "Study", "available": True}]}
    assert home.setting() is None and home.seen == [("GET", "/api/states")]


def test_saved_choice_turns_announcements_on_with_automatic_addresses(home):
    assert home.put(STUDY).json()["allowed"] == [STUDY]
    settings = HomeAudioSettings.load(CONFIG).require_ready(CONFIG)
    assert (settings.targets, settings.tts_url, settings.media_base_url) == (
        (STUDY,), "http://voice-backend:80", "https://hub.example")
    assert all(method == "GET" for method, _ in home.seen)  # nothing was played


def test_clearing_the_last_speaker_turns_announcements_off(home):
    home.put(STUDY)
    assert home.put().json()["allowed"] == []
    with pytest.raises(ValueError, match="Announcement speakers and save"):
        HomeAudioSettings.load(CONFIG).require_ready(CONFIG)


def test_custom_addresses_survive_saving_and_turning_off(home):
    home.store_setting({"tts_url": "http://tts.example/api", "media_base_url": "http://media.example", "targets": [STUDY]})
    home.put()
    settings = HomeAudioSettings.load(CONFIG)
    # The GPU handoff reads the voice address from here too, so off must not lose it.
    assert settings.voice_url() == "http://tts.example/api"
    assert settings.media_base_url == "http://media.example" and settings.targets == ()


@pytest.mark.parametrize("target", [OLD, "media_player.elsewhere", "light.hall"])
def test_only_a_compatible_player_in_this_home_can_be_added(home, target):
    response = home.put(STUDY, target)
    assert (response.status_code, response.json()["detail"]) == (400, "unknown_speaker")
    assert home.setting() is None


@pytest.mark.parametrize("answer, code", [
    (lambda: httpx.Response(401), "ha_token_rejected"),
    (lambda: httpx.Response(502), "ha_unreachable"),
    (lambda: httpx.Response(200, text="not json"), "ha_unreachable"),
])
def test_a_failed_lookup_keeps_the_choice_and_still_allows_removal(home, answer, code):
    home.put(STUDY, KITCHEN)
    home.answer = answer
    body = home.get()
    assert body["error"] == code and body["allowed"] == [STUDY, KITCHEN]
    assert all(s["available"] is False for s in body["speakers"]) and len(body["speakers"]) == 2
    assert home.put(STUDY).json()["allowed"] == [STUDY]
    assert home.put(STUDY, KITCHEN).status_code == 400


def test_a_speaker_missing_from_home_assistant_stays_listed_until_removed(home):
    home.put(STUDY)
    home.answer = lambda: httpx.Response(200, json=[])
    assert home.get()["speakers"] == [{"entity_id": STUDY, "name": STUDY, "available": False}]


@pytest.mark.parametrize("older", [False, True])
def test_a_different_home_starts_with_no_speakers(home, older):
    if older:  # saved before choices named their home
        home.store_setting({"targets": [STUDY]})
        assert home.get()["allowed"] == [STUDY]
    else:
        home.put(STUDY)
    assert home.connect("https://other-home.example").status_code == 200
    assert home.get()["allowed"] == []


def test_an_older_choice_whose_home_is_unknown_needs_a_fresh_one(home, forms):  # noqa: F811
    forms.disconnect("home-assistant")  # before the upgrade, so nothing noted the home
    home.store_setting({"tts_url": "http://tts.example", "targets": [STUDY]})
    home.connect("https://ha.example")
    assert home.get()["allowed"] == []
    assert home.put(STUDY).json()["allowed"] == [STUDY]
    assert home.setting()["tts_url"] == "http://tts.example"


def test_a_choice_from_an_outdated_page_is_refused(home):
    home.connect("https://other-home.example")
    response = home.put(STUDY)  # the page still showed the first home's speakers
    assert (response.status_code, response.json()["detail"]) == (400, "ha_changed")
    assert home.setting() is None


def test_switching_homes_while_a_choice_is_checked_saves_nothing(home, forms):  # noqa: F811
    listed = home.answer

    def switch_then_answer():
        forms.configure("home-assistant", {"url": "https://other-home.example", "token": "fixture-token-2"})
        return listed()

    home.answer = switch_then_answer
    assert home.put(STUDY).json()["detail"] == "ha_changed"
    assert home.setting() is None


@pytest.mark.anyio
@pytest.mark.parametrize("older", [False, True])
async def test_a_running_announcement_never_follows_to_a_different_home(home, forms, older):  # noqa: F811
    if older:
        home.store_setting({"targets": [STUDY]})
    else:
        home.put(STUDY)
    settings = HomeAudioSettings.load(CONFIG)
    home.connect("https://other-home.example")
    home.seen.clear()
    async with routes.httpx.AsyncClient() as http:
        client = home_audio.HomeAudioClient(CONFIG, settings, http)
        for call in (client.state(STUDY), client.play(STUDY, "https://hub.example/clip")):
            with pytest.raises(home_audio.HomeChangedError):
                await call
    assert home.seen == []


def test_disconnecting_stops_announcements_and_reconnecting_the_same_home_restores_them(home):
    home.store_setting({"targets": [STUDY]})
    home.client.delete("/v1/integrations/home-assistant")
    assert home.get()["allowed"] == [] and home.get()["error"] == "ha_not_connected"
    home.connect("https://ha.example")
    assert home.get()["allowed"] == [STUDY]


@pytest.mark.parametrize("config, words", [
    (SimpleNamespace(PUBLIC_ORIGIN="http://localhost:3000", VOICE_URL="http://voice"), "only works on the computer"),
    (SimpleNamespace(PUBLIC_ORIGIN="", VOICE_URL="http://voice"), "no address speakers can reach"),
    (SimpleNamespace(PUBLIC_ORIGIN="https://hub.example", VOICE_URL=""), "Voice is turned off"),
])
def test_an_install_speakers_cannot_reach_says_so(home, monkeypatch, config, words):
    monkeypatch.setattr(routes, "get_service", lambda: SimpleNamespace(config=config))
    assert words in home.get()["problem"]
    home.put(STUDY)
    with pytest.raises(ValueError, match=words):
        HomeAudioSettings.load(config).require_ready(config)


@pytest.mark.anyio
async def test_tools_point_at_the_page_not_at_a_runtime_setting(home, monkeypatch):
    monkeypatch.setattr(tools, "Config", lambda: CONFIG)
    for call in (tools.home_audio_devices(), tools.home_audio_enqueue(STUDY, "sample", "key", text="hi")):
        with pytest.raises(ValueError) as caught:
            await call
        assert "https://hub.example/settings/integrations/home-assistant" in str(caught.value)
        assert "runtime" not in str(caught.value)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_a_signed_link_is_checked_in_every_auth_mode(monkeypatch):
    monkeypatch.setattr(playback, "_root", lambda: b"k" * 32)
    monkeypatch.setattr(uploads, "_serve_variant", lambda *a, **k: uploads.Response(b"audio"))
    app = FastAPI()  # no auth middleware at all, as with api auth off
    app.include_router(uploads.router)
    client = TestClient(app)
    soon = int(time.time()) + 60
    good = playback.query("asset", "job", soon)
    assert client.get(f"/v1/uploads/asset?{good}").status_code == 200
    assert client.get("/v1/uploads/asset").status_code == 200
    for path in (f"/v1/uploads/other?{good}", f"/v1/uploads/asset?v=job&exp={soon}&sig=nope",
                 "/v1/uploads/asset?sig=", f"/v1/uploads/asset?{playback.query('asset', 'job', 1)}"):
        assert client.get(path).status_code == 403
