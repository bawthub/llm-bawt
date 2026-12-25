"""Bring-your-own-key image providers: off until a key exists, with a Settings hint."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from llm_bawt.media.clients import grok_media, openai_images
from llm_bawt.media import availability
from llm_bawt.media.clients.local_video import LocalVideoClient
from llm_bawt.providers import api_key
from llm_bawt.service.routes import media
from tests.media_library import Library, STOCK, stock_library  # noqa: F401  (pytest fixture)

REACHABLE = LocalVideoClient.reachable  # the real check; the fixture below replaces it


def _stored(monkeypatch, *connected: str):
    """Stored keys exist only for ``connected`` (availability reads the store directly)."""
    monkeypatch.setattr(api_key, "resolve_stored_api_key",
                        lambda _c, provider_id, *a, **k: "k" if provider_id in connected else None)


@pytest.fixture
def keyless(monkeypatch):
    monkeypatch.setattr(grok_media, "resolve_media_api_key", lambda *a, **k: "")
    monkeypatch.setattr(openai_images, "resolve_media_api_key", lambda *a, **k: "")
    _stored(monkeypatch)


@pytest.mark.parametrize("client_cls", [grok_media.GrokMediaClient, openai_images.OpenAIImageClient])
def test_keyless_generate_raises_settings_hint(keyless, client_cls):
    with pytest.raises(RuntimeError, match="Settings"):
        asyncio.run(client_cls().generate("x", "image", "m"))


def test_a_key_connected_later_reaches_the_client_studio_already_holds(monkeypatch):
    current, sent = {"key": ""}, []
    monkeypatch.setattr(grok_media, "resolve_media_api_key", lambda *a, **k: current["key"])

    def reply(request):
        sent.append(request.headers["Authorization"])
        return httpx.Response(200, json={"request_id": "job", "status": "pending"})

    async def scenario():
        client = grok_media.GrokMediaClient()
        client._client._transport = httpx.MockTransport(reply)
        with pytest.raises(RuntimeError, match="Settings"):
            await client.generate("x", "video", "m")
        for current["key"] in ("first", "rotated"):
            await client.generate("x", "video", "m")

    asyncio.run(scenario())
    assert sent == ["Bearer first", "Bearer rotated"]


def _local_video(monkeypatch, running):
    async def reachable(self, timeout=1.5):
        return running
    monkeypatch.setattr(LocalVideoClient, "reachable", reachable)


@pytest.fixture(autouse=True)
def local_video_running(monkeypatch, stock_library):  # noqa: F811
    _local_video(monkeypatch, True)


def test_local_video_without_its_gpu_service_is_off(keyless, monkeypatch):
    _local_video(monkeypatch, False)
    listing = asyncio.run(media.list_media_providers("video"))
    local = next(p for p in listing.providers if p.provider == "local-video")
    assert local.configured is False and "GPU" in local.unavailable_reason
    assert listing.default_provider != "local-video", "a new install never opens on a model it can't run"


def test_local_video_reachable_follows_the_port():
    async def check():
        server = await asyncio.start_server(lambda _r, w: w.close(), "127.0.0.1", 0)
        client = LocalVideoClient(f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        up = await REACHABLE(client)
        server.close()
        await server.wait_closed()
        down = await REACHABLE(client)
        await client.close()
        return up, down
    assert asyncio.run(check()) == (True, False)


def test_provider_list_reports_keyless_byok_providers_off(keyless):
    providers = asyncio.run(media.list_media_providers(None)).providers
    configured = {p.provider: p.configured for p in providers}
    assert configured["grok"] is False and configured["openai"] is False
    # Providers that need no key stay on.
    assert all(configured[p] for p in configured if p not in ("grok", "openai"))


def test_provider_list_reports_keyed_provider_on(monkeypatch):
    _stored(monkeypatch, "xai")
    configured = {p.provider: p.configured for p in asyncio.run(media.list_media_providers(None)).providers}
    assert configured["grok"] is True and configured["openai"] is False


# TASK-3682: the provider list says why a provider is off, bots don't get
# generate_image without an image key, and the tool says why if called anyway.

# Load the server first: it registers media_generation_tools itself, and
# importing that module first loops back through attachment_tools.
from llm_bawt.mcp_server import server as _server  # noqa: E402,F401
from llm_bawt.mcp_server import catalog, media_generation_tools  # noqa: E402


_keys = _stored


def test_provider_list_gives_reason_and_a_ready_default(monkeypatch):
    _keys(monkeypatch, "openai-api")
    listing = asyncio.run(media.list_media_providers(None))
    by_id = {p.provider: p for p in listing.providers}
    assert by_id["grok"].unavailable_reason == "Needs an xAI key. Add one in Settings → Models (/settings/models)."
    assert by_id["openai"].unavailable_reason is None and by_id["openai"].configured
    assert listing.default_provider == "openai", "the default is a provider that can run"


def test_generate_image_is_listed_only_with_an_image_key(monkeypatch):
    monkeypatch.setattr(catalog, "SETUP_GATED_TOOLS", {"generate_image": catalog._image_generation_ready})
    _keys(monkeypatch)
    assert asyncio.run(catalog.unavailable_setup_tools()) == {"generate_image"}
    _keys(monkeypatch, "xai")
    assert asyncio.run(catalog.unavailable_setup_tools()) == frozenset()


def test_setup_check_failure_keeps_the_tool_listed(monkeypatch):
    def broken():
        raise RuntimeError("db down")
    monkeypatch.setattr(catalog, "SETUP_GATED_TOOLS", {"generate_image": broken})
    assert asyncio.run(catalog.unavailable_setup_tools()) == frozenset()


def test_store_outage_keeps_image_generation_on(monkeypatch):
    """A failed key lookup is not a missing key: the tool stays listed, no false reason."""
    from llm_bawt.providers.connection_secrets import ConnectionUnavailable

    def down(*_a, **_k):
        raise ConnectionUnavailable("store_unavailable")
    monkeypatch.setattr(api_key, "resolve_stored_api_key", down)
    monkeypatch.setattr(catalog, "SETUP_GATED_TOOLS", {"generate_image": catalog._image_generation_ready})
    assert asyncio.run(catalog.unavailable_setup_tools()) == frozenset()
    assert availability.unavailable_reason("grok") is None


def test_disconnected_key_counts_as_missing(monkeypatch):
    from llm_bawt.providers.connection_secrets import ConnectionUnavailable

    def disconnected(*_a, **_k):
        raise ConnectionUnavailable("not_connected")
    monkeypatch.setattr(api_key, "resolve_stored_api_key", disconnected)
    assert availability.unavailable_reason("grok").startswith("Needs an xAI key.")


def test_generate_image_without_a_key_says_why_and_does_not_generate(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock
    service = MagicMock(generate_image=AsyncMock(), library=lambda: Library(*STOCK))
    monkeypatch.setattr(media_generation_tools, "_generation_service", service)
    monkeypatch.setattr(media_generation_tools, "resolve_user_id", lambda _u: "user")
    monkeypatch.setattr(media_generation_tools, "get_media_store", MagicMock())
    _keys(monkeypatch)
    result = asyncio.run(media_generation_tools.generate_image(prompt="a dog"))
    assert "xAI key or an OpenAI API key" in result[0]["error"]
    _keys(monkeypatch, "openai-api")
    result = asyncio.run(media_generation_tools.generate_image(prompt="a dog", provider="grok"))
    assert result[0]["error"].startswith("Needs an xAI key.") and "openai" in result[0]["error"]
    service.generate_image.assert_not_called()


def test_generate_image_defaults_to_the_provider_with_a_key(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock
    service = MagicMock(generate_image=AsyncMock(side_effect=RuntimeError("stop")),
                        library=lambda: Library(*STOCK))
    monkeypatch.setattr(media_generation_tools, "_generation_service", service)
    monkeypatch.setattr(media_generation_tools, "resolve_user_id", lambda _u: "user")
    monkeypatch.setattr(media_generation_tools, "get_media_store", MagicMock())
    _keys(monkeypatch, "openai-api")
    asyncio.run(media_generation_tools.generate_image(prompt="a dog"))
    assert service.generate_image.call_args.kwargs["provider"] == "openai"
