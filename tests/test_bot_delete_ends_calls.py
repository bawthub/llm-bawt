"""TASK-3317: deleting a bot ends its open calls on the voice backend."""

from types import SimpleNamespace

import httpx
import pytest

from llm_bawt.integrations import home_audio
from llm_bawt.service.routes import settings as settings_routes

SERVICE = SimpleNamespace(config=None)


@pytest.fixture
def voice_backend(monkeypatch):
    calls = []
    monkeypatch.setattr(home_audio.HomeAudioSettings, "load",
                        classmethod(lambda cls, _config: cls(tts_url="http://voice.example:8000/")))

    def install(handler):
        def transport_client(*_a, **_kw):
            def record(request):
                calls.append(request)
                return handler(request)
            return real_client(transport=httpx.MockTransport(record))
        monkeypatch.setattr(httpx, "AsyncClient", transport_client)

    real_client = httpx.AsyncClient
    return calls, install


@pytest.mark.asyncio
async def test_delete_posts_end_calls_for_the_bot(voice_backend):
    calls, install = voice_backend
    install(lambda _request: httpx.Response(200, json={"ended": 1}))
    await settings_routes._end_voice_calls(SERVICE, "gone-bot")
    assert [str(c.url) for c in calls] == [
        "http://voice.example:8000/v1/internal/voice/bots/gone-bot/end-calls"]
    assert calls[0].method == "POST"


@pytest.mark.asyncio
@pytest.mark.parametrize("handler", [
    lambda _r: httpx.Response(503),
    lambda _r: (_ for _ in ()).throw(httpx.ConnectError("down")),
])
async def test_voice_backend_failure_never_fails_the_delete(voice_backend, handler):
    _, install = voice_backend
    install(handler)
    await settings_routes._end_voice_calls(SERVICE, "gone-bot")


@pytest.mark.asyncio
async def test_unconfigured_voice_backend_is_skipped(monkeypatch):
    def unconfigured(cls, _config):
        raise ValueError("home audio is not configured")
    monkeypatch.setattr(home_audio.HomeAudioSettings, "load", classmethod(unconfigured))
    await settings_routes._end_voice_calls(SERVICE, "gone-bot")
