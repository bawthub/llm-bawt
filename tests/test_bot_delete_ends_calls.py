"""TASK-3317: deleting a bot ends its open calls and drops it from the registry."""

from types import SimpleNamespace

import httpx
import pytest

from llm_bawt import bots
from llm_bawt.service.routes import settings as settings_routes

SERVICE = SimpleNamespace(config=None)


@pytest.fixture
def voice_backend(monkeypatch):
    calls = []
    # BawtHub's server, which proxies to the voice backend on every install.
    monkeypatch.setattr("llm_bawt.mcp_server.task_api.BASE_URL", "http://bawthub.example:3002/")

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
async def test_delete_posts_end_calls_through_the_voice_proxy(voice_backend):
    # No Home Audio (Cast) setup is needed: the proxy route works on any voice install.
    calls, install = voice_backend
    install(lambda _request: httpx.Response(200, json={"ended": 1}))
    await settings_routes._end_voice_calls(SERVICE, "gone-bot")
    assert [str(c.url) for c in calls] == [
        "http://bawthub.example:3002/api/v1/internal/voice/bots/gone-bot/end-calls"]
    assert calls[0].method == "POST"
    assert calls[0].headers["X-Agent-Cron"] == "bot-delete"


@pytest.mark.asyncio
@pytest.mark.parametrize("handler", [
    lambda _r: httpx.Response(503),
    lambda _r: (_ for _ in ()).throw(httpx.ConnectError("down")),
])
async def test_voice_backend_failure_never_fails_the_delete(voice_backend, handler):
    _, install = voice_backend
    install(handler)
    await settings_routes._end_voice_calls(SERVICE, "gone-bot")


@pytest.fixture
def warm_registry(monkeypatch):
    """A loaded registry holding 'gone' and 'kept'; reloads fail like a DB outage."""
    entries = {slug: SimpleNamespace(slug=slug) for slug in ("gone", "kept")}
    monkeypatch.setattr(bots, "BUILTIN_BOTS", dict(entries))
    monkeypatch.setattr(bots, "_RAW_BOT_DATA", {slug: {} for slug in entries})
    monkeypatch.setattr(bots, "_LOADED", True)
    monkeypatch.setattr(bots, "_FORCE_RELOAD", False)
    monkeypatch.setattr(bots, "_RETRY_AFTER", 0.0)

    def unavailable():
        raise bots.BotRegistryUnavailable("db down")
    monkeypatch.setattr(bots, "_load_db_bot_profiles", unavailable)
    return entries


def test_failed_reload_still_forgets_the_deleted_bot(warm_registry):
    settings_routes._reload_after_delete("gone")
    assert bots.get_bot("gone") is None
    assert bots.get_bot("GONE") is None
    assert bots.get_raw_bot_data("gone") is None
    assert bots.get_bot("kept") is not None  # unrelated bots stay usable


def test_recreated_bot_loads_again_after_a_good_reload(warm_registry, monkeypatch):
    settings_routes._reload_after_delete("gone")
    monkeypatch.setattr(bots, "_load_db_bot_profiles",
                        lambda: {"gone": {}, "kept": {}})
    monkeypatch.setattr(bots, "_bot_from_entry",
                        lambda slug, _data, _type: SimpleNamespace(slug=slug))
    settings_routes._reload_bot_registry()
    assert bots.get_bot("gone") is not None


@pytest.mark.asyncio
async def test_purge_reports_the_bot_to_bawthub(voice_backend):
    # TASK-3403: BawtHub removes its own rows naming the purged bot.
    calls, install = voice_backend
    install(lambda _request: httpx.Response(200, json={"slug": "gone-bot", "removed": {"x": 1}}))
    await settings_routes._remove_bawthub_rows("gone-bot")
    assert [str(c.url) for c in calls] == [
        "http://bawthub.example:3002/api/system/bots/gone-bot/deleted"]
    assert calls[0].method == "POST"
    assert calls[0].headers["X-Agent-Cron"] == "bot-delete"


@pytest.mark.asyncio
@pytest.mark.parametrize("handler", [
    lambda _r: httpx.Response(409, json={"code": "bot_exists"}),
    lambda _r: (_ for _ in ()).throw(httpx.ConnectError("down")),
])
async def test_bawthub_failure_never_fails_the_delete(voice_backend, handler):
    _, install = voice_backend
    install(handler)
    await settings_routes._remove_bawthub_rows("gone-bot")
