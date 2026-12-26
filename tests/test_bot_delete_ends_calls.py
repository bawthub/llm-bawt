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
    monkeypatch.setenv("LLM_BAWT_TASK_API_URL", "http://bawthub.example:3002/")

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
async def test_a_bot_made_private_ends_only_non_admin_calls(voice_backend):
    calls, install = voice_backend
    install(lambda _request: httpx.Response(200, json={"ended": 1}))
    await settings_routes._end_voice_calls(SERVICE, "sample-bot", now_private=True)
    assert [str(c.url) for c in calls] == [
        "http://bawthub.example:3002/api/v1/internal/voice/bots/sample-bot/end-calls?now_private=true"]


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


BEFORE = "2026-12-17T16:00:00+00:00"


@pytest.mark.asyncio
async def test_purge_reports_the_bot_to_bawthub(voice_backend):
    # TASK-3403: BawtHub removes its own rows naming the purged bot, from before the delete.
    calls, install = voice_backend
    install(lambda _request: httpx.Response(200, json={"slug": "gone-bot", "removed": {"x": 1}}))
    result = await settings_routes._remove_bawthub_rows("gone-bot", BEFORE)
    assert result == {"status": "done", "removed": {"x": 1}}
    assert len(calls) == 1
    assert calls[0].method == "POST"
    assert calls[0].url.path == "/api/system/bots/gone-bot/deleted"
    assert calls[0].url.params["before"] == BEFORE
    assert calls[0].headers["X-Agent-Cron"] == "bot-delete"


@pytest.mark.asyncio
async def test_profile_only_delete_asks_bawthub_to_unassign_open_cards(voice_backend, monkeypatch):
    # TASK-3536: keep_data=1 tells BawtHub to keep the data and only unassign open cards.
    monkeypatch.setattr(settings_routes, "_BAWTHUB_CLEANUP_DELAYS", (0.0,))
    calls, install = voice_backend
    install(lambda _r: httpx.Response(503))
    result = await settings_routes._remove_bawthub_rows("gone-bot", BEFORE, keep_data=True)
    assert calls[0].url.params["keep_data"] == "1"
    assert result["retry"].endswith("&keep_data=true")


@pytest.mark.asyncio
async def test_a_transient_bawthub_failure_is_retried(voice_backend, monkeypatch):
    monkeypatch.setattr(settings_routes, "_BAWTHUB_CLEANUP_DELAYS", (0.0, 0.0, 0.0))
    calls, install = voice_backend
    answers = iter([httpx.Response(503), httpx.Response(200, json={"removed": {}})])
    install(lambda _r: next(answers))
    assert (await settings_routes._remove_bawthub_rows("gone-bot", BEFORE))["status"] == "done"
    assert len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("handler, attempts", [
    (lambda _r: httpx.Response(409, json={"code": "bot_exists"}), 1),  # final, not retried
    (lambda _r: (_ for _ in ()).throw(httpx.ConnectError("down")), 3),
])
async def test_bawthub_failure_is_reported_never_raised(voice_backend, monkeypatch, handler, attempts):
    monkeypatch.setattr(settings_routes, "_BAWTHUB_CLEANUP_DELAYS", (0.0, 0.0, 0.0))
    calls, install = voice_backend
    install(handler)
    result = await settings_routes._remove_bawthub_rows("gone-bot", BEFORE)
    assert result["status"] == "failed"
    assert result["retry"] == "POST /v1/bots/gone-bot/bawthub-cleanup?before=2026-12-17T16%3A00%3A00%2B00%3A00"
    assert len(calls) == attempts
