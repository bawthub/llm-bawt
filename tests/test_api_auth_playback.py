"""TASK-2877: signed, short-lived speaker URLs pass api auth for one upload only."""

import asyncio
from urllib.parse import urlsplit

from llm_bawt.api_auth import playback
from llm_bawt.api_auth.middleware import ApiAuthMiddleware

ROOT = lambda: b"r" * 32  # noqa: E731
NOW = 1_000_000.0


def _scope(path, query, method="GET"):
    return {"type": "http", "method": method, "path": path,
            "query_string": query.encode(), "headers": []}


def _signed(asset="ma_01ABC", version="job1", expires=int(NOW) + 300):
    return f"/v1/uploads/{asset}", playback.query(asset, version, expires, root=ROOT)


def admits(scope):
    return playback.admits(scope, root=ROOT, clock=lambda: NOW)


def test_valid_signature_admits_get_and_head_of_that_asset():
    path, query = _signed()
    assert admits(_scope(path, query))
    assert admits(_scope(path, query, "HEAD"))


def test_everything_else_is_refused():
    path, query = _signed()
    assert not admits(_scope(path, query, "POST"))
    assert not admits(_scope("/v1/uploads/ma_OTHER", query))  # signature is per asset
    assert not admits(_scope(path + "/thumb", query))
    assert not admits(_scope("/v1/chat/completions", query))
    assert not admits(_scope(path, query.replace("v=job1", "v=job2")))
    assert not admits(_scope(path, query[:-1] + ("0" if query[-1] != "0" else "1")))
    assert not admits(_scope(path, query + "&extra=1"))
    assert not admits(_scope(path, query + "&download="))
    assert not admits(_scope(path, "v=job1"))
    expired = _signed(expires=int(NOW) - 1)
    assert not admits(_scope(*expired))
    too_long = _signed(expires=int(NOW) + playback.MAX_TTL_SECONDS + 60)
    assert not admits(_scope(*too_long))
    other_root = playback.query("ma_01ABC", "job1", int(NOW) + 300, root=lambda: b"x" * 32)
    assert not admits(_scope(path, other_root))


def test_middleware_lets_only_the_signed_fetch_through_in_enforce(monkeypatch):
    monkeypatch.setattr(playback, "_root", ROOT)
    monkeypatch.setattr(playback.time, "time", lambda: NOW)
    resolver = type("R", (), {"mode": lambda self: "enforce", "denylist": lambda self: frozenset()})()
    reached = []

    async def app(scope, receive, send):
        reached.append(scope["state"]["api_principal"])

    sent = []

    async def send(message):
        sent.append(message)

    middleware = ApiAuthMiddleware(app, resolver=resolver)
    path, query = _signed()
    asyncio.run(middleware(_scope(path, query), None, send))
    assert reached and reached[0].kind == "playback"
    asyncio.run(middleware(_scope(path, ""), None, send))
    assert len(reached) == 1 and sent[0]["status"] == 401


def test_home_audio_url_round_trips(monkeypatch):
    from types import SimpleNamespace

    from llm_bawt.integrations.home_audio import HomeAudioClient

    monkeypatch.setattr(playback, "_root", ROOT)
    client = HomeAudioClient(None, SimpleNamespace(media_base_url="http://hub:8642/"), None)
    url = urlsplit(client.media_url("ma_01ABC", "job1", int(NOW) + 300))
    assert url.path == "/v1/uploads/ma_01ABC"
    assert admits(_scope(url.path, url.query))
