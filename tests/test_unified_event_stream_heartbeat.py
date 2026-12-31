"""The unified /v1/ws stream must emit a NAMED heartbeat event.

EventSource never surfaces SSE ``: comment`` lines, so a comment keepalive gave
the bawthub client watchdog no liveness signal: a proxy hop that kept the
browser socket open after llm-bawt restarted left the tab silently deaf until
a hard refresh. A named ``heartbeat`` event is what the client watchdog counts.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.service.routes import event_stream


class _FakeSubscriber:
    groups_include_global = False
    subscription_include_global = False
    groups_scope = None
    subscription_scope = None
    include_system = False
    include_user_rows = False

    def __init__(self, _url: str) -> None:
        self.closed = False

    async def connect(self) -> None:
        return None

    def ui_stream(self, *args, **kwargs):
        cls = type(self)
        cls.groups_scope = args[:2]
        cls.groups_include_global = kwargs.get("include_global", False)
        cls.include_system = kwargs.get("include_system", False)
        cls.include_user_rows = kwargs.get("include_user_rows", False)
        bot_ids = args[0]

        class _Reader:
            async def claim(self, resume=None, since_ms=None, replay_verdict=False) -> None:
                cls.subscription_scope = cls.groups_scope
                cls.subscription_include_global = cls.groups_include_global

            async def events(self, **_kwargs):
                yield None  # idle keepalive tick
                if not bot_ids:
                    yield {"_type": "bot_profile_changed", "bot_id": "al"}
                else:
                    yield {"_type": "turn_start", "turn_id": "t1", "_replayed": True}
                yield None

        return _Reader()

    async def close(self) -> None:
        self.closed = True


def _frames(monkeypatch, interval: float) -> list[tuple[str, dict]]:
    monkeypatch.setattr(event_stream, "RedisSubscriber", _FakeSubscriber)
    monkeypatch.setattr(event_stream, "HEARTBEAT_INTERVAL_S", interval)

    async def collect() -> list[str]:
        return [
            chunk
            async for chunk in event_stream._unified_event_stream(
                "redis://unused", ["caid"], "operator", "window-x"
            )
        ]

    out = []
    for chunk in asyncio.run(collect()):
        assert not chunk.startswith(":"), "comment keepalives are invisible to EventSource"
        event_line, data_line = chunk.strip().split("\n")
        out.append((event_line.removeprefix("event: "), json.loads(data_line.removeprefix("data: "))))
    return out


def test_idle_ticks_emit_named_heartbeat(monkeypatch):
    frames = _frames(monkeypatch, interval=0.0)
    names = [name for name, _ in frames]
    assert names[0] == "hello"
    assert "heartbeat" in names
    assert all("ts" in data for name, data in frames if name == "heartbeat")


def test_events_pass_through_and_heartbeat_is_throttled(monkeypatch):
    frames = _frames(monkeypatch, interval=3600.0)
    assert [name for name, _ in frames] == ["hello", "event"]
    assert frames[1][1] == {"_type": "turn_start", "turn_id": "t1", "replayed": True}
    assert _FakeSubscriber.groups_include_global is True
    assert _FakeSubscriber.subscription_include_global is True


def test_config_only_sse_receives_global_events_without_a_user_or_bot(monkeypatch):
    monkeypatch.setattr(event_stream, "RedisSubscriber", _FakeSubscriber)
    monkeypatch.setattr(event_stream, "get_service", lambda: SimpleNamespace(
        _redis_subscriber=SimpleNamespace(_redis_url="redis://unused"),
    ))
    app = FastAPI()
    app.include_router(event_stream.router)
    client = TestClient(app)

    response = client.get("/v1/ws?config_only=true&consumer_id=window-guest")
    assert response.status_code == 200
    assert '"mode": "config-only"' in response.text
    assert '"_type": "bot_profile_changed"' in response.text
    assert _FakeSubscriber.groups_scope == ([], "")
    assert _FakeSubscriber.subscription_scope == ([], "")
    assert _FakeSubscriber.groups_include_global is True

    for invalid in (
        "/v1/ws?config_only=true",
        "/v1/ws?config_only=true&consumer_id=x&user_id=operator",
        "/v1/ws?config_only=true&consumer_id=x&bot_id=al",
    ):
        assert client.get(invalid).status_code == 400


def test_stream_requires_a_full_scope_or_config_only(monkeypatch):
    """The per-session legacy stream is gone: partial scopes are refused."""
    monkeypatch.setattr(event_stream, "RedisSubscriber", _FakeSubscriber)
    monkeypatch.setattr(event_stream, "get_service", lambda: SimpleNamespace(
        _redis_subscriber=SimpleNamespace(_redis_url="redis://unused"),
    ))
    app = FastAPI()
    app.include_router(event_stream.router)
    client = TestClient(app)

    for invalid in (
        "/v1/ws",
        "/v1/ws?session_key=agent:main:main",
        "/v1/ws?bot_id=al&user_id=u",
        "/v1/ws?bot_id=al&consumer_id=w",
    ):
        response = client.get(invalid)
        assert response.status_code == 400, invalid
        assert "consumer_id" in response.json()["detail"]


def test_user_without_bots_still_gets_system_events(monkeypatch):
    """A fresh install has no bots yet; ops job completions are user-scoped
    system events and must still reach that user's window (TASK-2520)."""
    monkeypatch.setattr(event_stream, "RedisSubscriber", _FakeSubscriber)
    monkeypatch.setattr(event_stream, "get_service", lambda: SimpleNamespace(
        _redis_subscriber=SimpleNamespace(_redis_url="redis://unused"),
    ))
    app = FastAPI()
    app.include_router(event_stream.router)
    client = TestClient(app)

    response = client.get("/v1/ws?user_id=operator&consumer_id=window-new")
    assert response.status_code == 200
    assert '"mode": "unified"' in response.text
    assert _FakeSubscriber.groups_scope == ([], "operator")
    assert _FakeSubscriber.include_system is True


def test_user_rows_are_read_only_when_the_proxy_bound_the_user(monkeypatch):
    """TASK-3183: row events carry entry text; an unbound window naming a user
    gets that user's ws scope but never their rows (BawtHub sets rows=true only
    for a bound user)."""
    monkeypatch.setattr(event_stream, "RedisSubscriber", _FakeSubscriber)
    monkeypatch.setattr(event_stream, "get_service", lambda: SimpleNamespace(
        _redis_subscriber=SimpleNamespace(_redis_url="redis://unused"),
    ))
    app = FastAPI()
    app.include_router(event_stream.router)
    client = TestClient(app)

    assert client.get("/v1/ws?user_id=operator&consumer_id=w1").status_code == 200
    assert _FakeSubscriber.include_user_rows is False
    assert client.get("/v1/ws?user_id=operator&consumer_id=w2&rows=true").status_code == 200
    assert _FakeSubscriber.include_user_rows is True


def test_a_window_hears_only_of_files_its_own_library_lists(monkeypatch):
    class _Library(_FakeSubscriber):
        def ui_stream(self, *args, **kwargs):
            reader = super().ui_stream(*args, **kwargs)

            async def events(**_kwargs):
                for change in ("added", "removed"):
                    for owner in ("operator", None, "guest"):
                        yield {"_type": "media_library_changed", "change": change,
                               "item": {"asset_id": "ma_1", "owner_user_id": owner}}

            reader.events = events
            return reader

    monkeypatch.setattr(event_stream, "RedisSubscriber", _Library)

    from types import SimpleNamespace
    monkeypatch.setattr(event_stream, "media_store", lambda: SimpleNamespace(db=SimpleNamespace(engine=None)))
    monkeypatch.setattr(event_stream, "bot_owner", lambda engine, owner: owner == "guest")

    def owners(user_id: str, admin=False) -> list[str | None]:
        async def collect() -> list[str]:
            return [chunk async for chunk in event_stream._unified_event_stream(
                "redis://unused", [], user_id, "window-x", bot_media=admin) if chunk.startswith("event: event")]

        return [json.loads(chunk.split("data: ", 1)[1])["item"]["owner_user_id"] for chunk in asyncio.run(collect())]

    assert owners("operator") == ["operator", None] * 2
    assert owners("operator", admin=True) == ["operator", None, "guest"] * 2
    assert owners("another", admin=True) == [None, "guest"] * 2
    assert owners("guest") == [None, "guest"] * 2
    assert owners("") == []
