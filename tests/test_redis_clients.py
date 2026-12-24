"""The app opens Redis in one place, with one set of time limits (TASK-3996)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import fakeredis
import pytest

import llm_bawt
from llm_bawt import redis_clients

CONFIG = SimpleNamespace(REDIS_URL="redis://unused")


def test_nothing_else_in_the_app_opens_redis():
    root = Path(llm_bawt.__file__).parent
    opens = re.compile(r"from_url\(|\bimport redis(?:\.asyncio)?(?:\s|$)|from redis(?:\.asyncio)? import", re.M)
    assert [str(p.relative_to(root)) for p in root.rglob("*.py") if opens.search(p.read_text())] == ["redis_clients.py"]


def test_time_limits():
    sync = redis_clients.connect("redis://unused").connection_pool.connection_kwargs
    waiting = redis_clients.connect_async("redis://unused", read_timeout=None).connection_pool.connection_kwargs
    assert (sync["socket_timeout"], sync["socket_connect_timeout"], sync["decode_responses"]) == (2.0, 2.0, True)
    assert (waiting["socket_timeout"], waiting["socket_connect_timeout"]) == (None, 2.0)


@pytest.mark.parametrize("url", [None, "", "  "])
def test_no_address_means_no_client(url):
    config = SimpleNamespace(REDIS_URL=url)
    assert redis_clients.app_redis(config) is None
    assert redis_clients.publish_ui_event("bot", "user", {"_type": "x"}, config) is False


def test_an_event_reaches_the_users_stream(monkeypatch):
    client = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(redis_clients, "connect", lambda _url: client)
    assert redis_clients.publish_ui_event("bot", "user", {"_type": "x", "text": "café"}, CONFIG) is True
    [(_id, fields)] = client.xrange("events:bot:user")
    assert json.loads(fields["payload"]) == {"_type": "x", "text": "café"}


def test_a_failed_publish_never_raises(monkeypatch):
    def down(_url):
        raise ConnectionError("offline")

    monkeypatch.setattr(redis_clients, "connect", down)
    assert redis_clients.publish_ui_event("bot", "user", {"_type": "x"}, CONFIG) is False
