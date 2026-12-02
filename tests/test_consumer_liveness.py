"""TASK-2692: a harness with no mansion consumer is detected without an RPC."""

import asyncio

import pytest
from fastapi import HTTPException
from redis.exceptions import ResponseError

from agent_bridge import consumer_liveness as cl


class FakeRedis:
    def __init__(self, consumers=None, error=None):
        self.consumers = consumers or []
        self.error = error
        self.calls = 0

    async def xinfo_consumers(self, stream, group):
        self.calls += 1
        assert stream == "agent:commands"
        if self.error:
            raise self.error
        return self.consumers


@pytest.fixture(autouse=True)
def _clear_cache():
    cl.reset_cache()
    yield
    cl.reset_cache()


def live(redis, backend="codex", now=100.0):
    return asyncio.run(cl.mansion_consumer_live(redis, backend, now=now))


def test_missing_group_means_nobody_runs_the_harness():
    assert live(FakeRedis(error=ResponseError("NOGROUP No such key 'agent:commands'"))) is False


def test_only_stale_consumers_means_nobody_runs_it():
    assert live(FakeRedis([{"name": "old", "idle": 6 * 3600 * 1000}])) is False


def test_recently_reading_consumer_is_live_and_cached():
    redis = FakeRedis([{"name": "old", "idle": 9_999_999}, {"name": "now", "idle": 4_000}])
    assert live(redis, now=100.0) is True
    assert live(redis, now=110.0) is True
    assert redis.calls == 1


def test_unknown_backend_or_redis_failure_is_not_a_refusal():
    assert live(FakeRedis(), backend="mystery") is None
    assert live(FakeRedis(error=ConnectionError("down"))) is None


def test_no_redis_or_a_non_redis_client_is_not_a_refusal():
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    assert live(None) is None
    assert live(SimpleNamespace(xadd=None)) is None
    assert live(MagicMock()) is None


def test_message_is_plain():
    msg = cl.unavailable_message("codex")
    assert "Codex" in msg and "settings" in msg


def test_settings_refuse_switching_to_a_dead_harness(monkeypatch):
    from types import SimpleNamespace

    from llm_bawt.service.routes import settings as routes

    async def dead(_url, _backend):
        return False

    monkeypatch.setattr(cl, "backend_runnable", dead)
    service = SimpleNamespace(config=SimpleNamespace(REDIS_URL="redis://example.invalid"))
    claude_bot = SimpleNamespace(agent_backend="claude-code", house=None)

    with pytest.raises(HTTPException) as exc:
        asyncio.run(routes._refuse_unrunnable_backend(service, {"agent_backend": "codex"}, claude_bot))
    assert exc.value.status_code == 400

    # Unchanged backend, or a housed bot, is left to its existing paths.
    asyncio.run(routes._refuse_unrunnable_backend(
        service, {"agent_backend": "codex"}, SimpleNamespace(agent_backend="codex", house=None)))
    asyncio.run(routes._refuse_unrunnable_backend(
        service, {"agent_backend": "codex", "house": "h1"}, claude_bot))
