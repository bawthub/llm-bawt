"""TASK-2379: codex and local-model command listeners keep the Redis URL.

Rebuilding the listener client from the pool's host/port/db drops the
password, so Redis AUTH would break them while the Claude bridge kept working.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent_bridge.publisher import READ_TIMEOUT_S
from codex_bridge.command_ops import CodexCommandMixin as CodexCommandOps
from local_model_bridge.bridge import LocalModelBridge

URLS = [
    "redis://:fixture-pass@redis.invalid:6380/4",
    "rediss://fixture-user:fixture-pass@redis.invalid:6380/4?ssl_cert_reqs=required",
]


class _Stop(Exception):
    pass


class _FakeRedis:
    aclose = AsyncMock()


def _run_listener(monkeypatch, listener_owner, url):
    seen = {}

    def from_url(u, **kwargs):
        seen["url"], seen["kwargs"] = u, kwargs
        return _FakeRedis()

    monkeypatch.setattr("redis.asyncio.from_url", from_url)
    listener_owner._publisher = SimpleNamespace(redis_url=url)
    listener_owner._consume_commands = AsyncMock(side_effect=_Stop)
    with pytest.raises(_Stop):
        asyncio.run(listener_owner._command_listener())
    return seen


@pytest.mark.parametrize("url", URLS)
def test_codex_listener_reconnects_with_original_url(monkeypatch, url):
    owner = object.__new__(type("CodexOwner", (CodexCommandOps,), {}))
    seen = _run_listener(monkeypatch, owner, url)
    assert seen["url"] == url
    assert seen["kwargs"]["socket_timeout"] == READ_TIMEOUT_S


@pytest.mark.parametrize("url", URLS)
def test_local_model_listener_reconnects_with_original_url(monkeypatch, url):
    owner = object.__new__(LocalModelBridge)
    seen = _run_listener(monkeypatch, owner, url)
    assert seen["url"] == url
    assert seen["kwargs"]["socket_timeout"] == READ_TIMEOUT_S


@pytest.mark.parametrize("owner_type", [CodexCommandOps, LocalModelBridge])
def test_a_listener_started_during_a_redis_outage_connects_later(monkeypatch, owner_type):
    """F188: it used to end for good while /health stayed green."""
    class Redis(_FakeRedis):
        pings = 0

        async def ping(self):
            self.pings += 1
            if self.pings < 3:
                raise ConnectionError("no Redis yet")

        async def xgroup_create(self, *args, **kwargs):
            pass

        async def xinfo_groups(self, stream):
            return []

        async def xreadgroup(self, *args, **kwargs):
            await asyncio.sleep(0)
            return []

    async def run():
        redis = Redis()
        monkeypatch.setattr("redis.asyncio.from_url", lambda *a, **k: redis)
        monkeypatch.setattr("agent_bridge.bridge_shell.STARTUP_RETRY_S", 0)
        owner = object.__new__(owner_type)
        owner._publisher = SimpleNamespace(redis_url=URLS[0])
        owner._backend_name, owner._session_queue = "b", None
        owner._command_task = asyncio.create_task(owner._command_listener())
        assert not owner.command_consumer_ready
        async with asyncio.timeout(5):
            while not owner.command_consumer_ready:
                await asyncio.sleep(0)
        assert redis.pings == 3
        owner._command_task.cancel()
        await asyncio.gather(owner._command_task, return_exceptions=True)
        assert not owner.command_consumer_ready

    asyncio.run(run())
