"""TASK-2672: the four call sites the stall captures caught blocking the loop."""
from __future__ import annotations

import asyncio
import os
import threading

import pytest

from llm_bawt import house_pool_config
from llm_bawt.api_auth.mode import ModeResolver
from llm_bawt.inter_bot_fanout_limit import FanoutBusy, batch_reader, sender_batch_lock
from llm_bawt.integrations.web_fetch import client as web_fetch


class _Result:
    def __init__(self, value):
        self._value = value

    def scalar(self):
        return self._value

    def first(self):
        return None


class _Conn:
    """Records the thread every blocking DB step runs on."""

    def __init__(self, threads: list, held: bool):
        self.threads, self.held, self.events = threads, held, []

    def _note(self, what):
        self.threads.append(threading.get_ident())
        self.events.append(what)

    def begin(self):
        self._note("begin")
        conn = self

        class _Tx:
            def commit(self):
                conn._note("commit")

            def rollback(self):
                conn._note("rollback")
        return _Tx()

    def execute(self, *_args, **_kwargs):
        self._note("execute")
        return _Result(self.held)

    def close(self):
        self._note("close")


class _Engine:
    def __init__(self, held=True):
        self.threads: list[int] = []
        self.conn = _Conn(self.threads, held)

    def connect(self):
        self.threads.append(threading.get_ident())
        return self.conn


def test_fanout_lock_and_ledger_never_touch_the_db_on_the_loop_thread():
    engine = _Engine(held=True)

    async def run():
        loop_thread = threading.get_ident()
        async with sender_batch_lock(engine, "bot-a") as ledger:
            await ledger.arecorded("bot-a", "b1")
            await ledger.acheck("bot-a", "b1")
        return loop_thread

    loop_thread = asyncio.run(run())
    assert engine.conn.events == ["begin", "execute", "execute", "execute", "commit", "close"]
    assert loop_thread not in engine.threads


def test_fanout_lock_refusal_rolls_back_and_closes_off_the_loop():
    engine = _Engine(held=False)

    async def run():
        with pytest.raises(FanoutBusy):
            async with sender_batch_lock(engine, "bot-a"):
                pass
        async with batch_reader(engine):
            pass
        return threading.get_ident()

    loop_thread = asyncio.run(run())
    assert engine.conn.events == ["begin", "execute", "rollback", "close", "close"]
    assert loop_thread not in engine.threads


def test_auth_mode_settings_are_read_off_the_loop_and_cached():
    reads: list[int] = []

    def settings():
        reads.append(threading.get_ident())
        return {"api_auth_mode": "log"}

    resolver = ModeResolver(settings, environ={})

    async def run():
        await resolver.arefresh()
        await resolver.arefresh()  # fresh cache: no second read
        return threading.get_ident(), resolver.mode()

    loop_thread, mode = asyncio.run(run())
    assert mode == "log" and len(reads) == 1 and reads[0] != loop_thread


def test_house_pool_file_is_read_once_until_it_changes(tmp_path, monkeypatch):
    path = tmp_path / "houses.json"
    path.write_text("{}")
    calls = []
    monkeypatch.setenv(house_pool_config.POOL_FILE_ENV, str(path))
    monkeypatch.setattr(house_pool_config, "_cache", None)
    monkeypatch.setattr(house_pool_config, "_read_pool", lambda p: calls.append(p) or {"houses": []})
    house_pool_config._validated_pool()
    house_pool_config._validated_pool()
    assert len(calls) == 1
    path.write_text('{"x": 1}')
    os.utime(path, ns=(1, 1))
    house_pool_config._validated_pool()
    assert len(calls) == 2


def test_provider_list_builds_descriptors_off_the_loop(monkeypatch):
    from llm_bawt.service.routes import providers as route

    seen: list[int] = []

    class _Adapter:
        def descriptor(self):
            seen.append(threading.get_ident())
            return {"id": "x"}

    monkeypatch.setattr(route, "get_service", lambda: type("S", (), {"config": None})())
    monkeypatch.setattr(route, "all_adapters", lambda _config: [_Adapter()])
    monkeypatch.setattr(route, "get_adapter", lambda _config, _id: _Adapter())

    async def run():
        listed = await route.list_providers()
        one = await route.get_provider("x")
        return threading.get_ident(), listed, one

    loop_thread, listed, one = asyncio.run(run())
    assert listed == {"providers": [{"id": "x"}]} and one == {"id": "x"}
    assert len(seen) == 2 and loop_thread not in seen


def test_web_fetch_client_is_shared_and_availability_is_cached(monkeypatch):
    monkeypatch.setattr(web_fetch, "_shared", None)
    first = web_fetch.shared_client()
    assert web_fetch.shared_client() is first
    probes = []

    class _Http:
        def get(self, _path):
            probes.append(1)

            class R:
                status_code = 200
            return R()

    monkeypatch.setattr(first, "_get_client", lambda: _Http())
    assert first.is_available() and first.is_available()
    assert len(probes) == 1
    assert not hasattr(web_fetch.WebFetchClient, "__del__")
