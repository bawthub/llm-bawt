"""TASK-2672: the four call sites the stall captures caught blocking the loop."""
from __future__ import annotations

import asyncio
import os
import threading

import pytest

from llm_bawt.houses import pool_config as house_pool_config
from llm_bawt.api_auth.mode import ModeResolver
from llm_bawt.delivery.fanout_limit import FanoutBusy, batch_reader, sender_batch_lock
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
        await resolver.aresolve()
        mode, _deny = await resolver.aresolve()  # fresh cache: no second read
        return threading.get_ident(), mode

    loop_thread, mode = asyncio.run(run())
    assert mode == "log" and len(reads) == 1 and reads[0] != loop_thread


def test_house_pool_file_is_read_once_until_it_changes(tmp_path, monkeypatch):
    path = tmp_path / "houses.json"
    path.write_text("{}")
    calls = []
    monkeypatch.setenv(house_pool_config.POOL_FILE_ENV, str(path))
    monkeypatch.setattr(house_pool_config, "_cache", None)
    monkeypatch.setattr(house_pool_config, "_read_pool", lambda p: calls.append(p) or (True, {"houses": []}))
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


class _GatedEngine(_Engine):
    """connect (or a ledger read) blocks in its worker thread until released."""

    def __init__(self, gate_on: str):
        super().__init__(held=True)
        self.gate_on, self.entered, self.release = gate_on, threading.Event(), threading.Event()
        conn, engine = self.conn, self
        plain_execute = conn.execute
        self.execute_calls = 0

        def execute(*args, **kwargs):
            engine.execute_calls += 1
            if engine.gate_on == "read" and engine.execute_calls == 2:
                engine.entered.set()
                assert engine.release.wait(5)
                conn.events.append("read-done")
            return plain_execute(*args, **kwargs)
        conn.execute = execute

    def connect(self):
        if self.gate_on == "connect":
            self.entered.set()
            self.release.wait(5)
        return super().connect()


def _cancel_when_entered(engine, body):
    async def run():
        task = asyncio.ensure_future(body())
        assert await asyncio.to_thread(engine.entered.wait, 5)
        assert task.cancel()
        await asyncio.sleep(0)  # deliver the cancel while the worker is still blocked
        assert not task.done() and not engine.release.is_set()
        engine.release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(run())


@pytest.mark.parametrize("context", ["lock", "reader"])
def test_cancel_during_checkout_still_closes_the_connection(context):
    engine = _GatedEngine("connect")

    async def body():
        cm = sender_batch_lock(engine, "bot-a") if context == "lock" else batch_reader(engine)
        async with cm:
            pass

    _cancel_when_entered(engine, body)
    assert engine.conn.events[-1] == "close"


def test_cancel_during_a_ledger_read_cleans_up_only_after_the_read():
    engine = _GatedEngine("read")

    async def body():
        async with sender_batch_lock(engine, "bot-a") as ledger:
            await ledger.arecorded("bot-a", "b1")

    _cancel_when_entered(engine, body)
    events = engine.conn.events
    assert events.index("read-done") < events.index("rollback") < events.index("close")
    assert "commit" not in events


def test_a_slow_failing_auth_read_is_not_repeated_on_the_loop():
    now = [0.0]
    reads: list[int] = []

    def settings():
        reads.append(threading.get_ident())
        now[0] += 6.0  # the read takes longer than the 5 s cache
        raise OSError("db down")

    resolver = ModeResolver(settings, environ={}, clock=lambda: now[0])

    async def run():
        return await resolver.aresolve()

    mode, deny = asyncio.run(run())
    assert mode == "unresolved" and deny == frozenset() and len(reads) == 1


def test_a_transient_pool_read_failure_is_retried(tmp_path, monkeypatch):
    path = tmp_path / "houses.json"
    path.write_text("{}")
    results = iter([(False, None), (True, {"houses": []})])
    monkeypatch.setenv(house_pool_config.POOL_FILE_ENV, str(path))
    monkeypatch.setattr(house_pool_config, "_cache", None)
    monkeypatch.setattr(house_pool_config, "_read_pool", lambda _p: next(results))
    assert house_pool_config._validated_pool() is None
    assert house_pool_config._validated_pool() == {"houses": []}


def test_forced_off_middleware_reads_no_settings():
    from llm_bawt.api_auth.middleware import ApiAuthMiddleware

    reads = []
    resolver = ModeResolver(lambda: reads.append(1) or {}, environ={"LLM_BAWT_API_AUTH_MODE_FORCE": "off"})
    reached = []

    async def app(scope, receive, send):
        reached.append(scope["path"])

    gate = ApiAuthMiddleware(app, resolver=resolver, checkers=())
    asyncio.run(gate({"type": "http", "path": "/x", "method": "GET", "headers": []}, None, None))
    assert reached == ["/x"] and reads == []
