"""Exercise the production metrics route and watchdog against real ASGI requests."""

import asyncio
import gc
import io
import json
import logging
import math
import threading
import time

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from prometheus_client.parser import text_string_to_metric_families

from llm_bawt.service import loop_watchdog
from llm_bawt.service.loop_watchdog import LoopStallWatchdog, monitor_serving_loop
from llm_bawt.service.metrics import PROMETHEUS_METRICS_ENV
from llm_bawt.service.metrics import install as install_metrics
from llm_bawt.service.routes import health

HANG_GUARD = 5


@pytest.fixture(autouse=True)
def prometheus_on(monkeypatch):
    monkeypatch.setenv(PROMETHEUS_METRICS_ENV, "1")


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(health.router)
    assert install_metrics(app)
    return app


def test_stall_captures_in_flight_stack_without_holding_app_log_sink(monkeypatch):
    async def exercise():
        app = _app()
        writing = threading.Event()
        recovered = asyncio.Event()
        release = threading.Event()
        output = []
        timed_out = threading.Event()
        root = logging.getLogger()

        def gate_write(line):
            output.append(line)
            writing.set()
            if not release.wait(HANG_GUARD):
                timed_out.set()

        class AppStream(io.StringIO):
            def write(self, text):
                if "event_loop_stall " in text:
                    # If the watchdog regresses to root logging, it holds the
                    # exact handler lock the next request needs until release.
                    gate_write(text.encode())
                return super().write(text)

        app_stream = AppStream()
        app_handler = logging.StreamHandler(app_stream)
        root.addHandler(app_handler)

        def stalled_stderr(fd, line):
            assert fd == 2
            gate_write(line)
            return len(line)

        monkeypatch.setattr(loop_watchdog, "_write_fd", stalled_stderr)

        @app.get("/blocked")
        async def blocked_handler():
            return {"captured_during_request": writing.wait(HANG_GUARD)}

        @app.get("/ordinary")
        async def ordinary_handler():
            root.warning("ordinary request ran")
            return {"ok": True}

        monitor = LoopStallWatchdog(heartbeat=0.01, threshold=0.15)
        beat = monitor._beat

        def record_recovery():
            lag = beat()
            if writing.is_set() and lag >= 0.15:
                recovered.set()
            return lag

        monkeypatch.setattr(monitor, "_beat", record_recovery)
        try:
            async with monitor_serving_loop(app, watchdog=monitor), AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test",
            ) as client:
                try:
                    assert (await client.get("/blocked")).json() == {"captured_during_request": True}
                    assert (await client.get("/ordinary")).json() == {"ok": True}
                    assert "ordinary request ran" in app_stream.getvalue()
                    assert not timed_out.is_set(), "watchdog held the ordinary request's log handler lock"
                    await asyncio.wait_for(recovered.wait(), HANG_GUARD)
                    first = await client.get("/metrics")
                    second = await client.get("/metrics")
                    assert first.status_code == second.status_code == 200
                    assert first.headers["content-type"].startswith("text/plain; version=")
                    first_families = {family.name: family for family in text_string_to_metric_families(first.text)}
                    assert first_families["event_loop_stalls"].type == "counter"
                    assert first_families["event_loop_lag_max_seconds"].type == "gauge"
                    values = {s.name: s.value for family in first_families.values() for s in family.samples}
                    again = {s.name: s.value for family in text_string_to_metric_families(second.text)
                             for s in family.samples}
                    assert again["event_loop_stalls_total"] >= values["event_loop_stalls_total"] >= 1
                    assert again["event_loop_lag_max_seconds"] >= values["event_loop_lag_max_seconds"] >= 0.15
                    assert 0 <= values["event_loop_lag_p99_seconds"] <= values["event_loop_lag_max_seconds"]
                    assert all(not s.labels for family in first_families.values()
                               if family.name.startswith("event_loop_") for s in family.samples)
                    assert "blocked_handler" not in first.text
                finally:
                    release.set()
            assert not hasattr(app.state, "loop_watchdog")
            assert not monitor._watcher.is_alive()
            assert not monitor._writer.is_alive()
        finally:
            root.removeHandler(app_handler)
            app_handler.close()

        # Each capture is a stall line plus an all-threads line (TASK-2672).
        assert [line.split(b" ", 2)[1] for line in output] == [b"event_loop_stall", b"event_loop_stall_threads"]
        assert all(len(line) <= 4096 for line in output)
        prefix = b"WARNING event_loop_stall "
        assert output[0].startswith(prefix) and len(output[0]) <= 4096
        payload = json.loads(output[0][len(prefix):])
        assert payload["lag_ms_at_capture"] >= 150
        assert any(frame["function"] == "blocked_handler" for frame in payload["frames"])
        assert all(set(frame) == {"module", "file", "line", "function"} for frame in payload["frames"])

    asyncio.run(exercise())


def test_long_stall_is_captured_once_during_cooldown_and_blocked_output(monkeypatch):
    monitor = LoopStallWatchdog()
    monitor._loop_thread = threading.get_ident()
    writing = threading.Event()
    release = threading.Event()
    lines = []

    def write(_fd, line):
        lines.append(line)
        if len(lines) == 1:
            writing.set()
            release.wait(HANG_GUARD)
        return len(line)

    def sample_at_lag(lag):
        monitor._deadline = time.monotonic() - lag
        monitor._sample_stall()

    monkeypatch.setattr(loop_watchdog, "_write_fd", write)
    monitor._writer.start()
    try:
        sample_at_lag(0.30)
        assert writing.wait(HANG_GUARD)
        monitor._beat()
        sample_at_lag(0.35)  # New episode; short warning is throttled.
        assert not monitor._pending_short
        sample_at_lag(3.1)
        sample_at_lag(3.2)
        with monitor._output_ready:
            assert len(monitor._pending_long) == 1
        assert monitor.snapshot()["event_loop_stalls_total"] == 2
        assert len(lines) == 1
    finally:
        monitor._close_output()
        release.set()
        monitor._writer.join(HANG_GUARD)
    assert not monitor._writer.is_alive()
    # Each capture adds one all-threads line after its stall line (TASK-2672).
    assert len(lines) == 4
    long = json.loads(lines[2][len(b"WARNING event_loop_stall "):])
    assert long["long_stall"] is True and long["lag_ms_at_capture"] >= 3100
    assert any(frame["function"] == "test_long_stall_is_captured_once_during_cooldown_and_blocked_output"
               for frame in long["frames"])
    assert "cpus" in long
    dump = json.loads(lines[3][len(b"WARNING event_loop_stall_threads "):])
    assert dump["stall_episode"] == long["stall_episode"]
    assert any(t.startswith("event-loop-watchdog-output:") for t in dump["threads"])


def test_stall_the_watcher_never_saw_is_logged_on_recovery(monkeypatch):
    """TASK-3281: a frozen process or held GIL also stops the watcher thread."""
    monitor = LoopStallWatchdog()
    monitor._loop_thread = threading.get_ident()
    lines = []
    monkeypatch.setattr(loop_watchdog, "_write_fd", lambda _fd, line: lines.append(line) or len(line))
    monitor._writer.start()
    try:
        monitor._deadline = time.monotonic() - 0.68  # watcher never sampled this one
        monitor._beat()
        monitor._deadline = time.monotonic() - 0.70  # inside the rate limit
        monitor._beat()
        deadline = time.monotonic() + HANG_GUARD
        while not lines and time.monotonic() < deadline:
            time.sleep(0.01)
        monitor._last_missed_log = -math.inf
        monitor._deadline = time.monotonic() - 0.30
        monitor._sample_stall()  # watcher saw this one: its own capture, no missed line
        monitor._beat()
    finally:
        monitor._close_output()
        monitor._writer.join(HANG_GUARD)
    missed = [json.loads(line.split(b" ", 2)[2]) for line in lines if b'"watchdog_missed"' in line]
    assert len(missed) == 1
    assert missed[0]["lag_ms_at_capture"] >= 680 and missed[0]["frames"] == []
    assert "cpus" in missed[0]
    assert not any(line.startswith(b"WARNING event_loop_stall_threads") and b'"stall_episode":1,' in line
                   for line in lines)
    assert monitor.snapshot()["event_loop_stalls_total"] == 3


def test_gc_clock_reports_a_running_collection_and_recent_pauses():
    clock = loop_watchdog._GcClock()
    clock("start", {"generation": 2})
    started = clock.started
    running = clock.describe(started + 0.4, 0.4)
    assert running["gc_generation"] == 2 and running["gc_running_ms"] == 400.0
    clock.started = started - 0.3  # the collection took 300 ms
    clock("stop", {"generation": 2})
    done = clock.describe(time.monotonic(), 0.5)
    assert "gc_running_ms" not in done
    assert done["gc_pauses_ms"][-1][1] == 2 and done["gc_pauses_ms"][-1][0] >= 300
    assert "gc_pauses_ms" not in clock.describe(time.monotonic() + 10, 0.5)  # outside the stall


def test_watchdog_registers_its_gc_callback_only_while_running():
    async def exercise():
        monitor = LoopStallWatchdog()
        monitor.start()
        assert monitor._gc in gc.callbacks
        await monitor.stop()
        assert monitor._gc not in gc.callbacks
    asyncio.run(exercise())


def test_health_handler_keeps_serving_other_requests_during_sync_work(monkeypatch):
    async def exercise():
        app = _app()
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        original_health = health.HealthResponse

        def slow_health_response():
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(HANG_GUARD), "health handler blocked the serving loop"
            return original_health()

        monkeypatch.setattr(health, "HealthResponse", slow_health_response)
        async with monitor_serving_loop(app), AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test",
        ) as client:
            in_flight = asyncio.create_task(client.get("/health"))
            try:
                await asyncio.wait_for(entered.wait(), HANG_GUARD)
                assert (await client.get("/metrics")).status_code == 200
                assert not in_flight.done()
            finally:
                release.set()
                assert (await in_flight).status_code == 200

    asyncio.run(exercise())


def test_metrics_without_serving_lifespan_omit_watchdog_samples():
    async def exercise():
        async with AsyncClient(transport=ASGITransport(app=_app()), base_url="http://test") as client:
            response = await client.get("/metrics")
            assert response.status_code == 200
            families = {family.name for family in text_string_to_metric_families(response.text)}
            assert "process_cpu_seconds" in families
            assert not any(name.startswith("event_loop_") for name in families)

    asyncio.run(exercise())


def test_freeze_startup_heap_freezes_and_raises_thresholds():
    import gc

    from llm_bawt.service import loop_watchdog

    before = gc.get_threshold()
    try:
        loop_watchdog.freeze_startup_heap()
        assert gc.get_freeze_count() > 0
        assert gc.get_threshold() == loop_watchdog.GC_THRESHOLDS
    finally:
        gc.unfreeze()
        gc.set_threshold(*before)
