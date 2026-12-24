"""Observe the serving loop without scheduling stack capture on that loop."""

from __future__ import annotations

import asyncio
import json
import gc
import math
import os
import sys
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from os import write as _write_fd
from pathlib import PurePath
from types import FrameType
from typing import TYPE_CHECKING

from ..utils.db import shared_pool_usage

if TYPE_CHECKING:
    from fastapi import FastAPI

HEARTBEAT_SECONDS = 0.05
STALL_SECONDS = 0.25
WINDOW_SECONDS = 60.0
LOG_INTERVAL_SECONDS = 30.0
LONG_STALL_SECONDS = 1.0
MAX_STACK_FRAMES = 24
MAX_PENDING_LONG_STACKS = 32


GC_THRESHOLDS = (10_000, 20, 20)


def freeze_startup_heap() -> None:
    """Keep the startup heap out of full collections.

    Soak captures (TASK-2672) showed 260-500 ms gen-2 collections stalling the
    serving loop: each one rescanned every module, model and config object
    loaded at startup. Freezing moves those to the permanent generation, and a
    larger gen-0 threshold makes full collections rarer.
    """
    gc.collect()
    gc.freeze()
    gc.set_threshold(*GC_THRESHOLDS)


def _stack_frames(frame: FrameType | None, limit: int = MAX_STACK_FRAMES) -> list[dict[str, str | int]]:
    """Innermost first; never read source files, locals, or request values."""
    frames: list[dict[str, str | int]] = []
    while frame is not None and len(frames) < limit:
        code = frame.f_code
        frames.append({
            "module": str(frame.f_globals.get("__name__", "")),
            "file": PurePath(code.co_filename).name,
            "line": frame.f_lineno,
            "function": code.co_name,
        })
        frame = frame.f_back
    return frames


class _GcClock:
    """Cyclic GC timing from ``gc.callbacks`` (TASK-2672).

    Tells a stall with no app frame apart: a collection running, or one that
    just paused the process, shows here. The callback runs in whichever
    thread triggered the collection, so it only stores numbers.
    """

    def __init__(self) -> None:
        self.started: float | None = None
        self.generation = -1
        self.recent: deque[tuple[float, float, int]] = deque(maxlen=GC_RECENT)

    def __call__(self, phase: str, info: dict) -> None:
        now = time.monotonic()
        if phase == "start":
            self.started, self.generation = now, int(info.get("generation", -1))
        elif self.started is not None:
            took = now - self.started
            if took >= GC_RECORD_SECONDS:
                self.recent.append((now, took, self.generation))
            self.started = None

    def describe(self, now: float, lag: float) -> dict:
        """GC running now, and the pauses that ended inside this stall."""
        out: dict = {}
        started = self.started
        if started is not None:
            out["gc_running_ms"] = round((now - started) * 1000, 1)
            out["gc_generation"] = self.generation
        paused = [(round(took * 1000, 1), gen) for end, took, gen in list(self.recent) if now - end <= lag + 0.05]
        if paused:
            out["gc_pauses_ms"] = paused[-5:]
        return out


GC_RECENT = 64
GC_RECORD_SECONDS = 0.005


def _read_first_line(path: str) -> str | None:
    try:
        with open(path, encoding="ascii") as handle:
            return handle.readline().strip()
    except OSError:
        return None


def _host_load() -> dict:
    """Host load and CPU pressure, so CPU starvation shows in the stall line."""
    out: dict = {}
    try:
        out["loadavg1"] = round(os.getloadavg()[0], 2)
    except OSError:
        pass
    out["cpus"] = os.cpu_count() or 0
    psi = _read_first_line("/proc/pressure/cpu")  # "some avg10=… avg60=… avg300=… total=…"
    if psi:
        fields = dict(part.split("=", 1) for part in psi.split()[1:] if "=" in part)
        if "avg10" in fields:
            out["cpu_pressure_avg10"] = fields["avg10"]
    return out


def _thread_dump(skip: set[int]) -> list[str]:
    """Innermost three frames of every other thread: a busy one holds the GIL."""
    names = {t.ident: t.name for t in threading.enumerate()}
    out = []
    for ident, frame in sys._current_frames().items():
        if ident in skip:
            continue
        if len(out) >= MAX_DUMP_THREADS:
            break
        frames = _stack_frames(frame, 3)
        where = " < ".join(f"{f['module']}.{f['function']}:{f['line']}" for f in frames)
        out.append(f"{names.get(ident, ident)}: {where}")
    return out


MAX_DUMP_THREADS = 40


def _write_line(tag: str, payload: dict, shrink: list) -> None:
    # One write within Linux PIPE_BUF, without StreamHandler or TextIO locks.
    # The OS sink can still block this daemon, but it cannot hold a logging
    # lock that the serving thread needs. Heartbeat accounting is independent.
    while True:
        line = (f"WARNING {tag} " + json.dumps(payload, separators=(",", ":")) + "\n").encode()
        if len(line) <= 4096 or not shrink:
            break
        shrink.pop()
    try:
        _write_fd(2, line)
    except OSError:
        # No retry and no fallback to the shared logger if stderr is unavailable.
        pass


def _emit_warning(lag: float, frames: list[dict[str, str | int]], episode: int, *, long: bool,
                  context: dict | None = None, threads: list[str] | None = None) -> None:
    payload = {"stall_episode": episode, "lag_ms_at_capture": round(lag * 1000, 3), "frames": frames}
    if long:
        payload["long_stall"] = True
    if context:
        payload.update(context)
    _write_line("event_loop_stall", payload, frames)
    if threads:
        _write_line("event_loop_stall_threads", {"stall_episode": episode, "threads": threads}, threads)


class LoopStallWatchdog:
    """One monitor per serving loop, with bounded process-local state."""

    def __init__(self, *, heartbeat: float = HEARTBEAT_SECONDS, threshold: float = STALL_SECONDS):
        self._heartbeat_interval = heartbeat
        self._threshold = threshold
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._deadline = 0.0
        self._episode_counted = False
        self._long_captured = False
        self._episode_seen = False
        self._last_log = -math.inf
        self._last_missed_log = -math.inf
        self._output_ready = threading.Condition()
        self._pending_long = deque(maxlen=MAX_PENDING_LONG_STACKS)
        self._pending_short = None
        self._output_closed = False
        self._stall_count = 0
        self._samples: deque[tuple[float, float]] = deque(maxlen=math.ceil(WINDOW_SECONDS / heartbeat) + 2)
        self._loop_thread = 0
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._watcher = threading.Thread(target=self._watch, name="event-loop-watchdog", daemon=True)
        self._writer = threading.Thread(target=self._write_warnings, name="event-loop-watchdog-output", daemon=True)
        self._gc = _GcClock()

    def start(self) -> None:
        """Call once, from the serving loop."""
        loop = asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()
        self._deadline = time.monotonic() + self._heartbeat_interval
        gc.callbacks.append(self._gc)
        self._writer.start()
        self._watcher.start()
        self._heartbeat_task = loop.create_task(self._heartbeat())

    async def stop(self) -> None:
        self._stop.set()
        if self._gc in gc.callbacks:
            gc.callbacks.remove(self._gc)
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            await asyncio.gather(self._heartbeat_task, return_exceptions=True)
            await asyncio.to_thread(self._watcher.join, 1.0)
            self._close_output()
            # A log sink can be slow; never wait for it on the serving loop.
            await asyncio.to_thread(self._writer.join, 1.0)

    def _close_output(self) -> None:
        with self._output_ready:
            self._output_closed = True
            self._output_ready.notify()

    def _record_stall(self, lag: float) -> None:
        if lag >= self._threshold and not self._episode_counted:
            self._episode_counted = True
            self._stall_count += 1

    def _beat(self) -> float:
        with self._lock:
            now = time.monotonic()
            lag = max(0, now - self._deadline)
            self._record_stall(lag)
            self._samples.append((now, lag))
            missed = (lag >= self._threshold and not self._episode_seen
                      and now - self._last_missed_log >= LOG_INTERVAL_SECONDS)
            if missed:
                self._last_missed_log = now
            self._episode_counted = False
            self._episode_seen = False
            self._long_captured = False
            self._deadline = now + self._heartbeat_interval
        if missed:
            self._queue_missed(now, lag)
        return lag

    def _queue_missed(self, now: float, lag: float) -> None:
        """A stall the watchdog thread never saw while it lasted (TASK-3281).

        The watchdog samples every heartbeat, so it only misses a stall when
        it could not run Python either: the whole process was descheduled or
        frozen, or another thread held the GIL inside C code. No loop frame is
        available afterwards; the line records that the cause was outside the
        loop's own Python code. Only queues; the writer thread does the I/O.
        """
        context = {"watchdog_missed": True, **self._gc.describe(now, lag)}
        with self._output_ready:
            if not self._output_closed and self._pending_short is None:
                self._pending_short = (lag, [], self._stall_count, context, None)
                self._output_ready.notify()

    async def _heartbeat(self) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(max(0, self._deadline - time.monotonic()))
            self._beat()

    def _watch(self) -> None:
        while not self._stop.wait(self._heartbeat_interval):
            self._sample_stall()

    def _sample_stall(self) -> None:
        with self._lock:
            now = time.monotonic()
            lag = now - self._deadline
            if lag < self._threshold:
                return
            first = not self._episode_counted
            self._episode_seen = True
            self._record_stall(lag)
            long = lag >= LONG_STALL_SECONDS
            if long:
                if self._long_captured:
                    return
                self._long_captured = True
            elif first and now - self._last_log >= LOG_INTERVAL_SECONDS:
                self._last_log = now
            else:
                return
            frames = _stack_frames(sys._current_frames().get(self._loop_thread))
            context = self._gc.describe(now, lag)
            warning_head = (lag, frames, self._stall_count, context)

        # The all-threads capture runs outside the heartbeat lock so it can
        # never extend a stall; it is bounded per thread and in thread count.
        warning = (*warning_head, _thread_dump({self._loop_thread, threading.get_ident()}))

        # A blocked sink cannot stop sampling. Keep the newest severe captures
        # under sustained output backpressure and prefer them to a short warning.
        with self._output_ready:
            if self._output_closed:
                return
            if long:
                self._pending_long.append(warning)
            else:
                self._pending_short = warning
            self._output_ready.notify()

    def _write_warnings(self) -> None:
        while True:
            with self._output_ready:
                self._output_ready.wait_for(
                    lambda: bool(self._pending_long) or self._pending_short is not None or self._output_closed,
                )
                long = bool(self._pending_long)
                if long:
                    warning = self._pending_long.popleft()
                elif self._pending_short is not None:
                    warning, self._pending_short = self._pending_short, None
                else:
                    return
            # No sink access while holding either monitor lock.
            lag, frames, episode, context, threads = warning
            _emit_warning(lag, frames, episode, long=long, context={**context, **_host_load(), **shared_pool_usage()}, threads=threads)

    def snapshot(self) -> dict[str, float | int]:
        """Non-destructive rolling window; independent scrape clients cannot erase peaks."""
        with self._lock:
            now = time.monotonic()
            samples = tuple(self._samples)
            count = self._stall_count
            active = max(0, now - self._deadline)
        lags = sorted(lag for at, lag in samples if now - at <= WINDOW_SECONDS)
        p99 = lags[math.ceil(len(lags) * 0.99) - 1] if lags else 0
        return {
            "event_loop_lag_max_ms": round(max(active, lags[-1] if lags else 0) * 1000, 3),
            "event_loop_lag_p99_ms": round(p99 * 1000, 3),
            "event_loop_stalls_total": count,
            "event_loop_window_seconds": int(WINDOW_SECONDS),
        }


@asynccontextmanager
async def monitor_serving_loop(
    app: FastAPI, *, watchdog: LoopStallWatchdog | None = None,
) -> AsyncIterator[None]:
    monitor = watchdog if watchdog is not None else LoopStallWatchdog()
    monitor.start()
    app.state.loop_watchdog = monitor
    try:
        yield
    finally:
        del app.state.loop_watchdog
        await monitor.stop()
