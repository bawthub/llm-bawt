"""TASK-2698: a held background wait is not an SDK hang.

Reproduces the Dec 1 sequence: the model launches a background task, its
first result is held for it (TASK-595), and the CLI stays silent while the
task runs. The watchdog's 300 s SDK-idle limit used to end that turn; the
run's own background bound must govern the wait instead.
"""

from __future__ import annotations

import asyncio

import pytest
from claude_agent_sdk import ResultMessage

from claude_code_bridge.active_run import DEFAULT_BACKGROUND_WAIT_MAX_S
from claude_code_bridge.turn_watchdog import TurnWatchdog, TurnWatchdogTimeout
from tests import virtual_clock
from tests.test_claude_active_run_background_tasks import NOTE, _notified, _started
from tests.test_claude_active_run_next_steer import _FakeClient, _result, _run

IDLE_TIMEOUT_S = 300.0
TASK_RUNTIME_S = 400.0  # past the SDK-idle limit, inside the background bound


async def _drive(frames_after_hold: list, *, silence_s: float) -> tuple[list, float]:
    """Run the send handler's loop: watchdog.receive_next over run.messages()."""
    loop = asyncio.get_running_loop()
    client = _FakeClient()
    for frame in (_started("bg1"), _result("launched, standing by")):
        client._query.frames.put_nowait(frame)
    run = _run(client, background_tasks=True)
    watchdog = TurnWatchdog(
        IDLE_TIMEOUT_S,
        clock=loop.time,
        background_wait=run.background_wait_remaining,
    )

    async def _report_later() -> None:
        await asyncio.sleep(silence_s)
        for frame in frames_after_hold:
            client._query.frames.put_nowait(frame)

    reporter = asyncio.create_task(_report_later())
    stream = run.messages()
    began = loop.time()
    yielded: list = []
    try:
        while True:
            msg = await watchdog.receive_next(
                stream, request_id="req-bg", session_key="gavel:operator",
            )
            yielded.append(msg)
            if isinstance(msg, ResultMessage):
                return yielded, loop.time() - began
    finally:
        reporter.cancel()
        await asyncio.gather(reporter, return_exceptions=True)
        await stream.aclose()
        run.mark_completed()


def test_held_background_wait_outlives_the_sdk_idle_limit() -> None:
    frames = [_notified("bg1"), {**_result("gate passed, merged"), **NOTE}]
    yielded, elapsed = virtual_clock.run_timing(_drive(frames, silence_s=TASK_RUNTIME_S))
    results = [m.result for m in yielded if isinstance(m, ResultMessage)]
    assert results == ["gate passed, merged"]
    # timing-ok: virtual clock (run_timing): loop.time() is exact and never waits
    assert elapsed >= TASK_RUNTIME_S


def test_background_task_past_its_bound_still_ends_the_turn() -> None:
    async def run() -> float:
        began = asyncio.get_running_loop().time()
        with pytest.raises(TurnWatchdogTimeout) as raised:
            await _drive([], silence_s=DEFAULT_BACKGROUND_WAIT_MAX_S * 2)
        assert raised.value.phase == "background_wait"
        # Re-running the turn in a fresh session would repeat the work.
        assert raised.value.retry_fresh_session is False
        return asyncio.get_running_loop().time() - began

    elapsed = virtual_clock.run_timing(run())
    # timing-ok: virtual clock (run_timing): loop.time() is exact and never waits
    assert DEFAULT_BACKGROUND_WAIT_MAX_S <= elapsed < DEFAULT_BACKGROUND_WAIT_MAX_S + IDLE_TIMEOUT_S


def test_silent_cli_before_any_hold_still_hits_sdk_idle() -> None:
    async def run() -> None:
        loop = asyncio.get_running_loop()
        client = _FakeClient()
        run_ = _run(client, background_tasks=True)
        watchdog = TurnWatchdog(
            IDLE_TIMEOUT_S, clock=loop.time,
            background_wait=run_.background_wait_remaining,
        )
        stream = run_.messages()
        try:
            with pytest.raises(TurnWatchdogTimeout) as raised:
                await watchdog.receive_next(
                    stream, request_id="req-idle", session_key="gavel:operator",
                )
            assert raised.value.phase == "sdk_idle"
        finally:
            await stream.aclose()
            run_.mark_completed()

    virtual_clock.run_timing(run())


def test_notification_turn_in_progress_uses_ordinary_rules() -> None:
    """Once a task reports and the model runs again, silence is a hang again."""
    async def run() -> None:
        client = _FakeClient()
        run_ = _run(client, background_tasks=True)
        run_.note_task_frame("task_started", "bg1", None)
        run_.note_task_frame("task_started", "bg2", None)
        run_._background_hold(object(), None)  # first result held
        run_._background_result = object()
        assert run_.background_wait_remaining() == pytest.approx(DEFAULT_BACKGROUND_WAIT_MAX_S)
        run_._injected_notification_active = True  # bg1 reported; model running
        assert run_.background_wait_remaining() is None
        run_.mark_completed()

    virtual_clock.run_timing(run())


# --- Second layer: an expired limit checks the process tree first ---------

from claude_code_bridge.run_teardown import ProcTable  # noqa: E402
from claude_code_bridge.turn_activity import TreeActivityProbe, TreeSample  # noqa: E402
from claude_code_bridge.turn_watchdog import (  # noqa: E402
    ACTIVITY_EXTENSION_SECONDS,
    ACTIVITY_SAMPLE_SECONDS,
    MAX_OVERRUN_SECONDS,
)


class _ScriptedProbe(TreeActivityProbe):
    """CPU ticks grow until ``busy_until`` seconds after ``origin``."""

    def __init__(self, busy_until: float, *, names=("sleep",), late=(), gone: bool = False) -> None:
        super().__init__(lambda: 1, ticks_per_second=100)
        self.busy_until = busy_until
        self._names = names
        self._late = late  # children that appear after the first sample
        self._sampled = False
        self._gone = gone
        self._ticks = 0
        self.origin = 0.0

    def sample(self, at: float) -> TreeSample | None:
        if self._gone:
            return None
        if at - self.origin <= self.busy_until:
            self._ticks += 500  # 5 s of CPU since the last sample
        names = {1: "claude", **{10 + i: n for i, n in enumerate(self._names)}}
        if self._sampled:
            names.update({50 + i: n for i, n in enumerate(self._late)})
        self._sampled = True
        ticks = {(pid, 1): self._ticks if pid == 1 else 0 for pid in names}
        return TreeSample(at=at, root=(1, 1), ticks=ticks, names=names)


async def _silent(seconds: float):
    await asyncio.sleep(seconds)
    yield "late message"


def _expire(probe, silence_s: float) -> tuple[object, float]:
    async def run():
        loop = asyncio.get_running_loop()
        watchdog = TurnWatchdog(IDLE_TIMEOUT_S, clock=loop.time, activity=probe)
        began = probe.origin = loop.time()
        try:
            msg = await watchdog.receive_next(
                _silent(silence_s), request_id="req-act", session_key="al:operator",
            )
        except TurnWatchdogTimeout as exc:
            return exc, loop.time() - began
        return msg, loop.time() - began

    return virtual_clock.run_timing(run())


def test_busy_tree_extends_an_expired_idle_limit(caplog) -> None:
    busy_for = IDLE_TIMEOUT_S + 200
    with caplog.at_level("WARNING", logger="claude_code_bridge"):
        outcome, elapsed = _expire(_ScriptedProbe(busy_until=busy_for), silence_s=busy_for)
    assert outcome == "late message"
    # timing-ok: virtual clock (run_timing): loop.time() is exact and never waits
    assert elapsed == busy_for
    assert any("watchdog_extended" in r.message and "phase=sdk_idle" in r.message
               and "cpu_s=5.00" in r.message for r in caplog.records)


def test_idle_tree_still_ends_the_turn_after_one_sample() -> None:
    outcome, elapsed = _expire(_ScriptedProbe(busy_until=0.0), silence_s=IDLE_TIMEOUT_S * 3)
    assert isinstance(outcome, TurnWatchdogTimeout)
    assert outcome.phase == "sdk_idle" and outcome.retry_fresh_session
    # timing-ok: virtual clock (run_timing): loop.time() is exact and never waits
    assert elapsed == IDLE_TIMEOUT_S + ACTIVITY_SAMPLE_SECONDS


def test_tree_that_goes_quiet_ends_one_extension_later() -> None:
    busy_for = IDLE_TIMEOUT_S + 100
    outcome, elapsed = _expire(_ScriptedProbe(busy_until=busy_for), silence_s=IDLE_TIMEOUT_S * 3)
    assert isinstance(outcome, TurnWatchdogTimeout)
    # timing-ok: virtual clock (run_timing): loop.time() is exact and never waits
    assert busy_for < elapsed <= busy_for + ACTIVITY_EXTENSION_SECONDS


def test_busy_loop_ends_at_the_hard_ceiling() -> None:
    outcome, elapsed = _expire(
        _ScriptedProbe(busy_until=10**9, names=("bash", "grep")), silence_s=10**8,
    )
    assert isinstance(outcome, TurnWatchdogTimeout)
    assert "overrun ceiling" in str(outcome) and "bash, grep" in str(outcome)
    # timing-ok: virtual clock (run_timing): loop.time() is exact and never waits
    assert elapsed == IDLE_TIMEOUT_S + MAX_OVERRUN_SECONDS


def test_vanished_cli_ends_the_turn_at_the_limit() -> None:
    outcome, elapsed = _expire(_ScriptedProbe(busy_until=10**9, gone=True), silence_s=10**6)
    assert isinstance(outcome, TurnWatchdogTimeout)
    # timing-ok: virtual clock (run_timing): loop.time() is exact and never waits
    assert elapsed == IDLE_TIMEOUT_S


def _write_stat(root, pid: int, comm: str, utime: int, children: str = "", state: str = "S") -> None:
    proc = root / str(pid)
    (proc / "task" / str(pid)).mkdir(parents=True, exist_ok=True)
    fields = [state] + ["0"] * 10 + [str(utime), "0", "0", "0"] + ["0"] * 4 + ["4242", "0", "0"]
    (proc / "stat").write_text(f"{pid} ({comm}) " + " ".join(fields) + "\n")
    (proc / "task" / str(pid) / "children").write_text(children)


def test_probe_reads_cpu_and_new_processes_from_proc(tmp_path) -> None:
    _write_stat(tmp_path, 77, "claude", 100)
    table = ProcTable(tmp_path)
    assert table.cpu_ticks(77) == 100 and table.name(77) == "claude"
    probe = TreeActivityProbe(lambda: 77, procs=table, ticks_per_second=100)
    first = probe.sample(0.0)
    quiet = probe.compare(first, probe.sample(30.0))
    assert not quiet.active and quiet.live_processes == 1

    _write_stat(tmp_path, 77, "claude", 101, children="88")  # 0.01 s: idle noise
    _write_stat(tmp_path, 88, "grep (x)", 0)
    spawned = probe.compare(first, probe.sample(30.0))
    assert spawned.active and spawned.new_processes == 1 and spawned.names == ("grep (x)",)

    second = probe.sample(30.0)
    _write_stat(tmp_path, 77, "claude", 200, children="88")
    busy = probe.compare(second, probe.sample(60.0))
    assert busy.active and busy.cpu_seconds == 0.99 and busy.new_processes == 0
    assert TreeActivityProbe(lambda: None, procs=table).sample(0.0) is None

    # An unreaped zombie child is not live work.
    _write_stat(tmp_path, 88, "grep (x)", 0, state="Z")
    after_exit = probe.sample(90.0)
    assert after_exit.children_since(first) == ()


async def _init_then_silent(seconds: float):
    yield "init"
    await asyncio.sleep(seconds)
    yield "late message"


def _held_wait(probe, silence_s: float):
    async def run():
        loop = asyncio.get_running_loop()
        began = probe.origin = loop.time()
        watchdog = TurnWatchdog(
            IDLE_TIMEOUT_S, clock=loop.time, activity=probe,
            background_wait=lambda: DEFAULT_BACKGROUND_WAIT_MAX_S - (loop.time() - began),
        )
        stream = _init_then_silent(silence_s)
        try:
            await watchdog.receive_next(stream, request_id="req-held", session_key="gavel:operator")
            # The turn's process tree is sampled here, once the CLI is up.
            msg = await watchdog.receive_next(
                stream, request_id="req-held", session_key="gavel:operator",
            )
        except TurnWatchdogTimeout as exc:
            return exc, loop.time() - began
        return msg, loop.time() - began

    return virtual_clock.run_timing(run())


def test_held_wait_on_a_quiet_live_child_outlives_the_background_bound() -> None:
    """A background ssh waiting on a remote gate uses no CPU but is the work."""
    silence = DEFAULT_BACKGROUND_WAIT_MAX_S + 1500
    probe = _ScriptedProbe(busy_until=0.0, names=("node",), late=("ssh",))
    outcome, elapsed = _held_wait(probe, silence)
    assert outcome == "late message"
    # timing-ok: virtual clock (run_timing): loop.time() is exact and never waits
    assert elapsed == silence


@pytest.mark.parametrize("helpers", [(), ("node",)], ids=["no_child", "idle_mcp_helper"])
def test_held_wait_with_no_child_of_this_turn_ends_after_one_sample(helpers) -> None:
    """A persistent helper that predates the turn (stdio MCP server) is not held work."""
    outcome, elapsed = _held_wait(_ScriptedProbe(busy_until=0.0, names=helpers), 10**6)
    assert isinstance(outcome, TurnWatchdogTimeout) and outcome.phase == "background_wait"
    # timing-ok: virtual clock (run_timing): loop.time() is exact and never waits
    assert elapsed == DEFAULT_BACKGROUND_WAIT_MAX_S + ACTIVITY_SAMPLE_SECONDS
