"""TASK-1231B: a bridge shutdown cancel is stamped ``abort_cause=host_shutdown``.

Before this, SIGTERM left fire-and-forget sends to be cancelled by
``asyncio.run`` teardown after the publisher closed, and the terminal they did
publish was indistinguishable from a user Stop.
"""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import Mock

import pytest

from agent_bridge.abort_contract import HOST_SHUTDOWN
from agent_bridge.changed_file_lifecycle import ChangedFileLifecycleMixin
from agent_bridge.events import AgentEventKind
from agent_bridge.run_contract import UNATTEMPTED, TeardownReport
from agent_bridge.session_queue import SessionQueue
from claude_code_bridge.bridge import ClaudeCodeBridge
from tests.claude_bridge_parts import tool_approvals
from tests.test_claude_code_send_boundaries import (
    CANCELLED,
    SESSION,
    _SDKStream,
    _SendHarness,
)

SHUTDOWN = {**CANCELLED, "abort_cause": HOST_SHUTDOWN}


def _run_dones(harness, request_id):
    return [call for call in harness._publisher.publish_run_done.call_args_list
            if call.args[0] == request_id]


def _terminal_raw(harness, request_id, *, teardown=None):
    terminal, = harness.terminal(request_id)
    done, = _run_dones(harness, request_id)
    if teardown is not None:
        assert done.kwargs == {"teardown": teardown}
    return terminal


def test_shutdown_stamps_running_and_queued_sends(monkeypatch):
    async def run():
        harness = _SendHarness()
        sdk = _SDKStream()
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: sdk)
        running = harness.send()
        await sdk.waiting.wait()
        queued = harness.send("queued")
        await harness.queued.wait()
        assert len(harness._session_queue.cancel_all(cause=HOST_SHUTDOWN)) == 2
        await asyncio.gather(running, queued, return_exceptions=True)
        # TASK-1233: a shutdown publishes before the teardown, so nothing is
        # claimed about it.
        active = _terminal_raw(harness, "turn-request", teardown=UNATTEMPTED)
        assert active.raw == SHUTDOWN
        assert active.text == "partial answer"  # partial kept, still aborted
        # Never ran, so nothing it started can still be running.
        queued_terminal = _terminal_raw(harness, "queued", teardown=TeardownReport(exited=True))
        assert queued_terminal.raw == SHUTDOWN
    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_user_abort_keeps_historical_shape_through_a_later_shutdown(monkeypatch):
    async def run():
        harness = _SendHarness()
        sdk = _SDKStream(delay_disconnect=True)
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: sdk)
        send = harness.send()
        await sdk.waiting.wait()
        abort = asyncio.create_task(harness.abort())
        try:
            await sdk.disconnect_entered.wait()
            # Shutdown arrives while the user Stop is still cleaning up.
            harness._session_queue.cancel_all(cause=HOST_SHUTDOWN)
            for _ in range(5):
                await asyncio.sleep(0)
            # The terminal was published before the teardown; the send itself
            # keeps the session until its teardown ends (TASK-1232 P4, PE1).
            # A user Stop's done waits for that teardown (TASK-1233); the
            # later shutdown does not move it earlier.
            terminal, = harness.terminal("turn-request")
            assert terminal.raw == CANCELLED
            assert not _run_dones(harness, "turn-request")
            assert not send.done()
        finally:
            sdk.release_disconnect.set()
            await asyncio.gather(abort, send, return_exceptions=True)
        assert _terminal_raw(harness, "turn-request",
                             teardown=TeardownReport("ok", "none", False)).raw == CANCELLED
    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_shutdown_during_sdk_setup_is_stamped(monkeypatch):
    async def run():
        harness = _SendHarness()
        sdk = _SDKStream()
        connecting = asyncio.Event()

        async def connect(prompt):
            connecting.set()
            await asyncio.Event().wait()

        sdk.connect = connect
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: sdk)
        send = harness.send()
        await connecting.wait()
        harness._session_queue.cancel_all(cause=HOST_SHUTDOWN)
        await asyncio.gather(send, return_exceptions=True)
        assert _terminal_raw(harness, "turn-request", teardown=UNATTEMPTED).raw == SHUTDOWN
    asyncio.run(asyncio.wait_for(run(), timeout=5))


class _FileWorkHarness(_SendHarness):
    """A send in a code folder: the real event queue, with a slow end snapshot."""

    SHUTDOWN_SEND_GRACE_SECONDS = 5.0
    _cwd = "/app"
    _publish_run_event_with_changed_file = ChangedFileLifecycleMixin._publish_run_event_with_changed_file

    def __init__(self):
        super().__init__()
        del self._end_changed_file_request  # the real one
        self.snapshot = threading.Event()
        observer = Mock()
        observer.observing.return_value = True
        observer.finish.side_effect = lambda *a, **kw: (self.snapshot.wait(5), ([], []))[1]
        self._turn_snapshot_observer = lambda: observer

    def ending(self):
        """What a reader sees: the final event and ``done``, in order."""
        return [
            call.args[1].raw if call[0] == "publish_run_event" else call.kwargs["teardown"]
            for call in self._publisher.mock_calls
            if call[0] == "publish_run_done"
            or call[0] == "publish_run_event" and call.args[1].kind == AgentEventKind.ASSISTANT_DONE
        ]


@pytest.mark.parametrize("snapshot_outlasts_grace", [False, True])
def test_shutdown_reports_a_cut_off_turn_before_its_done(monkeypatch, snapshot_outlasts_grace):
    """Audit N002: readers stop at ``done``, so the cancelled marker comes first."""
    async def run():
        harness = _FileWorkHarness()
        sdk = _SDKStream()
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **kw: sdk)
        send = harness.send()
        await sdk.waiting.wait()
        if snapshot_outlasts_grace:
            harness.SHUTDOWN_SEND_GRACE_SECONDS = 0.05
        else:
            threading.Timer(0.05, harness.snapshot.set).start()
        await ClaudeCodeBridge._cancel_sends_for_shutdown(harness)
        expected = [SHUTDOWN, TeardownReport(exited=False) if snapshot_outlasts_grace else UNATTEMPTED]
        assert harness.ending() == expected
        harness.snapshot.set()
        await asyncio.gather(send, return_exceptions=True)
        assert harness.ending() == expected  # each exactly once
    asyncio.run(asyncio.wait_for(run(), timeout=8))


# -- ClaudeCodeBridge.stop ordering -------------------------------------------


def _bridge(order):
    bridge = ClaudeCodeBridge.__new__(ClaudeCodeBridge)
    bridge._session_queue = SessionQueue()
    bridge._run_terminals = {}
    bridge._command_task = bridge._cleanup_task = None
    bridge.approvals = tool_approvals()
    bridge._publisher = Mock()
    bridge._publisher.close.side_effect = lambda: order.append("publisher.close")
    return bridge


def _register_send(bridge, order, *, cleanup=None):
    """Register one send; its cancel handler records the cause it saw.

    Callers must ``_finish`` the task so a regression fails the test instead
    of leaving a never-ending cleanup for ``asyncio.run`` teardown.
    """
    entered = asyncio.Event()

    async def on_cancel():
        if cleanup is not None:
            await cleanup()
        cause = bridge._session_queue.cancel_cause(SESSION, "r")
        order.append(f"terminal:{cause}")

    async def send():
        async with bridge._session_queue.active(SESSION, request_id="r", on_cancel=on_cancel):
            entered.set()
            await asyncio.Event().wait()

    return asyncio.create_task(send()), entered


async def _finish(task, *events):
    for event in events:
        event.set()
    task.cancel()
    await asyncio.wait({task}, timeout=1)


def test_stop_publishes_shutdown_terminal_before_closing_publisher():
    async def run():
        order: list[str] = []
        bridge = _bridge(order)
        task, entered = _register_send(bridge, order)
        try:
            await entered.wait()
            await bridge.stop()
            assert task.cancelled()
            assert order == [f"terminal:{HOST_SHUTDOWN}", "publisher.close"]
        finally:
            await _finish(task)
    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_stop_closes_the_listener_before_cancelling_sends():
    # A send the listener admits after cancel_all would never be stamped and
    # would outlive the publisher (Loopy, TASK-1231 r1).
    async def run():
        order: list[str] = []
        bridge = _bridge(order)
        task, entered = _register_send(bridge, order)
        late: list[asyncio.Task] = []

        async def listener():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                order.append("listener.stopped")
                raise

        def admit_late_send(_task):
            # What a live listener does on the next chat.send.
            late.append(_register_send(bridge, order)[0])

        bridge._command_task = asyncio.create_task(listener())
        try:
            await entered.wait()
            task.add_done_callback(lambda t: bridge._command_task.done() or admit_late_send(t))
            await bridge.stop()
            assert late == []
            assert order == ["listener.stopped", f"terminal:{HOST_SHUTDOWN}", "publisher.close"]
        finally:
            await _finish(task)
            for extra in late:
                await _finish(extra)
    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_concurrent_stop_is_single_flight():
    async def run():
        order: list[str] = []
        bridge = _bridge(order)
        release = asyncio.Event()
        task, entered = _register_send(bridge, order, cleanup=release.wait)
        first = second = None
        try:
            await entered.wait()
            first = asyncio.create_task(bridge.stop())
            second = asyncio.create_task(bridge.stop())
            await asyncio.sleep(0.05)
            # Neither caller may close the publisher while publication is pending.
            assert order == []
            release.set()
            await asyncio.wait_for(asyncio.gather(first, second), timeout=2)
            assert order == [f"terminal:{HOST_SHUTDOWN}", "publisher.close"]
            bridge._publisher.close.assert_called_once()
            assert task.cancelled()
        finally:
            await _finish(task, release)
            for stopper in (first, second):
                if stopper is not None:
                    await _finish(stopper)
    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_stop_bounds_wait_on_a_stuck_send(monkeypatch):
    async def run():
        order: list[str] = []
        bridge = _bridge(order)
        monkeypatch.setattr(ClaudeCodeBridge, "SHUTDOWN_SEND_GRACE_SECONDS", 0.05)
        stuck = asyncio.Event()
        task, entered = _register_send(bridge, order, cleanup=stuck.wait)
        try:
            await entered.wait()
            await asyncio.wait_for(bridge.stop(), timeout=2)
            assert task.cancelling()  # shutdown did cancel it
            assert order == ["publisher.close"]
        finally:
            await _finish(task, stuck)
    asyncio.run(asyncio.wait_for(run(), timeout=5))
