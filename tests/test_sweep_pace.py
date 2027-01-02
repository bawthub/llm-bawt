"""TASK-5203: a cleanup waits out live calls, and stops for the night in time."""
from types import SimpleNamespace

import pytest

from llm_bawt.service.jobs import pacing
from llm_bawt.service.scheduler import ORPHANED_RUN_TIMEOUT


@pytest.fixture
def clock(monkeypatch):
    state = SimpleNamespace(now=0.0, call_ends_at=0.0, down=False)

    def sleep(seconds):
        state.now += seconds

    def live_calls(asked_by, *, timeout):
        if state.down:
            raise OSError("down")
        return [{"bot_id": "ada"}] if state.now < state.call_ends_at else []

    monkeypatch.setattr(pacing, "time", SimpleNamespace(monotonic=lambda: state.now, sleep=sleep))
    monkeypatch.setattr(pacing, "live_calls", live_calls)
    return state


def test_it_only_rests_when_nobody_is_on_a_call(clock):
    assert pacing.SweepPace()(2.0) is False
    assert clock.now == 2.0


def test_it_waits_for_the_call_to_end(clock):
    clock.call_ends_at = 600
    assert pacing.SweepPace()(0) is False
    assert 600 <= clock.now <= 600 + pacing.CALL_RECHECK_SECONDS


def test_a_call_that_goes_on_ends_the_sweep_before_it_is_taken_for_dead(clock):
    clock.call_ends_at = float("inf")
    assert pacing.SweepPace()(2.0) is True
    assert clock.now < ORPHANED_RUN_TIMEOUT.total_seconds()


def test_a_long_backlog_stops_for_the_night(clock):
    pace = pacing.SweepPace()
    clock.now = pacing.SWEEP_SECONDS
    assert pace(2.0) is True


def test_a_voice_server_that_is_down_does_not_hold_the_sweep(clock):
    clock.down = True
    assert pacing.SweepPace()(2.0) is False
