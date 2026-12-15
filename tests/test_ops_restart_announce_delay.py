"""TASK-3250: restarts wait long enough for their dispatching row to reach browsers."""

from llm_bawt.ops.worker import RESTART_ANNOUNCE_SECONDS, start_delay


def _snap(category, delay):
    return {"operation": {"category": category}, "execution": {"start_delay_seconds": delay}}


def test_zero_delay_restart_gets_announce_floor():
    assert start_delay(_snap("restart", 0)) == RESTART_ANNOUNCE_SECONDS


def test_longer_restart_delay_is_kept():
    assert start_delay(_snap("restart", 10)) == 10


def test_other_categories_unchanged():
    assert start_delay(_snap("configuration", 0)) == 0
    assert start_delay({"execution": {"start_delay_seconds": 0}}) == 0
