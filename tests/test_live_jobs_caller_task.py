"""TASK-3250: a live job names the card its submitting turn worked on."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

from llm_bawt.ops import live_jobs


class _Engine:
    @contextmanager
    def connect(self):
        yield object()


def _jobs(*turns):
    return [{"id": f"j{i}", "caller": {"turn_id": t}} for i, t in enumerate(turns)]


def test_caller_task_from_turn(monkeypatch):
    found = [SimpleNamespace(turn_id="t1", task_ref="TASK-12"),
             SimpleNamespace(turn_id="t2", task_ref="cuid-abc")]
    monkeypatch.setattr("llm_bawt.turn_task.resolve_turn_tasks", lambda conn, turn_ids: found)
    monkeypatch.setattr(live_jobs, "_SHORT_IDS", {"cuid-abc": "TASK-34"})
    jobs = live_jobs.attach_caller_task(_Engine(), _jobs("t1", "t2", "t3", None))
    assert [j["caller"].get("task") for j in jobs] == ["TASK-12", "TASK-34", None, None]


def test_lookup_failure_leaves_jobs_unchanged(monkeypatch):
    def boom(conn, turn_ids):
        raise RuntimeError("db down")
    monkeypatch.setattr("llm_bawt.turn_task.resolve_turn_tasks", boom)
    jobs = live_jobs.attach_caller_task(_Engine(), _jobs("t1"))
    assert "task" not in jobs[0]["caller"]


def test_unresolvable_cuid_is_not_cached_on_error(monkeypatch):
    monkeypatch.setattr(live_jobs, "_SHORT_IDS", {})
    import httpx

    def fail(*a, **k):
        raise httpx.ConnectError("no")
    monkeypatch.setattr(httpx, "get", fail)
    assert live_jobs._short_id("cuid-x") is None
    assert "cuid-x" not in live_jobs._SHORT_IDS
