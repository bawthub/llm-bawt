"""TASK-2873: companion_remember saves a told moment for the signed caller."""

import asyncio
import json
from datetime import date, datetime
from types import SimpleNamespace

import pytest

from llm_bawt.mcp_server import companion_memory_tools as tool
from llm_bawt.memory import companion_moments as moments
from llm_bawt.task_turn_context import TaskTurnContextError


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows

    def scalar(self):
        return "companion_moments"


class _Conn:
    """Records inserts; SELECT returns the rows held so far."""

    def __init__(self, held):
        self.held = held

    def execute(self, stmt, params=None):
        sql = str(stmt)
        if "INSERT" in sql:
            self.held.append(dict(params, origin="told"))
        if sql.lstrip().startswith("SELECT id, what"):
            return _Result([(r["id"], r["what"]) for r in self.held if (r["b"], r["u"]) == (params["b"], params["u"])])
        return _Result([])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _moment(what="Their sister moved to Lisbon"):
    return moments.Moment(what=what, kind="life_event", significance=7, valence=0.2,
                          arousal=0.5, sensitivity="normal", when_happened=date(2026, 5, 1),
                          follow_up_after=None)


def test_remember_inserts_once_and_dedupes_wording():
    held = []
    conn = _Conn(held)
    told = datetime(2026, 12, 6, 2, 0)
    first, created = moments.remember(conn, "fixture-bot", "sam", _moment(), told_at=told)
    assert created and held[0]["what"] == "Their sister moved to Lisbon"
    again, created_again = moments.remember(
        conn, "fixture-bot", "sam", _moment("their sister moved to Lisbon."), told_at=told)
    assert (again, created_again) == (first, False) and len(held) == 1
    _, other = moments.remember(conn, "other-bot", "sam", _moment(), told_at=told)
    assert other and len(held) == 2
    _, theirs = moments.remember(conn, "fixture-bot", "kim", _moment(), told_at=told)
    assert theirs and len(held) == 3


@pytest.fixture
def call(monkeypatch):
    held = []
    monkeypatch.setattr(tool, "current_task_turn_context", lambda: SimpleNamespace(
        bot_id="fixture-bot", user_id="Sam"))
    state = {"on": True}
    monkeypatch.setattr(tool, "companion_memory_on", lambda b: state["on"])
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine",
                        lambda _c: SimpleNamespace(begin=lambda: _Conn(held)))

    def run(**args):
        return json.loads(asyncio.run(tool.companion_remember(**args)))
    return run, held, state


def test_tool_saves_a_told_moment(call):
    run, held, _ = call
    out = run(what="  They start a new job  on Monday ", kind="milestone",
              when="2026-12-08", feeling=0.9, tender=False)
    assert out["saved"] is True and out["what"] == "They start a new job on Monday"
    row = held[0]
    assert row["b"] == "fixture-bot" and row["u"] == "sam" and row["kind"] == "milestone"
    assert row["sig"] == moments.TOLD_SIGNIFICANCE and row["when"] == date(2026, 12, 8)
    assert row["sens"] == "normal" and row["val"] == 0.9
    assert run(what="They start a new job on Monday")["already_kept"] is True
    assert len(held) == 1


def test_tool_validates_and_gates(call):
    run, held, state = call
    assert run(what="  ")["error"] == "invalid_request"
    assert run(what="x", when="soon")["error"] == "invalid_request"
    assert run(what="x", kind="secret")["error"] == "invalid_request"
    assert run(what="Something tender", tender=True, feeling=-5)["saved"] is True
    assert held[-1]["sens"] == "tender" and held[-1]["val"] == -1.0
    state["on"] = False
    assert run(what="anything")["error"] == "companion_memory_off"


def test_tool_refuses_without_a_turn(monkeypatch):
    def refuse():
        raise TaskTurnContextError("missing")
    monkeypatch.setattr(tool, "current_task_turn_context", refuse)
    out = json.loads(asyncio.run(tool.companion_remember(what="x")))
    assert out["error"] == "unauthorized"
