"""TASK-2808: companion_memory_search reads the caller's own moments and digests."""

import asyncio
import json
from datetime import date, datetime
from types import SimpleNamespace

import pytest

from llm_bawt.integrations.bawthub_mcp.client import DEFAULT_ALLOWLIST
from llm_bawt.memory.companion_digests import Digest
from llm_bawt.memory_switch import is_memory_tool
from llm_bawt.mcp_server import companion_memory_tools as tool
from llm_bawt.task_turn_context import TaskTurnContextError


def _moment(mid, what, *, status="active", sig=7, told=datetime(2026, 11, 2, 9), **extra):
    return {"id": mid, "what": what, "kind": "milestone", "when_happened": None, "told_at": told,
            "significance": sig, "sensitivity": "normal", "follow_up_after": None,
            "status": status, **extra}


MOMENTS = [
    _moment("m-1", "They started a new job at the bakery", sig=8),
    _moment("m-2", "Their sister moved to Lisbon", sig=6, sensitivity="tender"),
    _moment("m-3", "Their dog had surgery on its paw", status="muted"),
    _moment("m-4", "They finished the marathon", status="resolved",
            told=datetime(2026, 3, 1, 9), when_happened=date(2026, 2, 28)),
]
DIGESTS = [
    Digest("week", date(2026, 11, 2), "Talked about settling into the bakery job.", "h1"),
    Digest("month", date(2026, 3, 1), "Training for and running the marathon.", "h2"),
]


@pytest.fixture
def store(monkeypatch):
    seen = []
    monkeypatch.setattr(tool, "load_moments", lambda conn, bot: seen.append(bot) or list(MOMENTS))
    monkeypatch.setattr(tool, "load_digests", lambda conn, bot: list(DIGESTS))
    return seen


def test_finds_a_moment_and_digest_by_words(store):
    out = tool.search("conn", "fixture-bot", "how is the bakery job going")
    assert [m["id"] for m in out["moments"]] == ["m-1"]
    assert out["digests"][0]["start"] == "2026-11-02"
    assert store == ["fixture-bot"]


def test_muted_moments_never_come_back(store):
    assert tool.search("conn", "fixture-bot", "dog surgery paw")["moments"] == []
    listed = tool.search("conn", "fixture-bot", "")["moments"]
    assert "m-3" not in {m["id"] for m in listed}
    assert [m["id"] for m in listed][:1] == ["m-1"]  # empty query: most significant first


def test_resolved_tender_and_filters(store):
    out = tool.search("conn", "fixture-bot", "marathon")
    assert out["moments"][0]["status"] == "resolved"
    assert tool.search("conn", "fixture-bot", "sister")["moments"][0]["tender"] is True
    recent = tool.search("conn", "fixture-bot", "marathon", since=date(2026, 6, 1))
    assert recent == {"query": "marathon", "moments": [], "digests": []}
    only = tool.search("conn", "fixture-bot", "bakery", kind="digests", limit=1)
    assert only["moments"] == [] and len(only["digests"]) == 1


def _call(monkeypatch, *, bot="fixture-bot", on=True, **args):
    monkeypatch.setattr(tool, "current_task_turn_context", lambda: SimpleNamespace(bot_id=bot))
    monkeypatch.setattr(tool, "companion_memory_on", lambda b: on)
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda _c: SimpleNamespace(
        connect=lambda: _Conn()))
    return json.loads(asyncio.run(tool.companion_memory_search(**args)))


class _Conn:
    def __enter__(self):
        return "conn"

    def __exit__(self, *exc):
        return False


def test_tool_uses_signed_caller_and_companion_gate(monkeypatch, store):
    assert _call(monkeypatch, query="bakery")["moments"][0]["id"] == "m-1"
    assert store == ["fixture-bot"]
    assert _call(monkeypatch, on=False, query="bakery")["error"] == "companion_memory_off"
    assert _call(monkeypatch, query="x", since="soon")["error"] == "invalid_request"


def test_tool_refuses_without_a_turn(monkeypatch):
    def refuse():
        raise TaskTurnContextError("missing")
    monkeypatch.setattr(tool, "current_task_turn_context", refuse)
    out = json.loads(asyncio.run(tool.companion_memory_search(query="x")))
    assert out["error"] == "unauthorized"


def test_not_hidden_by_old_switch_and_chat_bots_get_it():
    assert not is_memory_tool("companion_memory_search")
    assert "companion_memory_search" in DEFAULT_ALLOWLIST
