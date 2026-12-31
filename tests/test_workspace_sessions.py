"""The bridge's own copies of workspace sessions (TASK-4939)."""
from __future__ import annotations

import asyncio
import json

import pytest

from claude_code_bridge import workspace_sessions as ws

SID = "11111111-2222-3333-4444-555555555555"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(ws.Path, "home", lambda: tmp_path)
    return ws.WorkspaceSessions("sample-a:alice")


def test_reported_lines_are_kept_in_order_and_found_by_id(store):
    key = {"project_key": "-workspace-sample-a-alice", "session_id": SID}
    asyncio.run(store.append(key, [{"type": "user", "uuid": "1"}]))
    asyncio.run(store.append(key, [{"type": "assistant", "uuid": "2"}]))
    asyncio.run(store.append({**key, "subpath": "subagents/agent-x"}, [{"type": "user", "uuid": "3"}]))
    path = ws.find(SID)
    assert [json.loads(line)["uuid"] for line in path.read_text().splitlines()] == ["1", "2"]
    assert (path.parent / SID / "subagents" / "agent-x.jsonl").is_file()
    assert asyncio.run(store.load(key)) is None


@pytest.mark.parametrize("bad", [
    {"project_key": "..", "session_id": SID},
    {"project_key": "p", "session_id": "../x"},
    {"project_key": "p", "session_id": SID, "subpath": "../../x"},
    {"project_key": "p", "session_id": SID, "subpath": "/etc/x"},
])
def test_a_name_cannot_leave_the_folder(store, tmp_path, bad):
    with pytest.raises(ValueError):
        asyncio.run(store.append(bad, [{"type": "user"}]))
    assert not list(tmp_path.rglob("*.jsonl"))


def test_an_unknown_or_wild_id_finds_nothing(store):
    asyncio.run(store.append({"project_key": "p", "session_id": SID}, [{"type": "user"}]))
    assert ws.find("*") is None and ws.find("other") is None
