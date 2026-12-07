"""TASK-2878: tasks_create/tasks_update warn when the target already has IN_PROGRESS work."""
import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from llm_bawt.mcp_server import task_tools
from llm_bawt.mcp_server.task_assignment_warning import busy_assignment_warning

NOW = datetime(2026, 1, 2, 12, 0, 0, tzinfo=timezone.utc)


def _iso(seconds_ago: int) -> str:
    return (NOW - timedelta(seconds=seconds_ago)).isoformat().replace("+00:00", "Z")


def _task(short: str, status: str, bot: str = "worker-bot") -> dict[str, Any]:
    return {"id": f"id-{short}", "shortId": short, "title": short, "status": status, "agentBotId": bot}


class FakeApi:
    """GET /tasks honours the agentBotId+status filter; /activity returns per-task rows."""

    def __init__(self, tasks: list[dict], activity: dict[str, list[dict]] | None = None):
        self.tasks = tasks
        self.activity = activity or {}
        self.calls: list[tuple[str, dict]] = []

    async def get(self, path: str, params: dict | None = None) -> Any:
        params = params or {}
        self.calls.append((path, params))
        if path == "/tasks":
            rows = [t for t in self.tasks
                    if t["agentBotId"] == params.get("agentBotId") and t["status"] == params.get("status")]
            return {"tasks": rows, "total": len(rows)}
        if path == "/activity":
            return {"activities": self.activity.get(params["taskId"], [])}
        raise AssertionError(path)


def _warn(api: FakeApi, target: str, written: dict) -> str | None:
    return asyncio.run(busy_assignment_warning(api.get, target, written, now=NOW))


def test_names_the_other_in_progress_card_its_assigner_and_age():
    api = FakeApi([_task("TASK-11", "IN_PROGRESS")], {"id-TASK-11": [
        {"type": "task.updated", "actorId": "worker-bot", "createdAt": _iso(10), "meta": {}},
        {"type": "task.assigned", "actorId": "coord-a", "createdAt": _iso(45), "meta": {"botId": "worker-bot"}},
        {"type": "task.created", "actorId": "coord-b", "createdAt": _iso(600), "meta": {}},
    ]})
    warning = _warn(api, "worker-bot", _task("TASK-12", "QUEUED"))
    assert warning.startswith("worker-bot already has TASK-11 IN_PROGRESS, assigned by coord-a 45 s ago.")


def test_falls_back_to_creation_when_the_card_was_born_assigned():
    api = FakeApi([_task("TASK-11", "IN_PROGRESS")], {"id-TASK-11": [
        {"type": "task.created", "actorId": "coord-b", "createdAt": _iso(3 * 60), "meta": {}},
    ]})
    assert "assigned by coord-b 3 min ago" in _warn(api, "worker-bot", _task("TASK-12", "QUEUED"))


@pytest.mark.parametrize("status", ["WAITING", "QUEUED", "REVIEW", "COMPLETED"])
def test_silent_when_the_target_has_no_other_in_progress_card(status):
    api = FakeApi([_task("TASK-11", status)])
    assert _warn(api, "worker-bot", _task("TASK-12", "QUEUED")) is None


def test_the_written_card_never_counts_against_itself():
    api = FakeApi([_task("TASK-12", "IN_PROGRESS")])
    assert _warn(api, "worker-bot", _task("TASK-12", "IN_PROGRESS")) is None
    assert not [call for call in api.calls if call[0] == "/activity"]


def test_other_bots_cards_and_unfiltered_servers_do_not_count():
    api = FakeApi([_task("TASK-11", "IN_PROGRESS", bot="other-bot")])
    assert _warn(api, "worker-bot", _task("TASK-12", "QUEUED")) is None

    async def unfiltered(path, params=None):  # an older server ignoring agentBotId
        return {"tasks": [_task("TASK-11", "IN_PROGRESS", bot="other-bot")]}
    assert asyncio.run(busy_assignment_warning(unfiltered, "worker-bot", {"id": "x"}, now=NOW)) is None


def test_read_failures_never_fail_the_write():
    async def broken(path, params=None):
        raise RuntimeError("down")
    assert asyncio.run(busy_assignment_warning(broken, "worker-bot", {"id": "x"}, now=NOW)) is None


def test_counts_additional_cards():
    api = FakeApi([_task("TASK-11", "IN_PROGRESS"), _task("TASK-13", "IN_PROGRESS")])
    assert "(+1 more IN_PROGRESS)" in _warn(api, "worker-bot", _task("TASK-12", "QUEUED"))


def _wire(monkeypatch, api: FakeApi, written: dict) -> list[dict]:
    bodies: list[dict] = []

    async def write(path, json=None, headers=None, **_):
        bodies.append(json)
        return {**written, **{k: v for k, v in (json or {}).items() if k == "agentBotId"}}
    monkeypatch.setattr(task_tools, "_api_get", api.get)
    monkeypatch.setattr(task_tools, "_api_patch", write)
    monkeypatch.setattr(task_tools, "_api_post", write)
    return bodies


def test_tasks_update_warns_but_still_writes(monkeypatch):
    api = FakeApi([_task("TASK-11", "IN_PROGRESS")])
    bodies = _wire(monkeypatch, api, _task("TASK-12", "QUEUED"))
    result = asyncio.run(task_tools.update_task(task_id="TASK-12", agent_bot_id="worker-bot", bot_id="coord-a"))
    assert bodies == [{"agentBotId": "worker-bot"}]
    assert result["ok"] is True
    assert result["assignmentWarning"].startswith("worker-bot already has TASK-11 IN_PROGRESS")


def test_tasks_update_without_assignment_reads_nothing(monkeypatch):
    api = FakeApi([_task("TASK-11", "IN_PROGRESS")])
    _wire(monkeypatch, api, _task("TASK-12", "QUEUED"))
    result = asyncio.run(task_tools.update_task(task_id="TASK-12", title="renamed"))
    assert "assignmentWarning" not in result
    assert not [call for call in api.calls if call[0] in ("/tasks", "/activity")]


def test_tasks_update_silent_for_waiting_target(monkeypatch):
    api = FakeApi([_task("TASK-11", "WAITING")])
    _wire(monkeypatch, api, _task("TASK-12", "QUEUED"))
    result = asyncio.run(task_tools.update_task(task_id="TASK-12", agent_bot_id="worker-bot"))
    assert result["ok"] is True and "assignmentWarning" not in result


def test_tasks_create_warns_but_still_creates(monkeypatch):
    api = FakeApi([_task("TASK-11", "IN_PROGRESS")])
    bodies = _wire(monkeypatch, api, _task("TASK-14", "QUEUED"))
    result = asyncio.run(task_tools.create_task(title="new work", agent_bot_id="worker-bot", bot_id="coord-a"))
    assert bodies[0]["agentBotId"] == "worker-bot"
    assert result["shortId"] == "TASK-14"
    assert result["assignmentWarning"].startswith("worker-bot already has TASK-11 IN_PROGRESS")


def test_tasks_create_silent_for_queued_target(monkeypatch):
    api = FakeApi([_task("TASK-11", "QUEUED")])
    _wire(monkeypatch, api, _task("TASK-14", "QUEUED"))
    result = asyncio.run(task_tools.create_task(title="new work", agent_bot_id="worker-bot"))
    assert "assignmentWarning" not in result


# TASK-2898: assignment hands the card over; hold parks it, handoff is surfaced.
def test_tasks_update_sends_hold_and_returns_handoff(monkeypatch):
    handoff = {"state": "held", "botId": "worker-bot"}
    api = FakeApi([_task("TASK-11", "IN_PROGRESS")])
    bodies = _wire(monkeypatch, api, {**_task("TASK-12", "QUEUED"), "handoff": handoff})
    result = asyncio.run(task_tools.update_task(task_id="TASK-12", agent_bot_id="worker-bot", hold=True))
    assert bodies == [{"agentBotId": "worker-bot", "hold": True}]
    assert result["handoff"] == handoff and "assignmentWarning" not in result


def test_tasks_create_returns_handoff_without_warning(monkeypatch):
    handoff = {"state": "queued_behind", "botId": "worker-bot", "behind": "TASK-11"}
    api = FakeApi([_task("TASK-11", "IN_PROGRESS")])
    bodies = _wire(monkeypatch, api, {**_task("TASK-14", "QUEUED"), "handoff": handoff})
    result = asyncio.run(task_tools.create_task(title="new work", agent_bot_id="worker-bot"))
    assert "hold" not in bodies[0]
    assert result["handoff"] == handoff and "assignmentWarning" not in result
