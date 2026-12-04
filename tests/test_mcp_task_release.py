"""TASK-2717: tasks_update(release=...) tags a card on BawtHub's Releases page."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from llm_bawt.mcp_server import task_tools


def _fakes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    calls: list[tuple[str, Any]] = []

    async def fake_get(path: str, **_kw: Any) -> Any:
        calls.append(("get", path))
        if path == "/releases":
            return {"next": {"name": "v0.1.144"}}
        return {"shortId": "TASK-9"}

    async def fake_post(path: str, json: Any = None, **_kw: Any) -> Any:
        calls.append(("post", path, json))
        return {"name": "v0.1.144", "tasks": [{"shortId": "TASK-9", "components": json["tasks"][0]["components"]}]}

    async def no_patch(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("a release-only update sends no task PATCH")

    monkeypatch.setattr(task_tools, "_api_get", fake_get)
    monkeypatch.setattr(task_tools, "_api_post", fake_post)
    monkeypatch.setattr(task_tools, "_api_patch", no_patch)
    return calls


def test_next_resolves_the_soonest_planned_release(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fakes(monkeypatch)
    result = asyncio.run(task_tools.update_task("task-9", release="next", release_components=["frontend"]))
    assert result == {"ok": True, "release": "v0.1.144", "task": "TASK-9", "components": ["frontend"]}
    assert calls[-1] == ("post", "/releases/v0.1.144/tasks",
                         {"tasks": [{"task": "TASK-9", "components": ["frontend"]}]})


def test_a_cuid_is_resolved_to_its_short_id(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fakes(monkeypatch)
    result = asyncio.run(task_tools.update_task("cmx123", release="v0.1.150"))
    assert result["task"] == "TASK-9"
    assert ("get", "/tasks/cmx123") in calls
    assert calls[-1][1] == "/releases/v0.1.150/tasks"


def test_a_combined_update_reports_the_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    """TASK-2779: release plus other fields must say the tag landed."""
    calls = _fakes(monkeypatch)

    async def fake_patch(path: str, json: Any = None, **_kw: Any) -> Any:
        calls.append(("patch", path, json))
        return {"id": "cmx9", "shortId": "TASK-9", "status": "IN_PROGRESS"}

    monkeypatch.setattr(task_tools, "_api_patch", fake_patch)
    result = asyncio.run(task_tools.update_task(
        "TASK-9", status="IN_PROGRESS", release="next", release_components=["app"]))
    assert result["ok"] is True
    assert result["updated"] == ["release", "status"]
    assert result["release"] == {"name": "v0.1.144", "components": ["app"]}
    assert ("post", "/releases/v0.1.144/tasks",
            {"tasks": [{"task": "TASK-9", "components": ["app"]}]}) in calls
