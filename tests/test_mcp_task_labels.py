"""TASK-4931: free-form task labels over BawtHub's API.

An update names the labels to add and remove, never the whole list, so a bot
can't drop a label someone else added. A BawtHub without labels ignores the
field and the filter, which must not read as success.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from llm_bawt.mcp_server import task_api, task_tools
from llm_bawt.mcp_server.task_reads import _summary

TASK = {"id": "task-id", "shortId": "TASK-7", "title": "Dark mode", "status": "QUEUED", "labels": ["bot idea"]}
UNLABELED = {key: value for key, value in TASK.items() if key != "labels"}


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def _reply(monkeypatch: pytest.MonkeyPatch, method: str, reply: dict) -> list[tuple[str, dict]]:
    calls: list[tuple[str, dict]] = []

    async def fake(path: str, params: dict | None = None, json: dict | None = None, headers: dict | None = None) -> dict:
        calls.append((path, params if json is None else json))
        return reply

    monkeypatch.setattr(task_tools, method, fake)
    return calls


def test_create_sends_the_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _reply(monkeypatch, "_api_post", TASK)
    created = _run(task_tools.create_task("Dark mode", labels=["Bot Idea"], bot_id="alpha"))
    assert calls[0][1]["labels"] == ["Bot Idea"]
    assert created["labels"] == ["bot idea"]


def test_update_sends_only_the_change(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _reply(monkeypatch, "_api_patch", TASK)
    result = _run(task_tools.update_task("TASK-7", add_labels=["bot idea"], remove_labels=["old"], bot_id="alpha"))
    assert calls == [("/tasks/TASK-7", {"labelsAdd": ["bot idea"], "labelsRemove": ["old"]})]
    assert result["updated"] == ["labelsAdd", "labelsRemove"]
    assert result["task"]["labels"] == ["bot idea"]


def test_update_without_label_support_is_not_reported_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    _reply(monkeypatch, "_api_patch", UNLABELED)
    result = _run(task_tools.update_task("TASK-7", add_labels=["bot idea"], title="Dark mode", bot_id="alpha"))
    assert "no task labels" in result["error"]
    assert result["updated"] == ["title"]


@pytest.mark.parametrize("applied", [True, False])
def test_list_filters_by_label(monkeypatch: pytest.MonkeyPatch, applied: bool) -> None:
    calls = _reply(monkeypatch, "_api_get", {
        "tasks": [TASK], "total": 1, **({"labelFilter": "bot idea"} if applied else {})})
    result = _run(task_tools.list_tasks(label="Bot Idea"))
    assert calls[0][1]["label"] == "Bot Idea"
    if applied:
        assert result["tasks"][0]["labels"] == ["bot idea"]
    else:
        assert "no task labels" in result["error"]


@pytest.mark.parametrize("applied", [True, False])
@pytest.mark.parametrize("rows", ["active", "finished"])
def test_board_filters_by_label(monkeypatch: pytest.MonkeyPatch, applied: bool, rows: str) -> None:
    calls = _reply(monkeypatch, "_api_get", {
        "rows": rows, "filters": {"label": "bot idea"} if applied else {},
        "lanes": [{"id": "todo", "shown": 1, "rows": [TASK]}]})
    result = _run(task_tools.tasks_board(label="Bot Idea", rows=rows))
    assert calls[0][1]["label"] == "Bot Idea"
    if applied:
        assert result["lanes"][0]["rows"][0]["labels"] == ["bot idea"]
    else:
        assert "no task labels" in result["error"]


def test_labels_show_only_on_a_card_that_has_some() -> None:
    for row in (task_api.lean_task, task_api.compact_task, lambda task: _summary(task, None, None, 100)):
        assert row(TASK)["labels"] == ["bot idea"]
        assert "labels" not in row({**TASK, "labels": []})
