"""TASK-2717: tasks_update(release=...) tags a card on BawtHub's Releases page."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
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


def test_the_schema_lists_the_component_names() -> None:
    """TASK-5145: bots guessed them. BawtHub's releases.test.ts pins the same names."""
    tools = {tool.name: tool for tool in asyncio.run(task_tools.mcp.list_tools())}
    schema = tools["tasks_update"].input_schema["properties"]["release_components"]
    assert sorted(schema["items"]["enum"]) == [
        "agent-bridge", "app", "cpu-stt", "docconv", "embed", "frontend", "installer",
        "moshi-server", "ops-worker", "pocket-tts", "voice-backend",
    ], "also change RELEASE_COMPONENTS in BawtHub's frontend/server/lib/releases.ts and its test"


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


def _board(monkeypatch: pytest.MonkeyPatch, tags: dict[str, list[str]]) -> dict[str, list[str]]:
    """A stateful fake: TASK-9's release -> components. v0.1.143 has shipped."""
    def status(name: str) -> str:
        return "RELEASED" if name == "v0.1.143" else "PLANNED"

    async def fake_get(path: str, **_kw: Any) -> Any:
        assert path == "/tasks/TASK-9/releases"
        return {"releases": [{"name": n, "status": status(n), "components": c} for n, c in tags.items()]}

    async def fake_post(path: str, json: Any = None, **_kw: Any) -> Any:
        name = path.split("/")[2]
        tags[name] = sorted({*tags.get(name, []), *json["tasks"][0]["components"]})
        return {"name": name, "status": status(name), "tasks": [{"shortId": "TASK-9", "components": tags[name]}]}

    async def fake_delete(path: str, **_kw: Any) -> Any:
        _, _, name, _, short = path.split("/")
        assert short == "TASK-9"
        del tags[name]
        return {}

    monkeypatch.setattr(task_tools, "_api_get", fake_get)
    monkeypatch.setattr(task_tools, "_api_post", fake_post)
    monkeypatch.setattr(task_tools, "_api_delete", fake_delete)
    return tags


def test_none_takes_the_card_off_planned_releases_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """TASK-3860: shipped releases keep the card as history."""
    tags = _board(monkeypatch, {"v0.1.143": ["app"], "v0.1.144": ["app"]})
    result = asyncio.run(task_tools.update_task("TASK-9", release="none"))
    assert result["ok"] is True
    assert result["removedFrom"] == ["v0.1.144"]
    assert tags == {"v0.1.143": ["app"]}


def test_tagging_another_planned_release_moves_the_card(monkeypatch: pytest.MonkeyPatch) -> None:
    tags = _board(monkeypatch, {"v0.1.143": ["app"], "v0.1.144": ["app"]})
    result = asyncio.run(task_tools.update_task("TASK-9", release="v0.1.145", release_components=["frontend"]))
    assert result["movedFrom"] == ["v0.1.144"]
    assert result["components"] == ["app", "frontend"]
    assert tags == {"v0.1.143": ["app"], "v0.1.145": ["app", "frontend"]}


def test_tagging_a_shipped_release_leaves_the_plan_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    tags = _board(monkeypatch, {"v0.1.144": ["app"]})
    result = asyncio.run(task_tools.update_task("TASK-9", release="v0.1.143"))
    assert "movedFrom" not in result
    assert set(tags) == {"v0.1.143", "v0.1.144"}


@pytest.mark.parametrize("blank", [{"release_components": []}, {"release": ""}])
def test_blank_release_fields_do_not_tag_the_card(monkeypatch: pytest.MonkeyPatch, blank: dict[str, Any]) -> None:
    calls = _fakes(monkeypatch)

    async def fake_patch(path: str, json: Any = None, **_kw: Any) -> Any:
        calls.append(("patch", path, json))
        return {"id": "cmx9", "shortId": "TASK-9", "status": "IN_PROGRESS"}

    monkeypatch.setattr(task_tools, "_api_patch", fake_patch)
    result = asyncio.run(task_tools.update_task("task-9", response="done", **blank))
    assert "release" not in result
    assert not any("/releases" in call[1] for call in calls)


def _refused(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    async def fake_patch(*_a: Any, **_kw: Any) -> Any:
        raise error

    monkeypatch.setattr(task_tools, "_api_patch", fake_patch)


def _status_error(code: int, message: str) -> httpx.HTTPStatusError:
    request = httpx.Request("PATCH", "http://bawthub.example/api/tasks/tasks/TASK-9")
    return httpx.HTTPStatusError(
        str(code), request=request, response=httpx.Response(code, request=request, json={"error": message}))


@pytest.mark.parametrize(("error", "expected"), [
    (_status_error(400, "REVIEW needs check_links"),
     "REVIEW needs check_links (the release change was saved; the other fields were not)"),
    # Neither says whether the write landed, so neither may the receipt (TASK-4168).
    (httpx.ReadTimeout(""), "ReadTimeout (the release change was saved)"),
    (_status_error(502, "bad gateway"), "bad gateway (the release change was saved)"),
])
def test_a_failed_update_says_the_release_tag_was_saved(
        monkeypatch: pytest.MonkeyPatch, error: Exception, expected: str) -> None:
    _fakes(monkeypatch)
    _refused(monkeypatch, error)
    result = asyncio.run(task_tools.update_task("TASK-9", status="REVIEW", release="next", release_components=["app"]))
    assert result["error"] == expected
    assert result["release"] == {"name": "v0.1.144", "components": ["app"]}


def test_a_failed_update_without_a_tag_reports_only_its_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _refused(monkeypatch, _status_error(400, "REVIEW needs check_links"))
    result = asyncio.run(task_tools.update_task("TASK-9", status="REVIEW"))
    assert result == {"error": "REVIEW needs check_links", "status": 400}


def test_a_move_that_fails_halfway_says_the_new_tag_was_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    tags = _board(monkeypatch, {"v0.1.144": ["app"]})

    async def fail(*_a: Any, **_kw: Any) -> Any:
        raise _status_error(500, "down")

    monkeypatch.setattr(task_tools, "_api_delete", fail)
    result = asyncio.run(task_tools.update_task("TASK-9", status="IN_PROGRESS", release="v0.1.145"))
    assert result["release"] == "v0.1.145" and "v0.1.145" in tags
    assert result["error"].startswith("Tagged v0.1.145, but its earlier planned release may still list the card")


def _picked_board(monkeypatch: pytest.MonkeyPatch, tags: dict[str, list[str]]) -> dict[str, list[str]]:
    """The code of v0.1.144 is picked; v0.1.145 takes what lands from now on."""
    _board(monkeypatch, tags)
    card_releases = task_tools._api_get
    picked = {"v0.1.144": "2026-12-02T15:00:00Z"}

    async def fake_get(path: str, **kw: Any) -> Any:
        if path == "/releases":
            return {"next": {"name": "v0.1.144", "pickedAt": picked["v0.1.144"]},
                    "planned": [{"name": "v0.1.145", "pickedAt": None}]}
        page = await card_releases(path, **kw)
        return {"releases": [{**row, "pickedAt": picked.get(row["name"])} for row in page["releases"]]}

    monkeypatch.setattr(task_tools, "_api_get", fake_get)
    return tags


def test_next_skips_a_release_whose_code_is_picked(monkeypatch: pytest.MonkeyPatch) -> None:
    """TASK-4253: work landing after the pick missed that release."""
    tags = _picked_board(monkeypatch, {})
    result = asyncio.run(task_tools.update_task("TASK-9", release="next", release_components=["app"]))
    assert result["release"] == "v0.1.145"
    assert tags == {"v0.1.145": ["app"]}


def test_next_leaves_a_card_the_picked_code_carries(monkeypatch: pytest.MonkeyPatch) -> None:
    tags = _picked_board(monkeypatch, {"v0.1.144": ["app"]})
    result = asyncio.run(task_tools.update_task("TASK-9", release="next", release_components=["frontend"]))
    assert result["release"] == "v0.1.144"
    assert tags == {"v0.1.144": ["app", "frontend"]}
