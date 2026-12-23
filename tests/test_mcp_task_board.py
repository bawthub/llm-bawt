"""tasks_board MCP tool (TASK-1460): a thin forwarder to BawtHub's
GET /api/tasks/board.

BawtHub lays the board out with the board page's own lane rules; the tool only
forwards the board URL's params and returns the reply. These tests stub the
endpoint at the HTTP layer, so the real task_api client builds the request.
"""

import asyncio
from typing import Any

import httpx
import pytest

from llm_bawt.mcp_server import task_api, task_tools

BOARD = {
    "view": "kanban",
    "updated": "7d",
    "q": "",
    "filters": {"project": "all", "bot": "alpha", "priority": "all"},
    "rows": "active",
    "now": "2026-10-25T16:00:00.000Z",
    "lanes": [
        {
            "id": "todo", "label": "To do", "windowed": False, "shown": 2, "older": 0,
            "rows": [{
                "shortId": "TASK-1", "title": "First", "status": "QUEUED", "priority": "HIGH",
                "agentBotId": "alpha", "focusRank": 1, "archivedAt": None,
                "updatedAt": "2026-10-25T15:00:00.000Z", "blockedReason": None,
            }],
        },
        {"id": "backlog", "label": "Backlog", "in": "todo", "windowed": True, "shown": 0, "older": 4, "rows": []},
    ],
}


# TASK-2249: what the tool returns for BOARD's lanes: row nulls left out.
COMPACT_LANES = [
    {**BOARD["lanes"][0], "rows": [{
        "shortId": "TASK-1", "title": "First", "status": "QUEUED", "priority": "HIGH",
        "agentBotId": "alpha", "focusRank": 1, "updatedAt": "2026-10-25T15:00:00.000Z",
    }]},
    BOARD["lanes"][1],
]


def _compact(board: dict) -> dict:
    return {**board, "lanes": COMPACT_LANES}


def _echo(request: httpx.Request) -> dict:
    """BOARD as a BawtHub that applies every param it was sent."""
    applied = {key: request.url.params[key] for key in ("view", "updated", "rows") if key in request.url.params}
    return {**BOARD, **applied}


def _stub(monkeypatch: pytest.MonkeyPatch, status: int = 200, body: Any = _echo) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json=body(request) if callable(body) else body)

    client = httpx.AsyncClient(base_url="http://bawthub.test", transport=httpx.MockTransport(handle))
    monkeypatch.setattr(task_api, "_client", client)
    return requests


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_forwards_the_board_params_and_returns_the_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = _stub(monkeypatch)

    result = _run(task_tools.tasks_board(
        view="status", updated="24h", bot="alpha", q="board", project="none", priority="HIGH", limit=5,
    ))

    assert result == _compact({**BOARD, "view": "status", "updated": "24h", "rows": "active"})
    [request] = requests
    assert request.method == "GET"
    assert request.url.path == "/api/tasks/board"
    assert dict(request.url.params) == {
        "view": "status", "updated": "24h", "bot": "alpha", "q": "board",
        "project": "none", "priority": "HIGH", "limit": "5", "rows": "active",
    }


def test_defaults_send_the_row_limit_and_active_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    # TASK-1555: "what's going on" pays for the open columns' cards, not the
    # backlog, Done and Archived drawers; their counts still come back.
    requests = _stub(monkeypatch)

    assert _run(task_tools.tasks_board()) == _compact(BOARD)
    assert dict(requests[0].url.params) == {"limit": "5", "rows": "active"}


@pytest.mark.parametrize("kwargs,sent", [
    ({"q": "popup"}, "active"),
    ({"q": "popup", "rows": "all"}, "all"),
    ({"q": "popup", "rows": "active"}, "active"),
    ({"rows": "all"}, "all"),
])
def test_search_does_not_include_closed_rows_without_explicit_opt_in(monkeypatch: pytest.MonkeyPatch, kwargs: dict, sent: str) -> None:
    requests = _stub(monkeypatch)

    _run(task_tools.tasks_board(**kwargs))

    assert requests[0].url.params["rows"] == sent


@pytest.mark.parametrize("key,asked,used", [("updated", "30d", "7d"), ("view", "status", "kanban")])
def test_an_arg_the_board_did_not_apply_is_an_error(
    monkeypatch: pytest.MonkeyPatch, key: str, asked: str, used: str,
) -> None:
    # The board falls back to its default for a value it doesn't know; the
    # tool never passes that off as the board that was asked for.
    _stub(monkeypatch, body={**BOARD, key: used})

    result = _run(task_tools.tasks_board(**{key: asked}))

    assert result == {"error": (
        f"the board did not apply {key}={asked!r} (it used {used!r}); that board is not returned.")}


def test_waiting_filter_is_forwarded_and_must_be_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    # TASK-2115: waiting= keeps one WAITING kind; a board that ignored it
    # (a build before WAITING) would return every task, so that is an error.
    applied = {**BOARD, "filters": {**BOARD["filters"], "waiting": "RESTART"}}
    requests = _stub(monkeypatch, body=applied)
    assert _run(task_tools.tasks_board(waiting="RESTART")) == {
        **_compact(applied),
        "filtered": f"Filtered to WAITING on RESTART: {sum(l.get('shown') or 0 for l in BOARD['lanes'])} "
                    'task(s). This is NOT the whole board; call again with waiting="ALL" for it.'}
    assert requests[0].url.params["waiting"] == "RESTART"

    # TASK-3601: "ALL" (the default) is the whole board, never a filter.
    requests = _stub(monkeypatch)
    reply = _run(task_tools.tasks_board(waiting="ALL"))
    assert "filtered" not in reply and "waiting" not in requests[0].url.params

    _stub(monkeypatch)
    assert _run(task_tools.tasks_board(waiting="RESTART")) == {
        "error": "the board did not apply waiting='RESTART'; that board is not returned."}


def test_a_board_without_the_rows_filter_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    old = {key: value for key, value in BOARD.items() if key != "rows"}
    _stub(monkeypatch, body=old)

    result = _run(task_tools.tasks_board())

    assert result == {**_compact(old), "note": "this BawtHub build ignores rows=active; every lane's cards are included."}


def test_the_schema_rejects_an_unknown_window(monkeypatch: pytest.MonkeyPatch) -> None:
    # "3d" once came back as the 7d board with no word of the swap.
    from mcp.server.mcpserver.exceptions import ToolError

    from llm_bawt.mcp_server.server import mcp

    requests = _stub(monkeypatch)
    tool = mcp._tool_manager.get_tool("tasks_board")
    with pytest.raises(ToolError, match="Input should be '1h', '6h', '24h', '48h', '7d', '30d' or 'all'"):
        _run(tool.run({"updated": "3d"}, None))
    assert requests == []


@pytest.mark.parametrize("limit,sent", [(500, "50"), (0, "1"), (-3, "1")])
def test_limit_is_clamped_to_1_50(monkeypatch: pytest.MonkeyPatch, limit: int, sent: str) -> None:
    requests = _stub(monkeypatch)

    _run(task_tools.tasks_board(limit=limit))

    assert requests[0].url.params["limit"] == sent


def test_endpoint_error_is_returned_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch, status=400, body={"error": "limit must be a positive integer"})

    assert _run(task_tools.tasks_board()) == {"error": "limit must be a positive integer", "status": 400}


def _stub_web_page(monkeypatch: pytest.MonkeyPatch) -> None:
    # A BawtHub build without the route answers 200 with its web app page.
    client = httpx.AsyncClient(base_url="http://bawthub.test", transport=httpx.MockTransport(
        lambda request: httpx.Response(200, text="<!doctype html><html></html>",
                                       headers={"content-type": "text/html; charset=utf-8"})))
    monkeypatch.setattr(task_api, "_client", client)


def test_a_web_page_reply_names_the_missing_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_web_page(monkeypatch)

    assert _run(task_tools.tasks_board()) == {"error": (
        "BawtHub answered GET /api/tasks/board with text/html, not JSON; "
        "this BawtHub build may predate the endpoint.")}


def test_every_task_api_call_rejects_a_web_page_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_web_page(monkeypatch)

    with pytest.raises(task_api.NotJsonResponse, match="PATCH /api/tasks/tasks/x with text/html"):
        _run(task_api.api_patch("/tasks/x", json={}))


EMPTY_BOARD = {**BOARD, "lanes": [
    {"id": "todo", "label": "To do", "windowed": False, "shown": 0, "older": 0, "rows": []},
    {"id": "done", "label": "Done", "windowed": True, "shown": 0, "older": 0, "rows": []},
]}


def test_empty_board_names_filters_and_says_final(monkeypatch: pytest.MonkeyPatch) -> None:
    """TASK-3528: an all-zero board says it is final and names the narrowing filters."""
    body = {**EMPTY_BOARD, "filters": {**BOARD["filters"], "waiting": "EXTERNAL"}}
    _stub(monkeypatch, body=lambda _r: body)
    reply = asyncio.run(task_tools.tasks_board(q="Vosk", waiting="EXTERNAL"))
    assert "q='Vosk'" in reply["empty"] and "waiting='EXTERNAL'" in reply["empty"]
    assert "final" in reply["empty"]


def test_empty_board_without_filters_says_no_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch, body=lambda _r: EMPTY_BOARD)
    assert "no tasks" in asyncio.run(task_tools.tasks_board())["empty"]


def test_nonempty_board_has_no_empty_note(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub(monkeypatch)
    assert "empty" not in asyncio.run(task_tools.tasks_board(bot="alpha"))


FINISHED = {
    "view": "kanban", "updated": "24h", "q": "", "filters": BOARD["filters"], "rows": "finished",
    "now": "2026-10-25T16:00:00.000Z", "total": 3, "archived": 1, "returned": 3,
    "lanes": [{
        "id": "alpha", "label": "alpha", "windowed": True, "active": False, "shown": 3,
        "rows": [{"shortId": f"TASK-{n}", "title": "Shipped", "finishedAt": "2026-10-25T15:00:00.000Z"}
                 for n in (1, 2, 3)],
    }],
}


def test_finished_reads_a_whole_day_in_one_call(monkeypatch: pytest.MonkeyPatch) -> None:
    # TASK-3929: the 50-per-lane cap hid 81 of a day's 131 finished cards.
    requests = _stub(monkeypatch, body=FINISHED)

    assert _run(task_tools.tasks_board(rows="finished")) == FINISHED
    assert dict(requests[0].url.params) == {"limit": "200", "rows": "finished"}


def test_an_unfinished_finished_list_says_so_and_pages_by_cursor(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = _stub(monkeypatch, body={**FINISHED, "total": 9, "next": "1761408000000:TASK-3"})

    reply = _run(task_tools.tasks_board(rows="finished", updated="24h", limit=3, cursor="1761408000000:TASK-8"))

    assert reply["note"].startswith("INCOMPLETE: 3 of 9 cards")
    assert reply["next"] == "1761408000000:TASK-3"
    assert dict(requests[0].url.params) == {
        "updated": "24h", "cursor": "1761408000000:TASK-8", "limit": "3", "rows": "finished"}


def test_cursor_without_finished_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = _stub(monkeypatch)

    assert _run(task_tools.tasks_board(cursor="1:TASK-1")) == {"error": 'cursor pages rows="finished" only.'}
    assert requests == []
