"""A task API write whose reply never came tells the bot whether to retry (TASK-3997)."""
import asyncio

import httpx
import pytest

from llm_bawt.mcp_server import task_api


def _client(monkeypatch, error):
    def handler(request):
        raise error

    client = httpx.AsyncClient(base_url="http://tasks.test", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(task_api, "get_client", lambda: client)


WRITES = [
    lambda: task_api.api_post("/tasks", json={}),
    lambda: task_api.api_patch("/tasks/a", json={}),
    lambda: task_api.api_put("/tasks/a", json={}),
    lambda: task_api.api_delete("/tasks/a"),
    lambda: task_api.api_delete("/tasks/a", json={}),
]


@pytest.mark.parametrize("write", WRITES)
def test_a_timed_out_write_says_to_look_before_retrying(monkeypatch, write):
    _client(monkeypatch, httpx.ReadTimeout(""))
    with pytest.raises(task_api.WriteUnconfirmed, match="ReadTimeout.*may still have been applied"):
        asyncio.run(write())


@pytest.mark.parametrize("write", WRITES)
def test_a_write_that_never_left_says_nothing_changed(monkeypatch, write):
    _client(monkeypatch, httpx.ConnectError(""))
    with pytest.raises(task_api.WriteUnconfirmed, match="ConnectError.*changed nothing"):
        asyncio.run(write())
