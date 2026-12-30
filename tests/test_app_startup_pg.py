"""The real app: its startup function, background loops, shutdown and read routes.

A wrong import or argument in ``lifespan`` otherwise shows only when the live
app restarts, which takes chat down.
"""
from __future__ import annotations

import gc
import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from llm_bawt.media.availability import LOCAL_VIDEO_OFF
from llm_bawt.service import api, startup_imports
from llm_bawt.utils import background_loops
from tests.session_lifecycle_pg_fixtures import rig
from tests.support.private_redis import private_redis

__all__ = ["private_redis", "rig"]
pytestmark = pytest.mark.integration


@pytest.fixture
def stopped_app(rig, private_redis, persisted_master_key, tmp_path, monkeypatch):
    """The app as ``uvicorn`` starts it, on a private database and Redis, with no providers.

    Replaced: the MCP server (it takes a port), the embedding model (a download) and the
    task board (the web app serves it; the task-chain loop reads it on its first pass).
    """
    from llm_bawt import assigned_cards_notice
    from llm_bawt.memory import embeddings

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LLM_BAWT_DEFAULT_BOT", rig.bot)
    monkeypatch.setenv("LLM_BAWT_REDIS_URL", f"unix://{private_redis}")
    monkeypatch.setenv("BAWTHUB_SERVICE_TOKEN", "test-service-token")
    monkeypatch.setenv("SKILL_SOURCES_ROOT", str(tmp_path / "skills"))
    monkeypatch.setattr(api, "ensure_mcp_server", lambda config: None)
    monkeypatch.setattr(embeddings, "generate_embedding", lambda text: None)
    monkeypatch.setattr(assigned_cards_notice, "_fetch_board", lambda timeout: [])
    thresholds = gc.get_threshold()
    try:
        yield TestClient(api.app, raise_server_exceptions=False,
                         headers={"Authorization": "Bearer test-service-token"})
    finally:
        gc.unfreeze()
        gc.set_threshold(*thresholds)


def test_every_background_loop_starts_and_stops(stopped_app, monkeypatch):
    preloaded = []
    monkeypatch.setattr(startup_imports, "load_app_modules", lambda: preloaded.append(True))
    with stopped_app as client:
        assert preloaded  # TASK-3879: before the app takes its first chat
        loops = dict(background_loops._loops)
        assert {"tool-events", "terminal-recovery", "commit-wake-listener", "approval-results"} <= set(loops)
        assert client.get("/health").status_code == 200
        assert not {name: health.problem() for name, health in loops.items() if health.problem()}
    assert not background_loops._loops
    assert [name for name, health in loops.items() if not health.task.done()] == []


def test_read_routes_answer(stopped_app):
    """Every GET route without a path parameter; one may refuse the call, none may break."""
    failed = {}
    with stopped_app as client:
        for route in api.app.routes:
            if "GET" in getattr(route, "methods", ()) and "{" not in route.path:
                response = client.get(route.path)
                if response.status_code >= 500:
                    failed[route.path] = (response.status_code, response.text)
    # None of these services exists here, and the answer says so.
    assert failed.pop("/v1/workspace")[0] == 503
    status, body = failed.pop("/v1/admin/away-network")
    assert (status, json.loads(body)["detail"]["code"]) == (503, "away_network_unavailable")
    assert failed.pop("/v1/media/local-video/model") == (503, json.dumps(
        {"detail": LOCAL_VIDEO_OFF}, separators=(",", ":")))
    assert not failed


def test_a_deleted_thread_leaves_the_list_and_can_be_restored(stopped_app, rig):
    thread, scope = f"/v1/sessions/{rig.session_id}", {"bot_id": rig.bot, "user": rig.user}

    def listed(client):
        return [row["id"] for row in client.get("/v1/sessions", params=scope).json()["sessions"]]

    with stopped_app as client:
        assert listed(client) == [rig.session_id]
        assert client.delete(thread, params={**scope, "user": "someone-else"}).status_code == 404
        for _ in range(2):  # a repeated tap is not an error
            assert client.delete(thread, params=scope).json()["deleted"] is True
        assert listed(client) == []
        assert client.get(thread, params=scope).status_code == 410
        assert client.patch(thread, params=scope, json={"status": "archived"}).status_code == 200
        assert client.get(thread, params=scope).json()["status"] == "archived"


def test_the_queue_hold_after_stop_can_be_read_cancelled_and_resumed(stopped_app, rig):
    from llm_bawt.delivery.store import InterBotDeliveryStore
    from llm_bawt.delivery.user_stop_hold import open_or_extend

    path = f"/v1/bots/{rig.bot}/queue-hold"
    with rig.engine.begin() as conn:  # a gate holds only agent bots; the dispatcher takes a chat bot's row
        conn.execute(text("UPDATE bot_profiles SET bot_type='agent', agent_backend='claude-code' WHERE slug=:bot"),
                     {"bot": rig.bot})

    def stop():
        with rig.engine.begin() as conn:
            return open_or_extend(conn, rig.bot, 600)

    with stopped_app as client:
        assert client.get(path).json()["hold"] is None
        assert client.post(f"{path}/cancel-all").status_code == 409
        stop()
        record, _ = InterBotDeliveryStore(rig.config).enqueue(
            sender_bot_id="someone", target_bot_id=rig.bot, message="held",
            payload={"messages": [{"role": "user", "content": "held"}], "bot_id": rig.bot})
        assert [row["id"] for row in client.get(path).json()["hold"]["queued"]] == [record.id]
        assert client.post(f"{path}/cancel-all").json()["cancelled"] == [record.id]
        assert client.get(path).json()["hold"] is None
        gate = stop()
        assert client.post(f"{path}/resume").json()["released_gate_ids"] == [gate.id]
        assert client.get(path).json()["hold"] is None
