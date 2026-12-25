"""The real app: its startup function, background loops, shutdown and read routes.

A wrong import or argument in ``lifespan`` otherwise shows only when the live
app restarts, which takes chat down.
"""
from __future__ import annotations

import gc
import json

import pytest
from fastapi.testclient import TestClient

from llm_bawt.media.availability import LOCAL_VIDEO_OFF
from llm_bawt.service import api, runtime_health, startup_imports
from tests.session_lifecycle_pg_fixtures import rig
from tests.support.private_redis import private_redis

__all__ = ["private_redis", "rig"]
pytestmark = pytest.mark.integration


@pytest.fixture
def stopped_app(rig, private_redis, persisted_master_key, tmp_path, monkeypatch):
    """The app as ``uvicorn`` starts it, on a private database and Redis, with no providers.

    Replaced: the MCP server (it takes a port) and the embedding model (a download).
    """
    from llm_bawt.memory import embeddings

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LLM_BAWT_DEFAULT_BOT", rig.bot)
    monkeypatch.setenv("LLM_BAWT_REDIS_URL", f"unix://{private_redis}")
    monkeypatch.setenv("BAWTHUB_SERVICE_TOKEN", "test-service-token")
    monkeypatch.setenv("SKILL_SOURCES_ROOT", str(tmp_path / "skills"))
    monkeypatch.setattr(api, "_ensure_mcp_server", lambda config: None)
    monkeypatch.setattr(embeddings, "generate_embedding", lambda text: None)
    thresholds = gc.get_threshold()
    try:
        yield TestClient(api.app, raise_server_exceptions=False,
                         headers={"Authorization": "Bearer test-service-token"})
    finally:
        gc.unfreeze()
        gc.set_threshold(*thresholds)


def test_every_background_loop_starts_and_stops(stopped_app, monkeypatch):
    preloaded = []
    monkeypatch.setattr(startup_imports, "load_first_chat_modules", lambda: preloaded.append(True))
    with stopped_app as client:
        assert preloaded  # TASK-3879: before the app takes its first chat
        loops = dict(runtime_health._loops)
        assert {"tool-events", "terminal-recovery", "commit-wake-listener", "approval-results"} <= set(loops)
        assert client.get("/health").status_code == 200
        assert not {name: health.problem() for name, health in loops.items() if health.problem()}
    assert not runtime_health._loops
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
    # Neither service exists here, and the answer says so.
    assert failed.pop("/v1/workspace")[0] == 503
    assert failed.pop("/v1/media/local-video/model") == (503, json.dumps(
        {"detail": LOCAL_VIDEO_OFF}, separators=(",", ":")))
    assert not failed
