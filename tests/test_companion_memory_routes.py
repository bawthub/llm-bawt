"""TASK-2725 step 7: the companion Memories panel routes."""

from contextlib import contextmanager
from datetime import date, datetime

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.service.routes import companion_memory as routes

BASE = "/v1/memory/companion/moments"
ROW = {"id": "m-1", "what": "Their dog Biscuit died", "kind": "loss",
       "when_happened": date(2026, 3, 1), "told_at": datetime(2026, 3, 2, 9, 30),
       "significance": 9, "sensitivity": "tender", "follow_up_after": None,
       "last_mentioned_at": None, "mention_count": 0, "status": "active"}


class _Engine:
    @contextmanager
    def connect(self):
        yield "conn"

    begin = connect


@pytest.fixture
def http(monkeypatch):
    calls = []
    rows = {"m-1": dict(ROW)}
    monkeypatch.setattr(routes, "_engine", lambda: _Engine())
    monkeypatch.setattr(routes.moments, "list_for_panel",
                        lambda conn, bot: calls.append(("list", bot)) or list(rows.values()))

    def update(conn, bot, mid, *, what=None, status=None):
        calls.append(("update", bot, mid, what, status))
        if mid not in rows:
            return None
        rows[mid].update({k: v for k, v in (("what", what), ("status", status)) if v is not None})
        return rows[mid]

    monkeypatch.setattr(routes.moments, "update", update)
    monkeypatch.setattr(routes.moments, "forget",
                        lambda conn, bot, mid: calls.append(("forget", bot, mid)) or rows.pop(mid, None) is not None)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.require_mutation_service_token] = lambda: None
    with TestClient(app) as client:
        yield client, calls


def test_list_is_per_bot_and_json_safe(http):
    client, calls = http
    body = client.get(BASE, params={"bot_id": "fixture-bot"}).json()
    assert body["bot_id"] == "fixture-bot"
    assert body["moments"][0]["when_happened"] == "2026-03-01"
    assert body["moments"][0]["told_at"] == "2026-03-02T09:30:00"
    assert calls == [("list", "fixture-bot")]
    assert client.get(BASE).status_code == 422
    assert client.get(BASE, params={"bot_id": "x' or 1=1"}).status_code == 422


def test_edit_mute_and_forget(http):
    client, calls = http
    url = f"{BASE}/m-1?bot_id=fixture-bot"
    edited = client.patch(url, json={"what": "  Biscuit,  their dog,  died "})
    assert edited.status_code == 200 and edited.json()["what"] == "Biscuit, their dog, died"
    assert client.patch(url, json={"status": "muted"}).json()["status"] == "muted"
    assert client.delete(url).json() == {"success": True, "id": "m-1"}
    assert client.delete(url).status_code == 404
    assert calls[-2:] == [("forget", "fixture-bot", "m-1"), ("forget", "fixture-bot", "m-1")]


@pytest.mark.parametrize("body", [{}, {"what": "   "}, {"status": "deleted"}, {"what": "x" * 501}])
def test_bad_patches_never_write(http, body):
    client, calls = http
    assert client.patch(f"{BASE}/m-1?bot_id=fixture-bot", json=body).status_code == 422
    assert calls == []


def test_unknown_or_malformed_ids_are_404(http):
    client, _ = http
    assert client.patch(f"{BASE}/nope?bot_id=fixture-bot", json={"status": "muted"}).status_code == 404
    assert client.delete(f"{BASE}/bad%20id?bot_id=fixture-bot").status_code == 404


def test_mutations_carry_the_service_token_switch_and_router_is_registered():
    from llm_bawt.service.routes import all_routers
    from llm_bawt.service.routes.service_auth import require_mutation_service_token

    assert routes.router in all_routers
    for route in routes.router.routes:
        deps = [d.call for d in route.dependant.dependencies]
        assert (require_mutation_service_token in deps) == ("GET" not in route.methods)
