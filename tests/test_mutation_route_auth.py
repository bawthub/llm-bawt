"""TASK-2279: history/memory mutations need the service bearer; user_id narrows them."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.bawthub_auth import TokenCheck
from llm_bawt.service import dependencies
from llm_bawt.service.routes import history, history_pages, memory, service_auth

MUTATIONS = [
    ("DELETE", "/v1/history?bot_id=b"),
    ("DELETE", "/v1/history/abcdef12?bot_id=b"),
    ("POST", "/v1/memory/forget?bot_id=b"),
    ("POST", "/v1/memory/restore?bot_id=b"),
    ("POST", "/v1/turn-logs/turn-x/wipe"),  # TASK-3469 permanent wipe
]
# TASK-2369: summary mutations share the switch (refusal only; their handlers
# need more service than this fixture stubs).
SUMMARY_MUTATIONS = [
    ("DELETE", "/v1/history/summary/abcdef12?bot_id=b"),
    ("POST", "/v1/history/summarize?bot_id=b"),
    ("POST", "/v1/history/summarize/rebuild?bot_id=b"),
]


class _Source:
    def check(self, authorization):
        return TokenCheck.OK if authorization == "Bearer good" else TokenCheck.INVALID


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(service_auth, "service_token_source", lambda: _Source())
    client = Mock()
    client.ignore_message_by_id.return_value = True
    client.restore_ignored_messages.return_value = 0
    client.clear_messages.return_value = 0
    client.clear_memories.return_value = True
    monkeypatch.setattr(history_pages, "get_media_generation_store", Mock())
    svc = SimpleNamespace(_default_bot="b", _llm_bawt_cache={}, config=None,
                          get_memory_client=Mock(return_value=client),
                          invalidate_bot_instances=Mock(return_value=0))
    dependencies.set_service(svc)
    monkeypatch.setattr(memory, "get_service", lambda: svc)
    api = FastAPI()
    api.include_router(history.router)
    api.include_router(memory.router)
    http = TestClient(api)
    yield http, svc, client
    dependencies.set_service(None)


@pytest.mark.parametrize(("method", "path"), MUTATIONS + SUMMARY_MUTATIONS)
def test_mutation_without_bearer_is_refused(app, method, path):
    http, svc, _ = app
    body = {"message_id": "abcdef12"} if path.startswith("/v1/memory/forget") else None
    assert http.request(method, path, json=body).status_code == 401
    assert http.request(method, path, json=body, headers={"Authorization": "Bearer bad"}).status_code == 401
    svc.get_memory_client.assert_not_called()


def test_pinned_user_scopes_every_by_id_mutation(app):
    http, svc, client = app
    ok = {"Authorization": "Bearer good"}
    assert http.delete("/v1/history/abcdef12?bot_id=b&user_id=alice", headers=ok).status_code == 200
    client.ignore_message_by_id.assert_called_with("abcdef12", user_id="alice")
    assert http.post("/v1/memory/forget?bot_id=b", json={"message_id": "abcdef12", "user_id": "alice"},
                     headers=ok).status_code == 200
    assert http.post("/v1/memory/restore?bot_id=b&user_id=alice", headers=ok).status_code == 200
    for call in svc.get_memory_client.call_args_list:
        assert call.args == ("b", "alice")


def test_user_clear_never_clears_all(app):
    http, svc, client = app
    resp = http.delete("/v1/history?bot_id=b&user_id=alice", headers={"Authorization": "Bearer good"})
    assert resp.status_code == 200
    svc.get_memory_client.assert_called_once_with("b", "alice")
    client.clear_messages.assert_called_once_with(user_id="alice")
    client.clear_memories.assert_not_called()
    history_pages.get_media_generation_store().forget_private_bot.assert_called_once_with("b", "alice")


def test_blank_user_is_refused(app):
    http, _, client = app
    resp = http.delete("/v1/history?bot_id=b&user_id=%20", headers={"Authorization": "Bearer good"})
    assert resp.status_code == 400
    client.clear_messages.assert_not_called()


def test_history_pages_mutations_share_the_guard():
    deps = [d.dependency for d in history_pages.mutation_router.dependencies]
    assert service_auth.require_mutation_service_token in deps


@pytest.mark.parametrize("body", [{"count": 3}, {"minutes": 5}])
def test_count_or_minutes_still_requires_user(app, body):
    http, _, client = app
    ok = {"Authorization": "Bearer good"}
    assert http.post("/v1/memory/forget?bot_id=b", json=body, headers=ok).status_code == 400
    client.forget_recent_messages.assert_not_called()
    client.forget_messages_since_minutes.assert_not_called()


def test_wipe_turn_maps_outcomes(app, monkeypatch):
    """TASK-3469: wipe invalidates the bot's cache; missing/running turns refuse."""
    from llm_bawt.service import turn_wipe

    http, svc, _ = app
    ok = {"Authorization": "Bearer good"}
    monkeypatch.setattr(dependencies, "get_turn_log_store", lambda: SimpleNamespace(engine=object()))
    published = []
    monkeypatch.setattr(history_pages, "publish_messages_removed", lambda *a: published.append(a))
    monkeypatch.setattr(turn_wipe, "wipe_turn", lambda engine, tid: {
        "turn_id": tid, "bot_id": "b", "user_id": "sample-user", "message_ids": ["m1", "m2"],
        "archived_copies_deleted": 0, "tool_calls_deleted": 1})
    resp = http.post("/v1/turn-logs/t1/wipe", headers=ok)
    assert resp.status_code == 200 and resp.json()["message_ids"] == ["m1", "m2"]
    svc.invalidate_bot_instances.assert_called_with("b")
    # TASK-3832: open chats are told which messages went.
    assert published == [("b", "sample-user", ["m1", "m2"], "t1")]

    def refuse(exc):
        def _raise(engine, tid):
            raise exc(tid)
        return _raise
    monkeypatch.setattr(turn_wipe, "wipe_turn", refuse(turn_wipe.TurnNotFound))
    assert http.post("/v1/turn-logs/t1/wipe", headers=ok).status_code == 404
    monkeypatch.setattr(turn_wipe, "wipe_turn", refuse(turn_wipe.TurnStillRunning))
    assert http.post("/v1/turn-logs/t1/wipe", headers=ok).status_code == 409
    assert len(published) == 1


def test_deleting_one_message_tells_open_chats(app, monkeypatch):
    http, svc, client = app
    svc._turn_log_store = SimpleNamespace(engine=object())
    published = []
    monkeypatch.setattr(history_pages, "publish_messages_removed", lambda *a: published.append(a))
    unsaved = Mock(return_value=None)
    monkeypatch.setattr(history_pages, "hide_unsaved_reply", unsaved)
    client.ignore_message_by_id.return_value = True
    url, ok = "/v1/history/m1?bot_id=b&user_id=sample-user", {"Authorization": "Bearer good"}
    assert http.delete(url, headers=ok).status_code == 200
    unsaved.assert_not_called()
    client.ignore_message_by_id.return_value = False
    assert http.delete(url, headers=ok).status_code == 404
    assert published == [("b", "sample-user", ["m1"], None)]

    # TASK-4223: a stopped reply only its turn log holds goes the same way.
    unsaved.return_value = {"turn_id": "t1", "user_id": "sample-user"}
    assert http.delete(url, headers=ok).status_code == 200
    assert published[1:] == [("b", "sample-user", ["m1"], "t1")]
    unsaved.side_effect = history_pages.ReplyNotSettled("m1")
    assert http.delete(url, headers=ok).status_code == 409
    assert len(published) == 2
