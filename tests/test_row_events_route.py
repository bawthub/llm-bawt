"""TASK-3183: events that carry the changed rows, so open UIs patch instead of reloading.

- notification_changed: one user's bell rows, on that user's own row stream.
- bot_colors_changed: the tenant palette, on the global stream.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_bridge.publisher import GLOBAL_CONFIG_STREAM, USER_ROWS_PREFIX
from agent_bridge.subscriber import RedisSubscriber
from agent_bridge.ui_stream import unified_stream_keys
from llm_bawt.service.routes import task_events

ROW = {
    "id": "cmxm5uiym00sx0mny6v6f4cn7", "botId": "bot-a", "turnId": "turn-1", "title": "vex replied",
    "body": "done", "severity": "INFO", "kind": "bot_reply", "createdAt": "2026-12-13T18:00:00.000Z",
    "readAt": None, "metadata": {"messageId": "m1"},
}
NOTIFICATION = {
    "_type": "notification_changed", "user_id": "user-a", "at": 1765650000000,
    "items": [ROW], "read": None, "unread_by_bot": {"bot-a": {"INFO": 1, "WARNING": 0, "CRITICAL": 0}},
}


def _client(monkeypatch, subscriber):
    monkeypatch.setattr(task_events, "get_service", lambda: SimpleNamespace(_redis_subscriber=subscriber))
    app = FastAPI()
    app.include_router(task_events.router)
    return TestClient(app)


def test_notification_rows_go_only_to_the_owning_users_stream(monkeypatch):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="3-0"),
                                 publish_global_config_event=AsyncMock())
    response = _client(monkeypatch, subscriber).post("/v1/events/notification-changed", json=NOTIFICATION)

    assert (response.status_code, response.json()) == (202, {"stream_id": "3-0"})
    subscriber.publish_global_config_event.assert_not_awaited()
    user_id, event = subscriber.publish_user_rows_event.await_args.args
    assert user_id == "user-a"
    assert event == {**NOTIFICATION, "read": None, "removed": [], "reload": False}


def test_deleted_entries_are_named_by_id(monkeypatch):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="3-3"))
    body = {**NOTIFICATION, "items": [], "removed": [ROW["id"]]}
    assert _client(monkeypatch, subscriber).post("/v1/events/notification-changed", json=body).status_code == 202
    assert subscriber.publish_user_rows_event.await_args.args[1]["removed"] == [ROW["id"]]


def test_a_row_too_long_to_carry_is_sent_as_a_reload(monkeypatch):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="3-2"))
    body = {**NOTIFICATION, "items": [], "reload": True}
    assert _client(monkeypatch, subscriber).post("/v1/events/notification-changed", json=body).status_code == 202
    assert subscriber.publish_user_rows_event.await_args.args[1]["reload"] is True


def test_a_mark_read_carries_its_scope(monkeypatch):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="3-1"))
    body = {**NOTIFICATION, "items": [], "read": {"read_at": "2026-12-13T18:01:00.000Z", "bot_id": "bot-a"}}
    response = _client(monkeypatch, subscriber).post("/v1/events/notification-changed", json=body)
    assert response.status_code == 202
    event = subscriber.publish_user_rows_event.await_args.args[1]
    assert event["read"] == {"read_at": "2026-12-13T18:01:00.000Z", "all": False, "ids": [],
                             "bot_id": "bot-a", "approval_request_ids": []}


@pytest.mark.parametrize("body", [
    {**NOTIFICATION, "user_id": "__config__"},
    {**NOTIFICATION, "user_id": ""},
    {**NOTIFICATION, "items": [{**ROW, "severity": "LOUD"}]},
    {**NOTIFICATION, "items": [{**ROW, "extra": 1}]},
    {**NOTIFICATION, "items": [ROW] * (task_events.MAX_NOTIFICATION_ITEMS + 1)},
    {**NOTIFICATION, "_type": "task_changed"},
    {k: v for k, v in NOTIFICATION.items() if k != "unread_by_bot"},
])
def test_malformed_notification_events_are_refused(monkeypatch, body):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="3-0"))
    assert _client(monkeypatch, subscriber).post("/v1/events/notification-changed", json=body).status_code == 422
    subscriber.publish_user_rows_event.assert_not_awaited()


def test_stream_down_is_a_503(monkeypatch):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value=None))
    assert _client(monkeypatch, subscriber).post("/v1/events/notification-changed", json=NOTIFICATION).status_code == 503
    assert _client(monkeypatch, None).post("/v1/events/notification-changed", json=NOTIFICATION).status_code == 503


def test_the_user_row_stream_is_read_by_that_users_windows_only():
    mine = unified_stream_keys(["bot-a"], "user-a", include_global=True, include_system=True, include_user_rows=True)
    theirs = unified_stream_keys(["bot-a"], "guest", include_global=True, include_system=True, include_user_rows=True)
    config_only = unified_stream_keys([], "", include_global=True, include_system=True, include_user_rows=True)
    unbound = unified_stream_keys(["bot-a"], "user-a", include_global=True, include_system=True)
    assert not any(key.startswith(USER_ROWS_PREFIX) for key in unbound)
    assert f"{USER_ROWS_PREFIX}user-a" in mine
    assert f"{USER_ROWS_PREFIX}user-a" not in theirs
    assert not any(key.startswith(USER_ROWS_PREFIX) for key in config_only)


def test_user_rows_publish_targets_the_user_stream():
    async def exercise():
        sub = object.__new__(RedisSubscriber)
        sub._pub_redis = SimpleNamespace(xadd=AsyncMock(return_value="9-0"))
        assert await sub.publish_user_rows_event("user-a", NOTIFICATION) == "9-0"
        assert sub._pub_redis.xadd.await_args.args[0] == f"{USER_ROWS_PREFIX}user-a"

    asyncio.run(exercise())


def test_bot_colors_carry_the_palette_on_the_global_stream(monkeypatch):
    subscriber = SimpleNamespace(publish_global_config_event=AsyncMock(return_value="4-0"))
    colors = [{"richName": "cyan", "label": "Cyan", "hex": "#06b6d4", "sortOrder": 1,
               "createdAt": "2026-01-01T00:00:00.000Z", "updatedAt": "2026-01-01T00:00:00.000Z"}]
    response = _client(monkeypatch, subscriber).post(
        "/v1/events/bot-colors-changed", json={"_type": "bot_colors_changed", "at": 5, "colors": colors})
    assert response.status_code == 202
    subscriber.publish_global_config_event.assert_awaited_once_with(
        {"_type": "bot_colors_changed", "at": 5, "colors": colors})
    assert GLOBAL_CONFIG_STREAM  # the same stream task_changed uses


def test_bot_colors_refuse_a_row_without_a_name(monkeypatch):
    subscriber = SimpleNamespace(publish_global_config_event=AsyncMock(return_value="4-0"))
    response = _client(monkeypatch, subscriber).post(
        "/v1/events/bot-colors-changed", json={"_type": "bot_colors_changed", "at": 5, "colors": [{"hex": "#fff"}]})
    assert response.status_code == 422


LOOK_AT = {
    "_type": "look_at_changed", "user_id": "user-a", "at": 1765650000000,
    "items": [{"id": "item-1", "text": "Try the new list", "ask": "Does it read well?", "task": "TASK-1",
               "link": "/tasks/tasks/TASK-1", "setBy": "coord", "setAt": "2026-12-16T07:00:00.000Z",
               "dismissedAt": None}],
}


def test_a_long_list_with_an_unowned_review_card_is_published(monkeypatch):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="5-0"))
    row = LOOK_AT["items"][0]
    items = [{**row, "id": f"review:{n}", "setBy": "", "ask": None, "task": None} for n in range(40)]
    response = _client(monkeypatch, subscriber).post("/v1/events/look-at-changed", json={**LOOK_AT, "items": items})
    assert response.status_code == 202
    assert subscriber.publish_user_rows_event.await_args.args[1]["items"] == items


def test_look_at_list_goes_only_to_the_owning_users_stream(monkeypatch):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="5-0"),
                                 publish_global_config_event=AsyncMock())
    response = _client(monkeypatch, subscriber).post("/v1/events/look-at-changed", json=LOOK_AT)
    assert (response.status_code, response.json()) == (202, {"stream_id": "5-0"})
    subscriber.publish_global_config_event.assert_not_awaited()
    assert subscriber.publish_user_rows_event.await_args.args == ("user-a", LOOK_AT)


@pytest.mark.parametrize("body", [
    {**LOOK_AT, "user_id": ""},
    {**LOOK_AT, "items": [{**LOOK_AT["items"][0], "extra": 1}]},
    {**LOOK_AT, "items": LOOK_AT["items"] * (task_events.MAX_LOOK_AT_ITEMS + 1)},
    {**LOOK_AT, "_type": "notification_changed"},
])
def test_malformed_look_at_events_are_refused(monkeypatch, body):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="5-0"))
    assert _client(monkeypatch, subscriber).post("/v1/events/look-at-changed", json=body).status_code == 422
    subscriber.publish_user_rows_event.assert_not_awaited()


CLIP_TUNING = {
    "_type": "avatar_clip_tuning_changed", "user_id": "user-a", "at": 1765650000000,
    "modelPath": "/models/sample.vrm", "clipId": "idle-3", "vetoedSlots": ["idle"], "speed": 0.9,
}
AVATAR_MODEL = {"_type": "avatar_model_changed", "user_id": "user-a", "at": 1765650000000, "modelPath": "/models/sample.vrm"}
FEEDBACK_ITEM = {"id": "fb1", "text": "Save button is hidden", "status": "fixed", "page": "/tasks",
                 "fixNote": "moved it up", "details": {"slot": "idle"}}


def test_a_picked_avatar_goes_only_to_the_owning_users_stream(monkeypatch):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="6-1"))
    client = _client(monkeypatch, subscriber)
    assert client.post("/v1/events/avatar-model-changed", json=AVATAR_MODEL).status_code == 202
    assert subscriber.publish_user_rows_event.await_args.args == ("user-a", AVATAR_MODEL)
    assert client.post("/v1/events/avatar-model-changed", json={**AVATAR_MODEL, "modelPath": ""}).status_code == 422
    assert subscriber.publish_user_rows_event.await_count == 1


@pytest.mark.parametrize("extra, accepted", [
    ({"scope": "pin", "bot": "sample"}, True),
    ({"scope": "pin", "bot": "sample", "modelPath": None}, True),
    ({"scope": "now", "bot": "sample"}, True),
    ({"scope": "now", "bot": "sample", "modelPath": None}, False),
    ({"scope": "pin"}, False),
    ({"bot": "sample"}, False),
    ({"modelPath": None}, False),
])
def test_an_avatar_change_for_one_bot_names_it(monkeypatch, extra, accepted):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="6-2"))
    body = {**AVATAR_MODEL, **extra}
    status = _client(monkeypatch, subscriber).post("/v1/events/avatar-model-changed", json=body).status_code
    assert status == (202 if accepted else 422)
    if accepted:
        assert subscriber.publish_user_rows_event.await_args.args == ("user-a", body)


def test_clip_tuning_goes_only_to_the_owning_users_stream(monkeypatch):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="6-0"))
    response = _client(monkeypatch, subscriber).post("/v1/events/avatar-clip-tuning-changed", json=CLIP_TUNING)
    assert (response.status_code, response.json()) == (202, {"stream_id": "6-0"})
    assert subscriber.publish_user_rows_event.await_args.args == ("user-a", CLIP_TUNING)


@pytest.mark.parametrize("body", [
    {"_type": "feedback_changed", "user_id": "user-a", "at": 1, "item": FEEDBACK_ITEM},
    {"_type": "feedback_changed", "user_id": "user-a", "at": 1, "deletedId": "fb1"},
])
def test_feedback_change_carries_its_row_to_the_owning_user(monkeypatch, body):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="7-0"))
    response = _client(monkeypatch, subscriber).post("/v1/events/feedback-changed", json=body)
    assert response.status_code == 202
    assert subscriber.publish_user_rows_event.await_args.args == ("user-a", body)


@pytest.mark.parametrize("body", [
    {"_type": "feedback_changed", "user_id": "user-a", "at": 1},
    {"_type": "feedback_changed", "user_id": "user-a", "at": 1, "item": FEEDBACK_ITEM, "deletedId": "fb1"},
    {"_type": "feedback_changed", "user_id": "", "at": 1, "deletedId": "fb1"},
    {"_type": "feedback_changed", "user_id": "user-a", "at": 1, "item": {"t": "x" * 70_000}},
])
def test_malformed_feedback_events_are_refused(monkeypatch, body):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="7-0"))
    assert _client(monkeypatch, subscriber).post("/v1/events/feedback-changed", json=body).status_code == 422
    subscriber.publish_user_rows_event.assert_not_awaited()
