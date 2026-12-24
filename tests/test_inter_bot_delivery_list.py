"""Compact, filtered delivery listing (TASK-1239). Hermetic: no PostgreSQL."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.inter_bot_delivery_query import (
    IN_FLIGHT_STATUSES,
    DeliveryListFilter,
    parse_statuses,
)
from llm_bawt.inter_bot_delivery_record import DeliveryRecord
from llm_bawt.mcp_server import server  # noqa: F401  # registers tools; import first
from llm_bawt.mcp_server import inter_bot_tools  # noqa: E402
from llm_bawt.service.routes import inter_bot_deliveries as routes

NOW = datetime(2026, 10, 22, 22, 0, tzinfo=timezone.utc)


def _record(**overrides) -> DeliveryRecord:
    row = {
        "id": "dlv-1", "sender_bot_id": "snark", "target_bot_id": "loopy",
        "message": "hello " * 100, "user_message_id": "u1", "turn_id": "t1",
        "status": "QUEUED", "attempt_count": 1, "max_attempts": 5,
        "idempotency_key": "k1", "task_id": "TASK-1239", "message_kind": "READY",
        "metadata_json": {"new_session_receipt": {"seeded": "x" * 4000}},
        "created_at": NOW, "updated_at": NOW, "available_at": NOW,
        "last_error": "boom " * 200, "session_policy": "continue",
        "author_entity_type": "bot", "author_entity_id": "snark",
    }
    row.update(overrides)
    return DeliveryRecord.from_mapping(row)


# --- projection ---------------------------------------------------------------

def test_compact_row_drops_metadata_and_bulky_fields():
    full = _record().to_api()
    compact = _record().to_compact()

    assert "metadata" in full
    for dropped in ("metadata", "author", "reset_status", "old_session_id",
                    "new_session_id", "session_policy", "available_at", "user_message_id"):
        assert dropped not in compact
    assert compact["delivery_id"] == "dlv-1"
    assert compact["status"] == "QUEUED"
    assert compact["sender_bot_id"] == "snark" and compact["target_bot_id"] == "loopy"
    assert compact["task_id"] == "TASK-1239"
    assert compact["attempts"] == "1/5"
    assert len(compact["last_error"]) <= DeliveryRecord.COMPACT_ERROR_CHARS
    assert len(compact["preview"]) <= DeliveryRecord.COMPACT_PREVIEW_CHARS
    assert compact["preview"].endswith("…")
    # Nulls are omitted rather than serialized.
    assert "delivered_at" not in compact and "target_turn_id" not in compact
    assert len(json.dumps(compact)) < len(json.dumps(full)) / 5


def test_compact_row_names_a_user_author_only():
    assert "author" not in _record().to_compact()
    user = _record(author_entity_type="user", author_entity_id="operator").to_compact()
    assert user["author"] == "operator"


def test_full_row_carries_text_only_for_a_users_queued_chat_message():
    chat = {"author_entity_type": "user", "author_entity_id": "u",
            "metadata_json": {"ordinary_chat": {"user": "u"}}, "message": "hi there"}
    assert _record(**chat).to_api()["user_text"] == "hi there"
    assert _record(**chat, status="DELIVERED").to_api()["user_text"] is None
    assert _record(**{**chat, "metadata_json": {}}).to_api()["user_text"] is None
    assert _record().to_api()["user_text"] is None  # bot-to-bot traffic


def test_held_chat_send_carries_its_attachment_refs():
    payload = {"messages": [{"role": "user", "content": "look", "attachment_ids": ["ma_1", "ma_2"]}]}
    chat = {"author_entity_type": "user", "author_entity_id": "u", "payload_json": payload,
            "metadata_json": {"ordinary_chat": {"user": "u"}}, "message": "look"}
    assert _record(**chat).to_api()["user_attachments"] == [{"asset_id": "ma_1"}, {"asset_id": "ma_2"}]
    assert _record(**chat, status="DELIVERED").to_api()["user_attachments"] == []
    assert _record().to_api()["user_attachments"] == []


# --- filter -------------------------------------------------------------------

def test_parse_statuses_accepts_single_comma_and_iterable():
    assert parse_statuses(None) == ()
    assert parse_statuses("queued") == ("QUEUED",)
    assert parse_statuses("QUEUED, steering,QUEUED") == ("QUEUED", "STEERING")
    assert parse_statuses(["failed", "cancelled"]) == ("FAILED", "CANCELLED")
    with pytest.raises(ValueError, match="unknown delivery status"):
        parse_statuses("RUNNING")


def test_filter_builds_either_direction_multi_status_and_chat_exclusion():
    since = NOW - timedelta(minutes=30)
    where, params = DeliveryListFilter(
        bot_id=" Loopy ", statuses=IN_FLIGHT_STATUSES, task_id="TASK-1239",
        since=since, exclude_prompt_origin=True, exclude_user_chat=True,
    ).where("postgresql")

    assert "(sender_bot_id=:either OR target_bot_id=:either)" in where
    assert params["either"] == "loopy"
    assert "status IN (:status0, :status1, :status2)" in where
    assert [params[f"status{i}"] for i in range(3)] == list(IN_FLIGHT_STATUSES)
    assert "task_id=:task_id" in where and params["task_id"] == "TASK-1239"
    assert "created_at>=:since" in where and params["since"] == since
    for key in ("prompt_schedule", "ordinary_chat", "maintenance_user_queue"):
        assert f"? '{key}'" in where
    assert "sender_bot_id <> target_bot_id" in where


def test_filter_keeps_chat_rows_unless_asked():
    where, params = DeliveryListFilter().where("postgresql")
    assert where == "1=1" and params == {}
    where, _ = DeliveryListFilter(exclude_prompt_origin=True).where("postgresql")
    assert "ordinary_chat" not in where
    assert "sender_bot_id <> target_bot_id" not in where


def _ids_for(user, default_user):
    from sqlalchemy import create_engine, text

    rows = {"mine": {"user": "casey"}, "theirs": {"user": "sam"}, "unnamed": {}, "blank": {"user": ""}}
    where, params = DeliveryListFilter(user_id=user, default_user=default_user).where("sqlite")
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE inter_bot_deliveries (id TEXT, payload_json TEXT)"))
        for name, payload in rows.items():
            conn.execute(text("INSERT INTO inter_bot_deliveries VALUES (:id, :payload)"),
                         {"id": name, "payload": json.dumps(payload)})
        return set(conn.execute(text(f"SELECT id FROM inter_bot_deliveries WHERE {where}"), params).scalars())


def test_filter_returns_only_one_persons_rows():
    # TASK-4018: a row naming nobody runs in the default user's chat.
    assert _ids_for("sam", "casey") == {"theirs"}
    assert _ids_for("casey", "casey") == {"mine", "unnamed", "blank"}


# --- HTTP route ---------------------------------------------------------------

class _Store:
    engine = object()

    def __init__(self):
        self.calls = []

    def list(self, **kwargs):
        self.calls.append(kwargs)
        return [_record()]


@pytest.fixture
def route_client(monkeypatch):
    store = _Store()
    monkeypatch.setattr(routes, "_dispatcher", lambda: SimpleNamespace(store=store))
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app), store


def test_route_default_shape_is_full_and_includes_chat(route_client):
    client, store = route_client
    body = client.get("/v1/inter-bot-deliveries", params={"target_bot_id": "loopy", "status": "QUEUED"}).json()

    assert "metadata" in body["deliveries"][0]
    call = store.calls[-1]
    assert call["exclude_user_chat"] is False
    assert call["exclude_prompt_origin"] is True
    assert call["status"] == ("QUEUED",)


def test_route_compact_view_and_filters(route_client):
    client, store = route_client
    body = client.get("/v1/inter-bot-deliveries", params={
        "bot_id": "loopy", "active_only": "true", "include_chat": "false",
        "task_id": "TASK-1239", "since": NOW.isoformat(), "view": "compact", "limit": 7,
        "user_id": "casey",
    }).json()

    assert "metadata" not in body["deliveries"][0]
    call = store.calls[-1]
    assert call["bot_id"] == "loopy"
    assert call["status"] == IN_FLIGHT_STATUSES
    assert call["exclude_user_chat"] is True
    assert call["task_id"] == "TASK-1239"
    assert call["since"] == NOW
    assert call["user_id"] == "casey"
    assert call["limit"] == 7


@pytest.mark.parametrize(("method", "suffix"), [("get", ""), ("post", "/retry"), ("post", "/cancel")])
def test_by_id_routes_hide_another_persons_delivery(monkeypatch, method, suffix):
    # TASK-4018: BawtHub's proxy adds user_id; a service caller leaves it out.
    looked_up = []

    def get(delivery_id, *, user_id=None):
        looked_up.append(user_id)
        return _record(metadata_json={}) if user_id in (None, "casey") else None

    def touched(*_args, **_kwargs):
        raise AssertionError("another person's delivery was changed")

    store = SimpleNamespace(engine=object(), get=get, cancel=touched)
    monkeypatch.setattr(routes, "_dispatcher", lambda: SimpleNamespace(store=store))
    monkeypatch.setattr(routes, "retry_failed_delivery", touched)
    app = FastAPI()
    app.include_router(routes.router)
    client = TestClient(app)
    path = f"/v1/inter-bot-deliveries/dlv-1{suffix}"
    assert getattr(client, method)(path, params={"user_id": "sam"}).status_code == 404
    assert looked_up == ["sam"]
    # The proxy only injects a user the route declares.
    declared = app.openapi()["paths"]["/v1/inter-bot-deliveries/{delivery_id}" + suffix][method]["parameters"]
    assert "user_id" in {field["name"] for field in declared}
    if method == "get":
        assert client.get(path, params={"user_id": "casey"}).status_code == 200
        assert client.get(path).status_code == 200


def test_route_rejects_unknown_or_conflicting_status(route_client):
    client, _ = route_client
    assert client.get("/v1/inter-bot-deliveries", params={"status": "RUNNING"}).status_code == 422
    conflict = client.get("/v1/inter-bot-deliveries", params={"status": "FAILED", "active_only": "true"})
    assert conflict.status_code == 422


# --- MCP tool -----------------------------------------------------------------

def _capture_client(monkeypatch, *, status_code=200, body=None):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status_code, json=body if body is not None else {"deliveries": [], "total": 0})

    real = httpx.AsyncClient
    monkeypatch.setattr(inter_bot_tools.httpx, "AsyncClient",
                        lambda *a, **k: real(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(inter_bot_tools, "current_user_id", lambda: "casey")
    return seen


def test_mcp_list_defaults_to_compact_bot_traffic_small_page(monkeypatch):
    seen = _capture_client(monkeypatch)
    asyncio.run(inter_bot_tools.list_deliveries())

    params = dict(seen[0].url.params)
    assert params == {"include_chat": "false", "view": "compact", "limit": "10", "user_id": "casey"}


def test_mcp_list_passes_filters_and_caps_limit(monkeypatch):
    seen = _capture_client(monkeypatch)
    asyncio.run(inter_bot_tools.list_deliveries(
        bot_id="snark", active_only=True, task_id="TASK-1239",
        since_minutes=30, include_chat=True, limit=500,
    ))

    params = dict(seen[0].url.params)
    assert params["bot_id"] == "snark"
    assert params["active_only"] == "true"
    assert params["task_id"] == "TASK-1239"
    assert params["include_chat"] == "true"
    assert params["limit"] == "50"
    since = datetime.fromisoformat(params["since"])
    assert timedelta(minutes=29) < datetime.now(timezone.utc) - since < timedelta(minutes=31)


@pytest.mark.parametrize("call", [
    lambda: inter_bot_tools.list_deliveries(),
    lambda: inter_bot_tools.get_delivery("d1"),
    lambda: inter_bot_tools.cancel_delivery("d1"),
    lambda: inter_bot_tools._find_delivery_by_key("snark", "loopy", "k1"),
])
def test_mcp_calls_are_scoped_to_the_person_served(monkeypatch, call):
    # TASK-4018: signed turn's user, or the default user for an unsigned caller.
    seen = _capture_client(monkeypatch)
    asyncio.run(call())
    assert dict(seen[0].url.params)["user_id"] == "casey"


def test_a_key_is_not_replayed_when_nobody_can_be_named(monkeypatch):
    seen = _capture_client(monkeypatch)
    monkeypatch.setattr(inter_bot_tools, "current_user_id", lambda: "")
    assert asyncio.run(inter_bot_tools._find_delivery_by_key("snark", "loopy", "k1")) is None
    assert seen == []


def test_mcp_list_returns_validation_error_instead_of_raising(monkeypatch):
    _capture_client(monkeypatch, status_code=422, body={"detail": "unknown delivery status 'RUNNING'"})
    result = asyncio.run(inter_bot_tools.list_deliveries(status="RUNNING"))
    assert result == {"error": "unknown delivery status 'RUNNING'"}
