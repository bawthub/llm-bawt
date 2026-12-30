"""A waiting bot or system message carries the bubble its chat shows (TASK-4004)."""

from __future__ import annotations

import asyncio

import pytest

from llm_bawt import entity_presentation
from llm_bawt.service import delivery_wait_reason
from llm_bawt.delivery.held import is_held_message
from llm_bawt.service.held_messages import held_message
from llm_bawt.service.inter_bot_delivery_events import lifecycle_event
from llm_bawt.delivery.user_stop_hold import hold_owner
from tests.test_inter_bot_delivery_list import _record, route_client  # noqa: F401

PAYLOAD = {"user": "operator", "messages": [{"role": "user", "content": "Message from bot 'snark': ready"}]}


def _waiting(**overrides):
    return _record(**{"payload_json": PAYLOAD, "metadata_json": {}, **overrides})


@pytest.fixture
def named_authors(monkeypatch):
    monkeypatch.setattr(entity_presentation.EntityPresentationResolver, "resolve_many_safe",
                        lambda self, authors: {(a.entity_type, a.entity_id): {"display_name": "Snark"} for a in authors})


@pytest.mark.parametrize("status", ["QUEUED", "STEERING"])
def test_a_waiting_message_carries_the_words_the_target_will_read(status):
    held = held_message(_waiting(status=status), default_user="someone")
    assert held["message_id"] == "u1"
    assert held["user_id"] == "operator"
    assert held["session_id"] is None
    assert held["text"] == "Message from bot 'snark': ready"
    assert held["author"]["entity_id"] == "snark"


def test_a_system_row_without_a_user_belongs_to_the_default_user():
    payload = {"messages": PAYLOAD["messages"], "session_id": "s9"}
    held = held_message(_waiting(payload_json=payload, message_kind="OPS_RECEIPT"), default_user="someone")
    assert (held["user_id"], held["session_id"]) == ("someone", "s9")


@pytest.mark.parametrize("overrides", [
    {"status": "DISPATCHING"}, {"status": "DELIVERED"}, {"status": "CANCELLED"},
    {"metadata_json": {"ordinary_chat": {"session_id": None}}},
    {"metadata_json": {"maintenance_user_queue": True}},
    {"metadata_json": {"prompt_schedule": {"for_user": True}}},
    {"message_kind": "CONTEXT_MAINTENANCE"},
    {"lane": "control"},
    {"payload_json": {**PAYLOAD, "inter_bot_reset_only": True}},
    {"payload_json": {**PAYLOAD, "private_prompt_key": "k"}},
])
def test_rows_with_no_waiting_bubble(overrides):
    assert not is_held_message(_waiting(**overrides))
    assert held_message(_waiting(**overrides), default_user="someone") is None


def test_the_event_goes_to_the_conversations_user_not_the_default(named_authors):
    event = asyncio.run(lifecycle_event(None, _waiting(), default_user="someone"))
    assert event["user_id"] == event["held_message"]["user_id"] == "operator"
    assert event["held_message"]["author"] == {"display_name": "Snark"}
    # The marker that means "the user's own chat" stays off.
    assert "ordinary_chat" not in event and "session_id" not in event


def test_the_event_survives_a_failed_read(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("db down")

    monkeypatch.setattr(entity_presentation.EntityPresentationResolver, "resolve_many_safe", boom)
    event = asyncio.run(lifecycle_event(None, _waiting(), default_user="operator"))
    assert event["status"] == "QUEUED" and "held_message" not in event


def test_a_user_stop_hold_is_named():
    from tests.test_delivery_wait_reason import _block

    block = _block("hold")
    object.__setattr__(block, "owner_id", hold_owner("loopy"))
    assert delivery_wait_reason.reason_for(block) == {"kind": "system_hold", "gate": "user_stop"}


def test_the_list_adds_it_only_when_asked(route_client, monkeypatch, named_authors):  # noqa: F811
    from types import SimpleNamespace

    from llm_bawt.service.routes import inter_bot_deliveries as routes

    client, store = route_client
    monkeypatch.setattr(store, "list", lambda **kw: store.calls.append(kw) or [_waiting()])
    monkeypatch.setattr(routes, "get_service", lambda: SimpleNamespace(config=SimpleNamespace(DEFAULT_USER="x")))
    query = {"target_bot_id": "loopy", "status": "QUEUED,STEERING"}
    assert "held_message" not in client.get("/v1/inter-bot-deliveries", params=query).json()["deliveries"][0]
    assert store.calls[-1]["exclude_prompt_origin"] is True
    row = client.get("/v1/inter-bot-deliveries", params={**query, "include_held": "true"}).json()["deliveries"][0]
    assert row["held_message"]["text"] == PAYLOAD["messages"][0]["content"]
    assert store.calls[-1]["exclude_prompt_origin"] is False


@pytest.mark.parametrize("overrides, key", [
    ({"task_id": None}, ":"),
    ({"task_id": "task-1"}, "task-1:"),
    ({"task_id": None, "payload_json": {**PAYLOAD, "session_id": "s9"}}, ":s9"),
    ({"payload_json": {**PAYLOAD, "reply_mode": "waited"}}, None),
    ({"session_policy": "fresh"}, None),
    ({"next_retry_at": "2030-01-01T00:00:00+00:00"}, None),
])
def test_only_messages_the_bot_reads_together_share_a_bubble(overrides, key):
    """TASK-4901."""
    assert held_message(_waiting(**overrides), default_user="operator")["join_key"] == key
