"""Queued ordinary replies cannot be inferred from outbox completion alone."""
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from llm_bawt.service.routes import inter_bot_deliveries
from llm_bawt.service.delivery_reply import (
    DeliveryReplyMismatch, resolve_delivery_reply, resolve_direct_turn_reply,
    resolve_message_reply, wait_for_delivery_reply, wait_for_direct_turn_reply,
)


class Store:
    def __init__(self, record, children=()):
        self.record = record
        self.children = list(children)

    def get(self, delivery_id):
        return self.record if delivery_id == "delivery-test" else None

    def list(self, *, sender_bot_id, target_bot_id, idempotency_key, limit):
        return [child for child in self.children
                if child.sender_bot_id == sender_bot_id and child.target_bot_id == target_bot_id
                and child.idempotency_key == idempotency_key][:limit]


class Turns:
    def __init__(self, turn):
        self.turn = turn

    def get_turn(self, turn_id):
        assert turn_id == "turn-test"
        return self.turn


def lookup(record, turn=None, **overrides):
    return resolve_delivery_reply(
        Store(record), Turns(turn), "delivery-test",
        bot_id=overrides.get("bot_id", "bot"),
        user_id=overrides.get("user_id", "owner"),
        user_message_id=overrides.get("user_message_id", "message"),
    )


def delivery(status="QUEUED", **overrides):
    data = dict(id="delivery-test", status=status, target_bot_id="bot", sender_bot_id="owner",
                author_entity_type="user", author_entity_id="owner",
                user_message_id="message", turn_id="turn-test", delivery_mode="turn",
                metadata={"ordinary_chat": {"digest": "test"}}, last_error=None)
    data.update(overrides)
    return SimpleNamespace(**data)


def turn(**overrides):
    data = dict(ended_at=datetime.now(timezone.utc), status="ok", error_text=None,
                bot_id="bot", user_id="owner", trigger_message_id="message",
                response_text="Actual reply")
    data.update(overrides)
    return SimpleNamespace(**data)


def test_unknown_delivery_is_not_a_reply():
    assert resolve_delivery_reply(Store(None), Turns(None), "delivery-test",
                                  bot_id="bot", user_id="owner", user_message_id="message") is None


@pytest.mark.parametrize("field,value", [
    ("target_bot_id", "other"), ("author_entity_type", "bot"),
    ("author_entity_id", "other"), ("user_message_id", "other"),
    ("metadata", {}),
])
def test_receipt_requires_exact_original_identity(field, value):
    with pytest.raises(DeliveryReplyMismatch):
        lookup(delivery(**{field: value}), turn())


def test_mixed_case_sign_in_id_matches_its_normalized_author():
    """TASK-2596: a fresh tenant's sign-in id is mixed case; the delivery stores
    the author lowercased and the turn keeps the raw id. Both still match."""
    result = lookup(delivery("DELIVERED", author_entity_id="vxdk6owner"),
                    turn(user_id="vxDK6Owner"), user_id="vxDK6Owner")
    assert result["status"] == "DELIVERED"
    assert result["response_text"] == "Actual reply"


def test_mixed_case_id_still_refuses_a_different_user():
    with pytest.raises(DeliveryReplyMismatch):
        lookup(delivery(author_entity_id="vxdk6owner"), turn(), user_id="vxDK6Other")


@pytest.mark.parametrize("status", ["QUEUED", "DISPATCHING", "FAILED", "CANCELLED"])
def test_pending_and_failed_deliveries_never_expose_reply(status):
    result = lookup(delivery(status), turn())
    assert "response_text" not in result
    assert result["status"] == status


@pytest.mark.parametrize("field,value", [
    ("bot_id", "other"), ("user_id", "other"),
    ("trigger_message_id", "other"),
])
def test_delivered_without_matching_finished_turn_is_unresolved(field, value):
    result = lookup(delivery("DELIVERED"), turn(**{field: value}))
    assert result["status"] == "UNRESOLVED"
    assert "response_text" not in result


def test_delivered_before_its_turn_finishes_stays_pending():
    """TASK-2295: a user Stop settles the delivery before the turn's terminal
    commit; the exact turn is still finishing, not unresolved."""
    result = lookup(delivery("DELIVERED", last_error="Stopped by user after it ran"),
                    turn(ended_at=None, status="cancelling"))
    assert result["status"] == "IN_FLIGHT"
    assert "response_text" not in result


@pytest.mark.parametrize("changes", [{"status": "error"}, {"error_text": "failure"},
                                     {"status": "aborted", "error_text": "bridge died"}])
def test_delivered_terminal_failure_is_not_left_polling(changes):
    result = lookup(delivery("DELIVERED"), turn(**changes))
    assert result["status"] == "FAILED"
    assert "response_text" not in result
    assert "stopped" not in result


@pytest.mark.parametrize("status", ["aborted", "cancelled"])
def test_stopped_turn_stays_failed_but_carries_its_partial(status):
    result = lookup(delivery("DELIVERED", last_error="Stopped by user after it ran"),
                    turn(status=status, response_text="partial"))
    assert result["status"] == "FAILED"  # still no verified answer for other consumers
    assert result["stopped"] is True
    assert result["response_text"] == "partial"


def test_stop_before_run_is_a_stopped_cancellation():
    result = lookup(delivery("CANCELLED", last_error="Stopped by user"), turn())
    assert result["status"] == "CANCELLED"
    assert result["stopped"] is True and result["response_text"] == ""


@pytest.mark.parametrize("change,bound", [
    ({}, True),
    ({"delivery_mode": "turn"}, False),
    ({"target_turn_id": None}, False),
    ({"last_error": "Stopped by user"}, False),
    ({"metadata": {"ordinary_chat": {"digest": "test"}}}, False),  # Typed.
    ({"turn": {"user_id": "someone-else"}}, False),
])
def test_cancelled_speech_still_names_the_turn_it_was_queued_into(change, bound):
    """TASK-3911: the call goes on speaking that turn's reply."""
    change = dict(change)
    target = turn(id="turn-test", agent_request_id="run-1", **change.pop("turn", {}))
    record = delivery("CANCELLED", **{
        "last_error": "Cancelled by user", "delivery_mode": "steer", "turn_id": None,
        "target_turn_id": "turn-test", "metadata": {"ordinary_chat": {"voice_input": True}},
        **change})
    result = resolve_delivery_reply(
        Store(record), Turns(target), "delivery-test", bot_id="bot", user_id="owner",
        user_message_id="message", include_voice_binding=True)
    assert result["status"] == "CANCELLED"
    assert ("voice_binding" in result) is bound
    if bound:
        assert result["voice_binding"]["turn_id"] == "turn-test"
        assert result["voice_binding"]["run_request_id"] == "run-1"
        assert result["voice_binding"]["steer_rpc_id"]


def test_other_cancellation_is_not_a_stop():
    result = lookup(delivery("CANCELLED", last_error="Cancelled by sender"), turn())
    assert "stopped" not in result and "response_text" not in result


def test_direct_stopped_turn_carries_its_partial():
    result = resolve_direct_turn_reply(
        Turns(turn(status="aborted", response_text="partial")), "turn-test",
        bot_id="bot", user_id="owner", user_message_id="message")
    assert result == {"turn_id": "turn-test", "status": "FAILED", "stopped": True,
                      "response_text": "partial"}


def test_exact_finished_turn_returns_its_reply():
    assert lookup(delivery("DELIVERED"), turn())["response_text"] == "Actual reply"


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("changes,expected", [
    ({}, "wave"), ({"animation": None}, None),
    ({"ended_at": None}, None), ({"status": "error"}, None),
    ({"error_text": "failure"}, None), ({"status": "aborted"}, None),
    ({"status": "cancelled"}, None),
])
def test_only_verified_success_carries_animation(direct, changes, expected):
    saved = turn(**{"animation": "wave", **changes})
    result = (resolve_direct_turn_reply(
        Turns(saved), "turn-test", bot_id="bot", user_id="owner", user_message_id="message",
    ) if direct else lookup(delivery("DELIVERED"), saved))
    assert result.get("animation") == expected


@pytest.mark.parametrize("field", ["bot_id", "user_id", "trigger_message_id"])
def test_foreign_turn_never_exposes_animation(field):
    saved = turn(animation="wave", **{field: "other"})
    assert "animation" not in lookup(delivery("DELIVERED"), saved)
    with pytest.raises(DeliveryReplyMismatch):
        resolve_direct_turn_reply(
            Turns(saved), "turn-test", bot_id="bot", user_id="owner", user_message_id="message",
        )


@pytest.mark.parametrize("changes,status", [
    ({}, "DELIVERED"), ({"ended_at": None}, "IN_FLIGHT"),
    ({"status": "error"}, "FAILED"),
])
def test_direct_retry_reads_only_original_turn(changes, status):
    result = resolve_direct_turn_reply(
        Turns(turn(**changes)), "turn-test",
        bot_id="bot", user_id="owner", user_message_id="message",
    )
    assert result["status"] == status
    assert ("response_text" in result) == (status == "DELIVERED")


def test_direct_retry_rejects_wrong_original_identity():
    with pytest.raises(DeliveryReplyMismatch):
        resolve_direct_turn_reply(Turns(turn(user_id="other")), "turn-test",
                                  bot_id="bot", user_id="owner", user_message_id="message")


def test_reply_route_only_exposes_matching_finished_turn(monkeypatch):
    record = delivery("DELIVERED")
    monkeypatch.setattr(inter_bot_deliveries, "_dispatcher", lambda: SimpleNamespace(store=Store(record)))
    monkeypatch.setattr(inter_bot_deliveries, "get_service", lambda: SimpleNamespace(
        _turn_log_store=Turns(turn())
    ))
    reply = inter_bot_deliveries.get_delivery_reply(
        "delivery-test", bot_id="bot", user_id="owner", user_message_id="message"
    )
    assert reply["response_text"] == "Actual reply"
    with pytest.raises(HTTPException) as error:
        inter_bot_deliveries.get_delivery_reply(
            "delivery-test", bot_id="bot", user_id="other", user_message_id="message"
        )
    assert error.value.status_code == 404


class MessageStore(Store):
    def id_for_message(self, user_message_id):
        return "delivery-test" if self.record and user_message_id == "message" else None


class MessageTurns(Turns):
    def turn_id_for_message(self, user_message_id, *, bot_id):
        found = self.turn and (user_message_id, bot_id) == ("message", "bot")
        return "turn-test" if found else None


@pytest.mark.parametrize("record,saved,expected", [
    (delivery("DELIVERED"), turn(), "DELIVERED"),  # Queued: an agent bot.
    (delivery("QUEUED", turn_id=None), None, "QUEUED"),
    (None, turn(), "DELIVERED"),  # Started directly: a chat bot, no receipt.
    (None, turn(ended_at=None), "IN_FLIGHT"),
    (None, None, None),  # Not admitted yet.
])
def test_reply_is_found_by_message_id_for_either_kind_of_bot(record, saved, expected):
    result = resolve_message_reply(MessageStore(record), MessageTurns(saved), "message",
                                   bot_id="bot", user_id="owner")
    assert (result and result["status"]) == expected
    assert ((result or {}).get("response_text") == "Actual reply") == (expected == "DELIVERED")


@pytest.mark.parametrize("record", [delivery("DELIVERED"), None], ids=["queued", "direct"])
@pytest.mark.parametrize("who", [{"bot_id": "other"}, {"user_id": "other"}])
def test_message_reply_route_hides_other_peoples_messages(monkeypatch, record, who):
    monkeypatch.setattr(inter_bot_deliveries, "_dispatcher",
                        lambda: SimpleNamespace(store=MessageStore(record)))
    monkeypatch.setattr(inter_bot_deliveries, "get_service",
                        lambda: SimpleNamespace(_turn_log_store=MessageTurns(turn())))
    mine = {"bot_id": "bot", "user_id": "owner"}
    assert inter_bot_deliveries.get_message_reply("message", **mine)["response_text"] == "Actual reply"
    with pytest.raises(HTTPException) as error:
        inter_bot_deliveries.get_message_reply("message", **{**mine, **who})
    assert error.value.status_code == 404


@pytest.mark.asyncio
async def test_queued_waiter_returns_verified_reply_when_already_delivered():
    result = await wait_for_delivery_reply(
        Store(delivery("DELIVERED")), Turns(turn()), "delivery-test",
        bot_id="bot", user_id="owner", user_message_id="message", timeout_seconds=0,
    )
    assert result["response_text"] == "Actual reply"


@pytest.mark.asyncio
async def test_queued_waiter_timeout_stays_pending_not_fake_answer():
    result = await wait_for_delivery_reply(
        Store(delivery()), Turns(turn()), "delivery-test",
        bot_id="bot", user_id="owner", user_message_id="message", timeout_seconds=0,
    )
    assert result["status"] == "QUEUED"
    assert "response_text" not in result


@pytest.mark.asyncio
async def test_direct_waiter_does_not_replay_in_flight_turn():
    result = await wait_for_direct_turn_reply(
        Turns(turn(ended_at=None)), "turn-test",
        bot_id="bot", user_id="owner", user_message_id="message", timeout_seconds=0,
    )
    assert result["status"] == "IN_FLIGHT"
    assert "response_text" not in result


# --- TASK-1231B: a FAILED original reports its verified restart-retry child ---

class ChildTurns:
    def __init__(self, turns):
        self.turns = turns

    def get_turn(self, turn_id):
        return self.turns.get(turn_id)


def restart_child(status="DELIVERED", **overrides):
    data = dict(id="delivery-child", status=status, target_bot_id="bot", sender_bot_id="owner",
                author_entity_type="bot", author_entity_id="system",
                user_message_id="child-message", turn_id="turn-child",
                idempotency_key="restart-retry:delivery-test",
                metadata={"ordinary_chat": {}, "restart_retry_of": "delivery-test",
                          "_request_identity_producer": "retry"},
                last_error=None)
    data.update(overrides)
    return SimpleNamespace(**data)


def follow(child, child_turn=None):
    original = delivery("FAILED", last_error="streamed durable turn ended with status=aborted")
    return resolve_delivery_reply(
        Store(original, [child] if child else []),
        ChildTurns({"turn-child": child_turn}), "delivery-test",
        bot_id="bot", user_id="owner", user_message_id="message",
    )


def test_failed_original_reports_delivered_restart_child_reply():
    result = follow(restart_child(), turn(trigger_message_id="child-message",
                                          response_text="Continued reply"))
    assert result == {"delivery_id": "delivery-test", "retry_delivery_id": "delivery-child",
                      "status": "DELIVERED", "turn_id": "turn-child",
                      "user_message_id": "child-message", "response_text": "Continued reply"}


def test_failed_original_with_queued_child_stays_pending():
    result = follow(restart_child("QUEUED"))
    assert result["status"] == "QUEUED" and "response_text" not in result


@pytest.mark.parametrize("override", [
    {"metadata": {"ordinary_chat": {}, "restart_retry_of": "other",
                  "_request_identity_producer": "retry"}},
    {"metadata": {"ordinary_chat": {}, "restart_retry_of": "delivery-test",
                  "_request_identity_producer": "bot"}},   # forged by a sender
    {"sender_bot_id": "someone-else"},
    {"idempotency_key": "restart-retry:other"},
], ids=["wrong-marker", "forged-producer", "other-sender", "other-key"])
def test_unverified_child_is_ignored(override):
    result = follow(restart_child(**override), turn(trigger_message_id="child-message"))
    assert result["status"] == "FAILED" and result["delivery_id"] == "delivery-test"
    assert "retry_delivery_id" not in result


def test_failed_original_without_child_keeps_its_error():
    result = follow(None)
    assert result["status"] == "FAILED" and "aborted" in result["error"]
