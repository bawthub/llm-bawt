"""bots_send_message mode resolution + cross-mode idempotency (TASK-1015).

Replays the 2026-10-04 Al -> Caid incident: a waited send interrupted mid-wait,
then a same-key async retry. Before TASK-1015 the waited path bypassed the
durable table entirely and the retry started a second target turn.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

import llm_bawt.mcp_server.server as server  # registers tools; import first
import llm_bawt.mcp_server.inter_bot_tools as tools  # noqa: E402
from llm_bawt.mcp_server.inter_bot_send_mode import (
    AUTO,
    STEER_OR_IDLE,
    WHEN_IDLE,
    SendModeError,
    resolve_send_mode,
)


def _mode(**overrides: Any):
    kwargs = dict(
        delivery=None, queue_if_busy=False, fire_and_forget=None,
        wait_for_reply=False, task_id=None, idempotency_key=None,
    )
    kwargs.update(overrides)
    return resolve_send_mode(**kwargs)


# ---- resolver -------------------------------------------------------------

def test_default_is_async_auto() -> None:
    """TASK-2773: an unset delivery is auto, a steer row limited to the same card."""
    mode = _mode()
    assert (mode.delivery, mode.wait) == (AUTO, False)
    assert mode.auto and mode.prefer_steer and not mode.steer_only
    assert _mode(delivery="auto").delivery == AUTO
    explicit = _mode(delivery="steer_or_idle")
    assert explicit.delivery == STEER_OR_IDLE and not explicit.auto


def test_auto_contradicts_queue_if_busy_and_a_wait_is_when_idle() -> None:
    with pytest.raises(SendModeError):
        _mode(delivery="auto", queue_if_busy=True)
    assert _mode(wait_for_reply=True).delivery == WHEN_IDLE


def test_http_body_without_prefer_steer_is_auto_and_explicit_flags_are_not() -> None:
    from llm_bawt.inter_bot_send import BatchDeliveryCreate, DeliveryCreate

    def body(**kw):
        return DeliveryCreate(target_bot_id="b", message="m", **kw)

    assert body().is_auto
    assert body(auto_delivery=True, prefer_steer=True).is_auto
    assert not body(prefer_steer=True).is_auto
    assert not body(prefer_steer=False).is_auto
    assert not body(steer_only=True).is_auto
    with pytest.raises(ValueError):
        body(auto_delivery=True, prefer_steer=False)
    batch = BatchDeliveryCreate(targets=["b"], message="m")
    assert batch.mode == "auto" and batch.for_target("b", {}).is_auto
    assert not BatchDeliveryCreate(targets=["b"], message="m", mode="steer_or_idle").for_target("b", {}).is_auto


def test_queue_if_busy_and_aliases_mean_when_idle() -> None:
    assert _mode(queue_if_busy=True).delivery == WHEN_IDLE
    for alias in ("when_idle", "when-idle", "queued", "queue_if_busy"):
        assert _mode(delivery=alias).delivery == WHEN_IDLE
    assert _mode(delivery="immediate").delivery == STEER_OR_IDLE


def test_incident_combo_is_durable_waited_when_idle() -> None:
    mode = _mode(
        delivery="when_idle", queue_if_busy=True, fire_and_forget=False,
        task_id="TASK-1013", idempotency_key="TASK-1013:START",
    )
    assert (mode.delivery, mode.wait) == (WHEN_IDLE, True)


@pytest.mark.parametrize("overrides", [
    {"wait_for_reply": True, "fire_and_forget": True},
    {"queue_if_busy": True, "delivery": "steer_or_idle"},
    {"queue_if_busy": True, "delivery": "immediate"},
    {"wait_for_reply": True, "delivery": "steer_or_idle"},
    {"fire_and_forget": False, "delivery": "immediate"},
    {"wait_for_reply": True, "task_id": "TASK-1"},
    {"delivery": "sideways"},
])
def test_conflicting_combinations_are_rejected(overrides: dict) -> None:
    with pytest.raises(SendModeError):
        _mode(**overrides)


def test_task_handoff_wait_allowed_with_key() -> None:
    assert _mode(wait_for_reply=True, task_id="TASK-1", idempotency_key="TASK-1:READY").wait


# ---- tool-level behavior --------------------------------------------------

class FakeDurable:
    """Stand-in for inter_bot_deliveries' (sender, target, key) uniqueness."""

    def __init__(self) -> None:
        self.rows: dict[tuple, dict] = {}
        self.enqueue_calls: list[dict] = []

    async def enqueue(self, **kwargs: Any) -> dict:
        self.enqueue_calls.append(kwargs)
        key = (kwargs["sender_bot_id"], kwargs["target_bot_id"], kwargs["idempotency_key"])
        if key in self.rows and kwargs["idempotency_key"]:
            return {**self.rows[key], "duplicate": True}
        n = len(self.rows) + 1
        row = {"delivery_id": f"delivery-{n}", "turn_id": f"turn-delivery-{n}",
               "status": "QUEUED", "duplicate": False, "reply_mode": kwargs["reply_mode"]}
        self.rows[key] = row
        return row

    async def find(self, sender: str, target: str, key: str) -> dict | None:
        return self.rows.get((sender, target, key))


async def _no_refusal(_target_bot_id: str) -> None:
    """Every fixture target is active; tag refusals are covered in test_bot_tag_discovery."""
    return None


def _install(monkeypatch: pytest.MonkeyPatch, durable: FakeDurable, *, busy: dict | None = None):
    async def check(_target: str):
        return busy

    monkeypatch.setattr(server, "_enqueue_durable", durable.enqueue)
    monkeypatch.setattr(server, "_find_delivery_by_key", durable.find)
    monkeypatch.setattr(server, "_check_bot_in_turn", check)
    monkeypatch.setattr(server, "_bot_send_wait_ceiling_seconds", lambda: 300.0)
    monkeypatch.setattr(tools, "_target_refusal", _no_refusal)


def test_interrupted_wait_then_same_key_async_retry_reuses_one_delivery(monkeypatch) -> None:
    durable = FakeDurable()
    _install(monkeypatch, durable)

    async def interrupted(_receipt: dict, _wait: float) -> dict:
        raise asyncio.CancelledError  # caller steered mid-wait

    monkeypatch.setattr(server, "_await_delivery", interrupted)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(server.send_message_to_bot(
            target_bot_id="caid", message="execute", sender_bot_id="al",
            delivery="when_idle", queue_if_busy=True, fire_and_forget=False,
            idempotency_key="TASK-1013:START", task_id="TASK-1013",
        ))
    # The receipt was persisted BEFORE the wait began.
    assert len(durable.rows) == 1

    retry = asyncio.run(server.send_message_to_bot(
        target_bot_id="caid", message="execute (retry)", sender_bot_id="al",
        delivery="when_idle", fire_and_forget=True,
        idempotency_key="TASK-1013:START", task_id="TASK-1013",
    ))
    assert retry["duplicate"] is True
    assert retry["delivery_id"] == "delivery-1"
    assert retry["dispatched"] is True and retry["mode"] == "async"
    assert retry["reply_mode"] == "waited"  # The original target instruction is immutable.
    assert durable.enqueue_calls[0]["reply_mode"] == "waited"
    assert len(durable.rows) == 1


def test_waited_retry_reattaches_even_while_target_busy(monkeypatch) -> None:
    durable = FakeDurable()
    durable.rows[("al", "caid", "K")] = {"delivery_id": "delivery-9", "turn_id": "turn-delivery-9",
                                         "status": "DISPATCHING"}
    _install(monkeypatch, durable, busy={"turn_id": "turn-delivery-9", "status": "streaming"})
    seen: list[dict] = []

    async def wait(receipt: dict, _wait: float) -> dict:
        seen.append(receipt)
        return {**receipt, "status": "DELIVERED", "success": True, "content": "report"}

    monkeypatch.setattr(server, "_await_delivery", wait)
    result = asyncio.run(server.send_message_to_bot(
        target_bot_id="caid", message="x", sender_bot_id="al",
        wait_for_reply=True, idempotency_key="K",
    ))
    assert result["success"] is True and result["content"] == "report"
    assert seen[0]["delivery_id"] == "delivery-9" and seen[0]["duplicate"] is True
    assert durable.enqueue_calls == []


def test_waited_send_to_busy_target_has_no_side_effect(monkeypatch) -> None:
    durable = FakeDurable()
    _install(monkeypatch, durable, busy={"turn_id": "turn-x", "status": "streaming"})
    result = asyncio.run(server.send_message_to_bot(
        target_bot_id="caid", message="x", sender_bot_id="al", wait_for_reply=True,
    ))
    assert result["in_turn"] is True and result["dispatched"] is False
    assert durable.enqueue_calls == []


def test_conflict_is_rejected_before_any_side_effect(monkeypatch) -> None:
    durable = FakeDurable()
    _install(monkeypatch, durable)
    result = asyncio.run(server.send_message_to_bot(
        target_bot_id="caid", message="x", sender_bot_id="al",
        wait_for_reply=True, delivery="steer_or_idle",
    ))
    assert result["success"] is False and result["dispatched"] is False
    assert durable.enqueue_calls == []


def test_waited_enqueue_is_when_idle_with_target_budget(monkeypatch) -> None:
    durable = FakeDurable()
    _install(monkeypatch, durable)

    async def wait(receipt: dict, wait_seconds: float) -> dict:
        return {**receipt, "success": True, "wait": wait_seconds}

    monkeypatch.setattr(server, "_await_delivery", wait)
    result = asyncio.run(server.send_message_to_bot(
        target_bot_id="caid", message="x", sender_bot_id="al",
        wait_for_reply=True, timeout_seconds=60,
    ))
    call = durable.enqueue_calls[0]
    assert call["prefer_steer"] is False
    assert call["reply_mode"] == "waited"
    assert call["timeout_seconds"] == 1800.0  # target turn is not killed by caller budget
    assert result["wait"] == 60 and result["reply_mode"] == "waited" and "mode" not in result


def test_waited_inbound_turn_blocks_duplicate_callback_but_allows_distinct_followup(monkeypatch) -> None:
    from llm_bawt.mcp_server import task_association

    durable = FakeDurable()
    _install(monkeypatch, durable)
    token = "a" * 32
    origin = f"delivery-{token}"
    turn = f"turn-delivery-{token}"
    message_id = "a0000000-0000-0000-0000-000000000001"
    monkeypatch.setattr(task_association, "current_task_turn_context", lambda: SimpleNamespace(
        bot_id="gavel", turn_id=turn, trigger_message_id=message_id,
    ))

    async def get_json(_path):
        return {"turn_id": turn, "user_message_id": message_id,
                "target_bot_id": "gavel", "sender_bot_id": "nova",
                "reply_mode": "waited"}

    monkeypatch.setattr(server, "_get_json", get_json)
    duplicate = asyncio.run(server.send_message_to_bot(
        target_bot_id="nova", message="SPLIT", sender_bot_id="gavel",
    ))
    assert duplicate["dispatched"] is False
    assert duplicate["in_reply_to_delivery_id"] == origin
    assert durable.enqueue_calls == []
    distinct = asyncio.run(server.send_message_to_bot(
        target_bot_id="nova", message="Unrelated update", sender_bot_id="gavel",
        separate_message_reason="New information not part of the decision",
    ))
    assert distinct["dispatched"] is True
    assert len(durable.enqueue_calls) == 1
    # An async or misattributed origin never blocks a reverse callback.
    async def async_origin(_path):
        return {**await get_json(_path), "reply_mode": "async"}
    monkeypatch.setattr(server, "_get_json", async_origin)
    separate = asyncio.run(server.send_message_to_bot(
        target_bot_id="nova", message="READY", sender_bot_id="gavel",
    ))
    assert separate["dispatched"] is True
    assert len(durable.enqueue_calls) == 2


def test_waited_inbound_guard_requires_exact_signed_origin(monkeypatch) -> None:
    from llm_bawt.mcp_server import task_association

    durable = FakeDurable()
    _install(monkeypatch, durable)
    token = "b" * 32
    turn = f"turn-delivery-{token}"
    monkeypatch.setattr(task_association, "current_task_turn_context", lambda: SimpleNamespace(
        bot_id="gavel", turn_id=turn, trigger_message_id="original",
    ))

    async def wrong(_path):
        return {"turn_id": turn, "user_message_id": "different",
                "target_bot_id": "gavel", "sender_bot_id": "nova",
                "reply_mode": "waited"}

    monkeypatch.setattr(server, "_get_json", wrong)
    result = asyncio.run(server.send_message_to_bot(
        target_bot_id="nova", message="Separate", sender_bot_id="gavel",
    ))
    assert result["dispatched"] is True


def test_async_when_idle_does_not_claim_sender_waits(monkeypatch) -> None:
    durable = FakeDurable()
    _install(monkeypatch, durable)
    result = asyncio.run(server.send_message_to_bot(
        target_bot_id="caid", message="x", sender_bot_id="al",
        delivery="when_idle", idempotency_key="K",
    ))
    assert result["reply_mode"] == "async"
    assert durable.enqueue_calls[0]["prefer_steer"] is False
    assert durable.enqueue_calls[0]["reply_mode"] == "async"


# ---- bounded wait ----------------------------------------------------------

def test_await_delivery_reads_reply_from_exact_turn(monkeypatch) -> None:
    responses = {
        "/v1/inter-bot-deliveries/delivery-1": {"status": "DELIVERED", "turn_id": "turn-delivery-1"},
        "/v1/turn-logs/turn-delivery-1": {"response": "the reply", "status": "ok", "model": "m"},
    }

    async def get_json(path: str):
        return responses.get(path)

    monkeypatch.setattr(server, "_get_json", get_json)
    result = asyncio.run(tools._await_delivery(
        {"delivery_id": "delivery-1", "status": "QUEUED"}, 5.0,
    ))
    assert result["success"] is True and result["content"] == "the reply"
    assert result["turn_status"] == "ok"


def test_await_delivery_reports_stopped_started_turn_as_failure(monkeypatch) -> None:
    async def get_json(path: str):
        if path == "/v1/turn-logs/turn-delivery-1":
            return {"response": "partial work", "status": "aborted", "model": "m"}
        return None

    monkeypatch.setattr(server, "_get_json", get_json)
    result = asyncio.run(tools._await_delivery({
        "delivery_id": "delivery-1", "status": "DELIVERED",
        "turn_id": "turn-delivery-1", "last_error": "Stopped by user after it ran",
        "metadata": {"stopped_after_start": True},
    }, 5.0))
    assert result["success"] is False and result["dispatched"] is True
    assert result["error"] == "Stopped by user after it ran"
    assert result["content"] == ""
    assert result["partial"] is True and result["partial_content"] == "partial work"
    assert result["turn_status"] == "aborted"


def test_await_delivery_timeout_is_in_flight_not_failure_to_dispatch(monkeypatch) -> None:
    async def get_json(_path: str):
        return {"status": "DISPATCHING"}

    monkeypatch.setattr(server, "_get_json", get_json)
    monkeypatch.setattr(tools, "_now", iter([0.0, 0.0, 10.0]).__next__)
    result = asyncio.run(tools._await_delivery(
        {"delivery_id": "delivery-1", "status": "QUEUED"}, 1.0,
    ))
    assert result["error"] == "timeout" and result["in_flight"] is True
    assert result["dispatched"] is True
    assert "SAME idempotency_key" in result["warning"]


def test_await_delivery_surfaces_failed_terminal(monkeypatch) -> None:
    async def get_json(_path: str):
        return {"status": "FAILED", "last_error": "dead-lettered"}

    monkeypatch.setattr(server, "_get_json", get_json)
    result = asyncio.run(tools._await_delivery(
        {"delivery_id": "delivery-1", "status": "QUEUED"}, 5.0,
    ))
    assert result["success"] is False and result["error"] == "dead-lettered"


def test_a_held_auto_row_still_reports_auto_and_no_longer_steers():
    from llm_bawt.inter_bot_auto_delivery import AUTO_KEY, is_auto, requested_auto

    held = {AUTO_KEY: "held", "prefer_steer": False}
    assert requested_auto(held) and not is_auto(held)
    assert is_auto({AUTO_KEY: True}) and not requested_auto({"prefer_steer": True})


@pytest.mark.parametrize("metadata,unsent", [
    ({"steer_generation": 1, "steer_claimed_generation": 0}, True),
    ({"steer_generation": 0, "steer_claimed_generation": 0}, False),
    ({"steer_generation": 1}, False),  # claimed before the field existed: ambiguous
])
def test_unsent_steer_needs_a_newer_generation_than_the_claim(metadata, unsent):
    from llm_bawt.inter_bot_auto_delivery import unsent_steer

    assert unsent_steer({"delivery_mode": "steer", "metadata_json": metadata}) is unsent
    assert unsent_steer({"delivery_mode": None, "metadata_json": metadata}) is False


@pytest.mark.parametrize("row,after", [
    ({"delivery_mode": None, "metadata_json": {}}, {}),               # first claim
    ({"delivery_mode": "steer", "metadata_json": {"steer_generation": 1,
      "steer_claimed_generation": 0}}, {"steer_claimed_generation": 0}),  # unsent generation
    ({"delivery_mode": "steer", "metadata_json": {"steer_claimed_generation": 0}}, None),  # replay
    ({"delivery_mode": "steer", "metadata_json": {}}, None),           # legacy: unknown
])
def test_unclaim_hands_back_only_a_generation_this_attempt_first_claimed(row, after):
    from llm_bawt.inter_bot_auto_delivery import claimed_generation, unclaim, unsent_steer

    meta = {**row["metadata_json"], **claimed_generation(row)}
    merged = unclaim(meta)
    if after is None:
        assert merged == {}
    else:
        restored = {**meta, **merged}
        assert unsent_steer({"delivery_mode": "steer", "metadata_json": restored})
