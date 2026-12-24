"""TASK-2853: a gate refusal's typed detail (reason, owner, expiry, advice)."""

from __future__ import annotations

from datetime import datetime, timezone

from llm_bawt.delivery.gate_refusal import gate_owner_label, refusal_detail, refusal_detail_for
from llm_bawt.delivery.turn_admission import SystemGateRefused
from llm_bawt.delivery.turn_gates import GateBlock

UNTIL = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)


def _block(mode="deny", owner_id="freeze:ops:job-abcdef1234567890", owner_kind="operator"):
    return GateBlock(id=415, mode=mode, owner_kind=owner_kind, owner_id=owner_id,
                     reason="worktree reap", expires_at=UNTIL)


class _Conn:
    def __init__(self, bot):
        self.bot, self.params = bot, None

    def execute(self, _sql, params):
        self.params = params
        return self

    def scalar(self):
        return self.bot


def test_freeze_detail_is_typed_and_keeps_the_legacy_string():
    refused = SystemGateRefused(_block())
    detail = refusal_detail(refused, owner="al")
    assert detail["error"] == "system_frozen" and detail["dispatched"] is False
    assert detail["detail"] == str(refused) == "system_frozen: worktree reap (until 2030-01-01T12:00:00+00:00)"
    assert (detail["reason"], detail["owner"], detail["gate_id"], detail["until"]) == (
        "worktree reap", "al", 415, "2030-01-01T12:00:00+00:00")
    assert detail["message"].startswith("System frozen by al until 12:00 UTC.")
    assert "not sent" in detail["message"] and "send it again after 12:00 UTC" in detail["message"]


def test_bot_scoped_freeze_names_the_bot_not_the_system():
    block = GateBlock(id=416, mode="deny", owner_kind="operator", owner_id="sample-user",
                      reason="probe", expires_at=UNTIL, held_bots=frozenset({"probe"}))
    message = refusal_detail(SystemGateRefused(block))["message"]
    assert message.startswith("probe is held by sample-user until 12:00 UTC")
    assert "System frozen" not in message and "rest of the system is running" in message


def test_hold_detail_says_try_again_shortly():
    detail = refusal_detail(SystemGateRefused(_block(mode="hold", owner_kind="job", owner_id="q1")))
    assert detail["error"] == "system_held" and "try again shortly" in detail["message"]


def test_owner_label_names_the_bot_behind_an_ops_freeze():
    conn = _Conn("al")
    assert gate_owner_label(conn, _block()) == "al (ops freeze job abcdef12)"
    assert conn.params == {"id": "abcdef1234567890"}
    assert gate_owner_label(_Conn(None), _block()) == "ops freeze job abcdef12"
    assert gate_owner_label(None, _block(owner_id="freeze:fixture-user")) == "fixture-user"
    assert refusal_detail_for(conn, SystemGateRefused(_block()))["owner"] == "al (ops freeze job abcdef12)"
