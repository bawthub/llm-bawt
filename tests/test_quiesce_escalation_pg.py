"""PostgreSQL tests for the TASK-1748 quiesce escalation.

A held run whose control row sits DELIVERED (queued at the bridge behind one
long tool) past the grace gets exactly one escalation: the bridge is asked to
interrupt the tool and run that queued command now, inside the registry frame.
The attempt and its outcome are one ``gate_escalations`` row, and the job's
roster shows it.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from llm_bawt.delivery.gate_steer_escalation import KIND_QUIESCE_ESCALATE
from llm_bawt.service.quiesce_escalation import ESCALATED, QuiesceEscalator
from tests.test_ops_quiesce_pg import rig  # noqa: F401
from tests.test_quiesce_control_producer_pg import (  # noqa: F401
    _controls,
    _member,
    _message,
    _open,
    _producer,
    _steer,
    _turn,
)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]

FRAME = "[quiesce frame]\n{items}"


@pytest.fixture(autouse=True)
def _cleanup(rig):
    yield
    rig.sql("DELETE FROM gate_escalations WHERE bot_id=:b", b=rig.bot)


@pytest.fixture(autouse=True)
def _frame(monkeypatch):
    monkeypatch.setattr("llm_bawt.ops.quiesce_prompts.render_quiesce_interrupt_frame", lambda bot: FRAME)


class Bridge:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.sent = reply or {"ok": True}, error, []

    async def send_steer(self, **kwargs):
        self.sent.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.reply


def _queued(rig, monkeypatch, **turn):
    """A held running turn whose control row is DELIVERED; returns (turn, member, control)."""
    turn_id = _turn(rig, **turn)
    job_id = _open(rig)
    assert _producer(rig).run_pass().enqueued == 1
    _steer(rig, monkeypatch)
    [control] = _controls(rig)
    assert control["status"] == "DELIVERED"
    return job_id, turn_id, _member(rig, turn_id), control


def _age(rig, control_id, seconds=120):
    rig.sql("UPDATE inter_bot_deliveries SET delivered_at = now() - (:s * interval '1 second') WHERE id=:id",
            s=seconds, id=control_id)


def _records(rig, gate_id):
    return rig.sql("SELECT * FROM gate_escalations WHERE gate_id=:g AND kind=:k ORDER BY id",
                   g=gate_id, k=KIND_QUIESCE_ESCALATE).mappings().all()


def test_a_control_queued_past_the_grace_is_escalated_once_and_recorded(rig, monkeypatch):
    job_id, turn_id, member, control = _queued(rig, monkeypatch)
    escalator = QuiesceEscalator(rig.deliveries)
    bridge = Bridge()
    assert asyncio.run(escalator.run_pass(bridge)).attempted == 0  # still inside the grace
    _age(rig, control["id"])

    result = asyncio.run(escalator.run_pass(bridge))
    assert (result.attempted, result.escalated) == (1, 1)
    [sent] = bridge.sent
    # The bridge's held key is the control row's message id (a UUID kept as is).
    assert sent["message_id"] == str(control["user_message_id"])
    assert (sent["session_key"], sent["target_request_id"], sent["backend"]) == (
        "sess-held", f"req-{turn_id}", "claude-code")
    assert (sent["origin"], sent["escalate"], sent["interrupt_frame"]) == ("system", True, FRAME)
    [record] = _records(rig, member["gate_id"])
    assert (record["subject"], record["outcome"], record["actor"]) == (str(member["id"]), ESCALATED,
                                                                     "system:quiesce")

    assert asyncio.run(escalator.run_pass(bridge)).attempted == 0  # one attempt, never retried
    assert len(bridge.sent) == 1

    assert rig.driver.step(job_id).outcome == "holding"
    [row] = json.loads(rig.row(job_id)["quiesce_json"])["roster"]
    assert row["turn_id"] == turn_id and row["escalation"] == ESCALATED and row["escalated_at"]


@pytest.mark.parametrize("bridge, outcome", [
    (Bridge(reply={"ok": False, "error": "escalation_other_queued"}), "refused:escalation_other_queued"),
    (Bridge(error=TimeoutError("no reply")), "uncertain:no reply"),
], ids=["refused", "uncertain"])
def test_a_failed_escalation_is_recorded_and_never_retried(rig, monkeypatch, bridge, outcome):
    _, _, member, control = _queued(rig, monkeypatch)
    _age(rig, control["id"])
    escalator = QuiesceEscalator(rig.deliveries)
    assert asyncio.run(escalator.run_pass(bridge)).escalated == 0
    assert [r["outcome"] for r in _records(rig, member["gate_id"])] == [outcome]
    assert asyncio.run(escalator.run_pass(bridge)).attempted == 0 and len(bridge.sent) == 1


def test_a_run_pinned_without_escalate_is_recorded_unsupported_without_a_call(rig, monkeypatch):
    _, _, member, control = _queued(rig, monkeypatch, caps="next")
    _age(rig, control["id"])
    bridge = Bridge()
    assert asyncio.run(QuiesceEscalator(rig.deliveries).run_pass(bridge)).attempted == 0
    assert bridge.sent == []
    assert [r["outcome"] for r in _records(rig, member["gate_id"])] == ["refused:escalate_unsupported"]


def test_an_ended_turn_or_a_control_not_yet_delivered_is_never_escalated(rig, monkeypatch):
    turn_id = _turn(rig)
    _open(rig)
    assert _producer(rig).run_pass().enqueued == 1  # QUEUED, not yet steered
    [control] = _controls(rig)
    rig.sql("UPDATE inter_bot_deliveries SET delivered_at = now() - interval '1 hour' WHERE id=:id",
            id=control["id"])
    bridge = Bridge()
    escalator = QuiesceEscalator(rig.deliveries)
    assert asyncio.run(escalator.run_pass(bridge)).attempted == 0

    _steer(rig, monkeypatch)
    _age(rig, control["id"])
    rig.end(turn_id, exited=False)
    assert asyncio.run(escalator.run_pass(bridge)).attempted == 0 and bridge.sent == []


# --- TASK-3045: abort fallback for holdouts that never drain -------------------

from llm_bawt.delivery.gate_steer_escalation import KIND_QUIESCE_ABORT  # noqa: E402
from llm_bawt.service.quiesce_escalation import ABORT_SOURCE, QuiesceHoldoutAborter  # noqa: E402


class _Service:
    def __init__(self, rig):
        self._turn_log_store = _Turns(rig)


class _Turns:
    def __init__(self, rig):
        self.rig = rig

    def get_turn(self, turn_id):
        return self.rig.sql("SELECT id FROM turn_logs WHERE id=:t", t=turn_id).mappings().first()


def _unsupported(rig):
    """A codex (exec) running turn: rostered unsupported, never asked."""
    turn_id = _turn(rig, backend="codex")
    _open(rig)
    _producer(rig).run_pass()
    member = _member(rig, turn_id)
    assert member["control_state"] == "unsupported"
    return turn_id, member


def _enrolled_ago(rig, member_id, seconds=240):
    rig.sql("UPDATE gate_members SET created_at = now() - (:s * interval '1 second') WHERE id=:id",
            s=seconds, id=member_id)


def _aborts(rig, gate_id):
    return rig.sql("SELECT * FROM gate_escalations WHERE gate_id=:g AND kind=:k ORDER BY id",
                   g=gate_id, k=KIND_QUIESCE_ABORT).mappings().all()


def test_an_unsteerable_holdout_past_the_abort_grace_is_stopped_once(rig):
    turn_id, member = _unsupported(rig)
    calls = []

    async def abort(service, turn, *, source, peer):
        calls.append((turn["id"], source))
        return "aborted:stopped"

    aborter = QuiesceHoldoutAborter(rig.deliveries)
    assert asyncio.run(aborter.run_pass(_Service(rig), abort)) == 0  # inside the grace
    _enrolled_ago(rig, member["id"])
    assert asyncio.run(aborter.run_pass(_Service(rig), abort)) == 1
    assert asyncio.run(aborter.run_pass(_Service(rig), abort)) == 0  # one attempt only
    assert calls == [(turn_id, ABORT_SOURCE)]
    [record] = _aborts(rig, member["gate_id"])
    assert record["outcome"] == "aborted:stopped" and record["turn_id"] == turn_id


def test_an_acked_or_ended_holdout_is_never_stopped(rig):
    turn_id, member = _unsupported(rig)
    _enrolled_ago(rig, member["id"])
    rig.sql("UPDATE gate_members SET ack_status='finishing' WHERE id=:id", id=member["id"])

    async def abort(*a, **k):
        raise AssertionError("must not abort")

    aborter = QuiesceHoldoutAborter(rig.deliveries)
    assert asyncio.run(aborter.run_pass(_Service(rig), abort)) == 0
    rig.sql("UPDATE gate_members SET ack_status=NULL WHERE id=:id", id=member["id"])
    rig.sql("UPDATE turn_logs SET ended_at=now(), status='completed' WHERE id=:t", t=turn_id)
    assert asyncio.run(aborter.run_pass(_Service(rig), abort)) == 0
    assert _aborts(rig, member["gate_id"]) == []


def test_the_abort_claim_marks_the_member_so_a_later_ack_is_refused(rig):
    """Codex review cmxjpkg3g: ack eligibility and the Stop intent are one
    transaction on the member row; record_ack's WHERE excludes the marker."""
    from llm_bawt.ops.quiesce import ABORT_MARKER

    turn_id, member = _unsupported(rig)
    _enrolled_ago(rig, member["id"])
    aborter = QuiesceHoldoutAborter(rig.deliveries)
    ask = aborter.claim(member["id"], member["bot_id"])
    assert ask is not None
    row = rig.sql("SELECT control_error FROM gate_members WHERE id=:id", id=member["id"]).first()
    assert row[0] == ABORT_MARKER
    # The ack UPDATE's guard, evaluated against the claimed row.
    left = rig.sql("SELECT count(*) FROM gate_members m WHERE m.id=:id"
                   " AND m.control_error IS DISTINCT FROM :marker",
                   id=member["id"], marker=ABORT_MARKER).scalar()
    assert left == 0


def test_an_aborted_holdout_is_named_in_the_roster_and_resume_facts(rig):
    """Codex round 2: the hold's roster and the resume notice both carry the Stop."""
    from llm_bawt.ops.quiesce import _escalations, _status_row
    from llm_bawt.ops.resume_sender import _HELD, QuiesceResumeSender
    from sqlalchemy import text

    turn_id, member = _unsupported(rig)
    _enrolled_ago(rig, member["id"])

    async def abort(*a, **k):
        return "aborted:stopped"

    assert asyncio.run(QuiesceHoldoutAborter(rig.deliveries).run_pass(_Service(rig), abort)) == 1
    job_id = rig.sql("SELECT owner_id FROM system_gates WHERE id=:g", g=member["gate_id"]).scalar_one()
    with rig.engine.connect() as conn:
        aborts = _escalations(conn, member["gate_id"], KIND_QUIESCE_ABORT)
        held = [dict(r) for r in conn.execute(text(_HELD), {"job": job_id}).mappings()]

    from types import SimpleNamespace

    status = SimpleNamespace(member_id=member["id"], turn_id=turn_id, drained=False, reason="running")
    row = _status_row(status, None, aborts.get(member["id"]))
    assert row["abort"] == "aborted:stopped" and row["aborted_at"]
    [h] = held
    assert QuiesceResumeSender._note(h)["abort"] == "aborted:stopped"


# --- TASK-3176: a "stopping" ack whose turn keeps running (a subagent) -------

def _acked(rig, member_id, status, seconds):
    rig.sql("UPDATE gate_members SET ack_status=:s, acked_at = now() - (:sec * interval '1 second')"
            " WHERE id=:id", s=status, sec=seconds, id=member_id)


def test_a_stopping_ack_whose_turn_stays_open_is_stopped_after_the_short_grace(rig):
    turn_id, member = _unsupported(rig)
    calls = []

    async def abort(service, turn, *, source, peer):
        calls.append(turn["id"])
        return "aborted:cancelled"

    aborter = QuiesceHoldoutAborter(rig.deliveries)
    _acked(rig, member["id"], "stopping", 5)
    assert asyncio.run(aborter.run_pass(_Service(rig), abort)) == 0  # just acked
    _acked(rig, member["id"], "stopping", 25)  # well inside the 180 s holdout grace
    assert asyncio.run(aborter.run_pass(_Service(rig), abort)) == 1
    assert asyncio.run(aborter.run_pass(_Service(rig), abort)) == 0
    assert calls == [turn_id]


def test_a_finished_ack_is_never_stopped(rig):
    turn_id, member = _unsupported(rig)
    _enrolled_ago(rig, member["id"])
    _acked(rig, member["id"], "finished", 600)

    async def abort(*a, **k):
        raise AssertionError("must not abort")

    assert asyncio.run(QuiesceHoldoutAborter(rig.deliveries).run_pass(_Service(rig), abort)) == 0


def test_a_refused_escalation_falls_through_to_the_stop(rig):
    from llm_bawt.delivery.gate_steer_escalation import (
        KIND_QUIESCE_ESCALATE, record_gate_escalation,
    )

    turn_id, member = _unsupported(rig)
    with rig.engine.begin() as conn:
        record_gate_escalation(conn, gate_id=member["gate_id"], bot_id=member["bot_id"],
                               kind=KIND_QUIESCE_ESCALATE, subject=str(member["id"]),
                               actor="system:quiesce", turn_id=turn_id,
                               outcome="refused:steer_already_started")
    rig.sql("UPDATE gate_escalations SET created_at = now() - interval '30 seconds'"
            " WHERE gate_id=:g AND kind=:k", g=member["gate_id"], k=KIND_QUIESCE_ESCALATE)
    calls = []

    async def abort(service, turn, *, source, peer):
        calls.append(turn["id"])
        return "aborted:cancelled"

    assert asyncio.run(QuiesceHoldoutAborter(rig.deliveries).run_pass(_Service(rig), abort)) == 1
    assert calls == [turn_id]
