"""Quiesce driver: hold a scope's agent turns, wait for them to drain, then
dispatch the job inside a protected interval (TASK-1233 C).

A quiesce job is created QUIESCING and is never claimed from QUEUED
(:meth:`.store.OpsStore.claim_job`). This driver, run by the ops reconciler,
moves it forward one bounded step at a time:

1. **Lease.** Every step runs in ONE transaction that first locks the
   operation row (the same order as a slot claim), then claims or renews the
   job's driver lease on the DB clock. A step whose claim matches no row
   (another driver holds a live lease, or the job left QUIESCING) rolls back
   having written nothing, so a stale driver can never open an orphan gate.
2. **Open.** No gate yet: a disabled operation fails the job (no action
   submitted); a job still unopened ``quiesce_timeout_seconds`` after
   submission fails ``quiesce_timeout`` (a preflight that keeps failing, noted
   by :meth:`QuiesceDriver.note_unopened`, or a slot that never frees; a live
   call, :meth:`QuiesceDriver.wait_for_call`, starts that time again when it ends); a
   reached concurrency cap waits with a visible note; otherwise
   ``activate_hold`` opens a job-owned hold gate (id = generation) and the
   quiesce deadline starts on the DB clock.
3. **Hold.** Each step renews the gate. A gate that lapsed (the driver was
   away longer than its TTL) is rebuilt as a new generation with its
   predecessor's undrained members carried forward, or fails the job
   ``quiesce_lost`` past the deadline. Then the roster's drain status: all
   drained → dispatch; past the deadline → fail ``quiesce_timeout``.
4. **Dispatch (CAS).** The gate is extended to cover the start delay, the
   action's timeout and two margins, and the worker is given
   ``start_not_after = expires_at - timeout - margin``: it refuses to start
   later (:func:`.worker.fence_expired`), so the action always finishes
   inside the hold. The job moves to DISPATCHING in the same transaction;
   the caller then submits it exactly like a claimed job.

Any terminal job's gates are released, and their members' pending steers
cancelled, by :meth:`QuiesceDriver.release_terminal` (reconciler sweep).

**Visibility (TASK-1233 (f)).** Each step that changes the job's phase
records ``quiesce_json.phase = {name, since}`` (DB clock) and logs one INFO
line: waiting_call | waiting_slot | preflight_blocked | draining |
dispatch_pending (all drained, dispatch CAS not yet taken) | dispatched | failed | cancelled.
:func:`cancel_quiesce_job` is the operator cancel before dispatch: same lock
order as a step, a QUIESCING -> CANCELLED CAS, then every gate generation is
released. PostgreSQL only.
"""
from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable

from sqlalchemy import text

from ..delivery.settle import CANCELLED, settle_where
from ..prompt_text import prompt_text
from ..system_events import SystemEventEmitter
from ..delivery.turn_admission import activate_hold
from ..delivery.turn_gates import (GateScope, GateSpec, extend_gate, gate_drain_status,
                                  release_gates)
from .events import append_job_transition_by_id
from .models import (JOB_CANCELLED, JOB_DISPATCHING, JOB_FAILED, JOB_QUIESCING, JOB_TERMINAL_STATES,
                     open_budget_start)
from .quiesce_prompts import END_TURN_NEW_TURN_KEY, END_TURN_NO_RECEIPT_KEY
from .store import (lock_snapshot_operations, sequence_conflict, slot_cap_reached, slot_holders,
                    snapshot_changed_reason)

logger = logging.getLogger(__name__)

LEASE_SECONDS = 30
GATE_TTL_SECONDS = 60
MARGIN_SECONDS = 30
# TASK-2121: "finished" = nothing left to resume (definition in
# quiesce_prompts.FINISHED_DEFINITION); it must carry a note and gets no resume.
ACK_FINISHED = "finished"
ACK_STATUSES = ("stopping", "cannot_stop", ACK_FINISHED)


class AckNoteRequired(ValueError):
    """A "finished" ack without a note naming what wakes the bot next."""


class QuiesceUnavailable(RuntimeError):
    """Quiesce needs the canonical PostgreSQL database."""


@dataclass(frozen=True)
class StepResult:
    """What one driver step did. ``dispatch``: the job is now DISPATCHING
    with a fence and the caller must submit it."""

    outcome: str
    dispatch: bool = False


class TurnGates:
    """The admission-side gate operations the driver uses (injectable for tests)."""

    def activate(self, conn, spec: GateSpec, predecessor: int | None):
        return activate_hold(conn, spec, predecessor=predecessor, fresh_clock=True)

    def drain_status(self, conn, gate_id: int) -> list[Any]:
        return gate_drain_status(conn, gate_id)


def cancel_pending_controls(conn, *, gate_ids: Iterable[int]) -> int:
    """Cancel every not-yet-asked steer of these generations' members (TASK-1431 §3).

    Under each member bot's ``lock_target`` (sorted, as ``activate_hold``), so
    it is serialized with the producer's link step and the control claim. The
    members go ``cancelled``; then each control row they linked is released
    reference-counted: a QUEUED row is cancelled only when no other live
    member still links it (another job, or this job's next generation). A
    STEERING row is left to settle; once nothing links it, its grant is
    refused. Returns the members cancelled.
    """
    from ..delivery.control_lane import NOT_NEEDED
    from ..delivery.system_gate_admission import LIVE_MEMBER_SQL
    from ..delivery.turn_admission import lock_target

    ids = sorted({int(i) for i in gate_ids})
    if not ids:
        return 0
    for bot_id in conn.execute(text(
        "SELECT DISTINCT bot_id FROM gate_members"
        " WHERE gate_id = ANY(:ids) AND control_state IN ('pending','steering') ORDER BY bot_id"
    ), {"ids": ids}).scalars().all():
        lock_target(conn, bot_id)
    links = conn.execute(text(
        "UPDATE gate_members SET control_state='cancelled', control_changed_at=now()"
        " WHERE gate_id = ANY(:ids) AND control_state IN ('pending','steering')"
        " RETURNING control_delivery_id"
    ), {"ids": ids}).scalars().all()
    linked = sorted({delivery for delivery in links if delivery})
    if linked:
        still_linked = LIVE_MEMBER_SQL.format(
            where="m.control_delivery_id = d.id AND m.control_state = 'steering'")
        settle_where(
            conn, CANCELLED,
            "d.id = ANY(:linked) AND d.lane = 'control' AND d.status = 'QUEUED'"
            f" AND NOT EXISTS ({still_linked})",
            {"linked": linked}, delivery_mode="skipped", error=f"{NOT_NEEDED}:control_released",
            reason_code="control_released")
    return len(links)


def release_job_gates(conn, job_id: str) -> list[int]:
    """Release all of a job's gates and cancel their members' pending steers."""
    released = release_gates(conn, owner_id=job_id)
    every = [row[0] for row in conn.execute(text(
        "SELECT id FROM system_gates WHERE owner_kind='job' AND owner_id=:job"
    ), {"job": job_id}).all()]
    cancel_pending_controls(conn, gate_ids=every)
    return released


#: ``gate_members.control_error`` once a holdout Stop claims the member (TASK-3045).
ABORT_MARKER = "quiesce_abort"


def record_ack(engine, *, bot_id: str, turn_id: str, status: str, note: str | None = None) -> int | None:
    """Record a held turn's answer to a quiesce steer; the gate id, or ``None``
    when the turn is no member of the current live generation of a job that is
    still QUIESCING. Once the job dispatches the drain decision is made, so a
    later answer has nothing to inform and is refused, not silently stored."""
    if status not in ACK_STATUSES:
        raise ValueError(f"ack status must be one of {list(ACK_STATUSES)}")
    note = (note or "").strip() or None
    if status == ACK_FINISHED and note is None:
        raise AckNoteRequired('"finished" needs a note naming what wakes you next for your task '
                              '(e.g. "gate receipt", "none: task closed")')
    if engine is None or engine.dialect.name != "postgresql":
        raise QuiesceUnavailable("quiesce requires PostgreSQL")
    with engine.begin() as conn:
        row = conn.execute(text(
            "UPDATE gate_members m SET ack_status=:status, ack_note=:note, acked_at=now()"
            " FROM system_gates g JOIN ops_jobs j"
            "   ON j.id=g.owner_id AND g.owner_kind='job' AND j.quiesce_gate_id=g.id"
            " WHERE g.id=m.gate_id AND g.released_at IS NULL AND g.expires_at > now()"
            "   AND j.state=:quiescing AND m.bot_id=:bot AND m.turn_id=:turn"
            # TASK-3045: a holdout Stop already claimed this member; a
            # row-local marker so a waiting UPDATE rechecks it (EPQ).
            "   AND m.control_error IS DISTINCT FROM :abort_marker"
            " RETURNING m.gate_id"
        ), {"status": status, "note": (note or None) and note[:2000], "bot": bot_id,
            "turn": turn_id, "quiescing": JOB_QUIESCING,
            "abort_marker": ABORT_MARKER}).first()
    return int(row[0]) if row else None


def scope_covers_bot(conn, snapshot: dict[str, Any], bot_id: str) -> bool:
    """Whether a quiesce snapshot's scope covers ``bot_id``'s current profile."""
    row = conn.execute(text("SELECT bot_type, agent_backend FROM bot_profiles WHERE slug=:slug"),
                       {"slug": bot_id}).mappings().first()
    if row is None:
        return False
    scope = GateScope.from_json(snapshot["quiesce"]["scope"])
    return scope.covers(bot_id, bot_type=row["bot_type"], agent_backend=row["agent_backend"])


def caller_instruction(engine, job_id: str, bot_id: str | None) -> dict[str, Any] | None:
    """What the job's own caller must do while the job is QUIESCING and holds it.

    The caller's running turn is in the hold roster like any other member
    (coordinator ruling): the job dispatches only once that turn exits. Polling
    ops_job_status in the same turn keeps the turn alive until the quiesce
    deadline fails the job, so the caller is told to end its turn.
    ``result_delivery`` says truthfully how it learns the outcome:

    * ``new_turn``: the terminal receipt arrives as a new turn (TASK-1233 e):
      an approved job's continuation, or a direct job's receipt callback.
    * ``none``: a direct job whose scope covers a caller that had no session to
      bind a callback to. Nothing is pushed; it checks
      ops_job_status in a later turn.

    ``None`` for any other state, any other bot, or a caller the job does not
    hold. The message is prompt-registry text resolved for ``bot_id``.
    """
    if not bot_id or engine is None or engine.dialect.name != "postgresql":
        return None
    with engine.connect() as conn:
        job = conn.execute(text(
            "SELECT state, invocation_snapshot_json, approval_request_id, caller_bot_id,"
            " receipt_callback_json FROM ops_jobs WHERE id=:id"
        ), {"id": job_id}).mappings().first()
        if job is None or job["state"] != JOB_QUIESCING or job["caller_bot_id"] != bot_id:
            return None
        callback = json.loads(job["receipt_callback_json"]) if job["receipt_callback_json"] else {}
        if not job["approval_request_id"] and callback.get("bot_id") == bot_id:
            held, delivery = True, "new_turn"
        else:
            held = scope_covers_bot(conn, json.loads(job["invocation_snapshot_json"]), bot_id)
            delivery = "new_turn" if job["approval_request_id"] else "none"
    if not held:
        return None
    key = END_TURN_NEW_TURN_KEY if delivery == "new_turn" else END_TURN_NO_RECEIPT_KEY
    return {"action": "end_turn", "held_bot": bot_id, "result_delivery": delivery,
            "message": prompt_text(key, bot_id)}


def _utc_iso(value) -> str:
    """UTC ISO text: pooled connections can carry different session TimeZones."""
    return value.astimezone(timezone.utc).isoformat()


def _log_phase(job_id: str, slug: str, prior: str | None, name: str, receipt: dict[str, Any],
               deadline: Any, detail: str | None) -> None:
    roster = receipt.get("roster") or []
    generations = receipt.get("generations") or []
    logger.info("quiesce job=%s op=%s phase %s->%s gate=%s drained=%d/%d deadline=%s%s",
                job_id, slug, prior or "submitted", name, generations[-1] if generations else None,
                sum(1 for member in roster if member.get("drained")), len(roster),
                deadline.isoformat() if deadline is not None else None,
                f" ({detail})" if detail else "")


def set_phase(receipt: dict[str, Any], name: str, *, at: Any, job_id: str, slug: str,
              deadline: Any, detail: str | None = None) -> None:
    """Record the driver phase in the job's quiesce receipt, logging a change once."""
    prior = (receipt.get("phase") or {}).get("name")
    if prior == name:
        return
    receipt["phase"] = {"name": name, "since": _utc_iso(at)}
    _log_phase(job_id, slug, prior, name, receipt, deadline, detail)


def cancel_quiesce_job(engine, job_id: str, *, actor: str, reason: str | None = None) -> tuple[str, str | None]:
    """Cancel a QUIESCING job before dispatch: ``(outcome, state)``.

    One transaction in the driver's lock order: the operation row FOR UPDATE
    (so an in-flight step finishes first), then a state CAS QUIESCING ->
    CANCELLED on the job row (every later driver claim and note matches
    nothing), then the job's gates are released and pending steers cancelled.
    A job that already dispatched is ``not_cancellable``: its action may run.
    ``actor`` is the operator's self-asserted label, recorded as claimed.
    """
    if engine is None or engine.dialect.name != "postgresql":
        raise QuiesceUnavailable("quiesce requires PostgreSQL")
    events = SystemEventEmitter(engine)
    claimed = {"actor_claimed": actor, "reason": reason}
    error = (f"cancelled by operator (claimed actor: {actor}) before dispatch; no action submitted"
             + (f": {reason}" if reason else ""))
    with engine.begin() as conn:
        slug = conn.execute(text("SELECT operation_slug FROM ops_jobs WHERE id=:id"),
                            {"id": job_id}).scalar()
        if slug is None:
            return "missing", None
        conn.execute(text("SELECT 1 FROM ops_operations WHERE slug=:slug FOR UPDATE"), {"slug": slug})
        row = conn.execute(text(
            "UPDATE ops_jobs SET state=:cancelled, error_text=:error, finished_at=now(),"
            " quiesce_driver_id=NULL, quiesce_driver_lease_expires_at=NULL"
            " WHERE id=:id AND state=:quiescing"
            " RETURNING quiesce_json, quiesce_deadline_at, now() AS db_now"
        ), {"cancelled": JOB_CANCELLED, "error": error, "id": job_id,
            "quiescing": JOB_QUIESCING}).mappings().first()
        if row is None:
            state = conn.execute(text("SELECT state FROM ops_jobs WHERE id=:id"), {"id": job_id}).scalar()
            return ("already" if state == JOB_CANCELLED else "not_cancellable"), state
        receipt = json.loads(row["quiesce_json"]) if row["quiesce_json"] else {"generations": []}
        receipt["outcome"] = "cancelled"
        receipt["cancelled_by"] = claimed
        set_phase(receipt, "cancelled", at=row["db_now"], job_id=job_id, slug=slug,
                  deadline=row["quiesce_deadline_at"], detail=f"claimed actor: {actor}")
        conn.execute(text("UPDATE ops_jobs SET quiesce_json=:q WHERE id=:id"),
                     {"q": json.dumps(receipt), "id": job_id})
        _finish_unsubmitted_sequence(conn, job_id, error)
        release_job_gates(conn, job_id)
        append_job_transition_by_id(events, conn, job_id)
    return "cancelled", JOB_CANCELLED


def _finish_unsubmitted_sequence(conn, job_id, reason):
    """The whole-window hold refused before dispatch: every step was skipped."""
    from .sequence import interrupted, read_ledger

    raw = conn.execute(text("SELECT sequence_json FROM ops_jobs WHERE id=:id"), {"id": job_id}).scalar()
    if raw:
        ledger = interrupted(read_ledger(json.loads(raw)), reason, unknown=False)
        conn.execute(text("UPDATE ops_jobs SET sequence_json=:ledger WHERE id=:id"),
                     {"ledger": json.dumps(ledger), "id": job_id})


def _status_row(status: Any, escalation: Any = None, abort: Any = None) -> dict[str, Any]:
    row = {"turn_id": status.turn_id, "drained": bool(status.drained), "reason": status.reason}
    if escalation is not None:
        # TASK-1748: the one interrupt of a control stuck behind a running tool.
        row["escalated_at"] = escalation["created_at"]
        row["escalation"] = escalation["outcome"]
    if abort is not None:
        # TASK-3045: the one system Stop of a holdout that never drained.
        row["aborted_at"] = abort["created_at"]
        row["abort"] = abort["outcome"]
    return row


def _escalations(conn, gate_id: int, kind: str | None = None) -> dict[int, Any]:
    """The gate's quiesce escalation (or ``kind``) records (shared ``gate_escalations``), by member id."""
    from ..delivery.gate_steer_escalation import KIND_QUIESCE_ESCALATE, gate_escalations

    want = kind or KIND_QUIESCE_ESCALATE
    return {int(row["subject"]): row for row in gate_escalations(conn, gate_id)
            if row["kind"] == want}


class QuiesceDriver:
    def __init__(self, engine, *, driver_id: str | None = None, gates: TurnGates | None = None,
                 lease_seconds: float = LEASE_SECONDS, gate_ttl_seconds: float = GATE_TTL_SECONDS,
                 margin_seconds: float = MARGIN_SECONDS):
        if engine is None or engine.dialect.name != "postgresql":
            raise QuiesceUnavailable("quiesce requires PostgreSQL")
        self.engine = engine
        self.events = SystemEventEmitter(engine)
        self.driver_id = driver_id or uuid.uuid4().hex
        self.gates = gates or TurnGates()
        self.lease_seconds = lease_seconds
        self.gate_ttl_seconds = gate_ttl_seconds
        self.margin_seconds = margin_seconds

    # -- one step ---------------------------------------------------------

    def step(self, job_id: str) -> StepResult:
        with self.engine.begin() as conn:
            initial = conn.execute(text(
                "SELECT operation_slug, invocation_snapshot_json FROM ops_jobs WHERE id=:id"
            ), {"id": job_id}).first()
            if initial is None:
                return StepResult("missing")
            snapshot = json.loads(initial.invocation_snapshot_json)
            operations = lock_snapshot_operations(conn, snapshot, operation_slug=initial.operation_slug)
            job = self._claim(conn, job_id)
            if job is None:
                return StepResult("not_owner")  # wrote nothing
            snapshot = json.loads(job["invocation_snapshot_json"])
            if reason := snapshot_changed_reason(snapshot, operations):
                return self._fail(conn, job, reason)
            if job["quiesce_gate_id"] is None:
                return self._open(conn, job, snapshot)
            return self._hold(conn, job, snapshot)

    def _claim(self, conn, job_id: str):
        # Acquire the job lock before evaluating any lease timestamp: an UPDATE's
        # target expression can otherwise be evaluated before its row-lock wait.
        conn.execute(text("SELECT id FROM ops_jobs WHERE id=:id FOR UPDATE"), {"id": job_id})
        return conn.execute(text(
            "UPDATE ops_jobs SET quiesce_driver_id=:me,"
            " quiesce_driver_lease_expires_at=clock_timestamp() + (:lease * interval '1 second'),"
            " last_reconcile_at=clock_timestamp()"
            " WHERE id=:id AND state=:quiescing AND (quiesce_driver_id IS NULL"
            "   OR quiesce_driver_id=:me OR quiesce_driver_lease_expires_at <= clock_timestamp())"
            " RETURNING id, operation_slug, invocation_snapshot_json, quiesce_gate_id,"
            "   quiesce_json, error_text, submitted_at, quiesce_deadline_at, clock_timestamp() AS db_now,"
            "   clock_timestamp() >= quiesce_deadline_at AS past_deadline"
        ), {"me": self.driver_id, "lease": float(self.lease_seconds), "id": job_id,
            "quiescing": JOB_QUIESCING}).mappings().first()

    @staticmethod
    def _observe(conn, job):
        """Refresh decision/receipt time after waits, without moving a fixed deadline."""
        at = conn.execute(text("SELECT clock_timestamp()")).scalar_one()
        deadline = job["quiesce_deadline_at"]
        return {**job, "db_now": at, "past_deadline": deadline is not None and at >= deadline}

    def _spec(self, job, snapshot) -> GateSpec:
        scope = GateScope.from_json(snapshot["quiesce"]["scope"])
        return GateSpec("job", job["id"], "hold", scope, self.gate_ttl_seconds,
                        reason=f"ops job {job['id']} ({job['operation_slug']}) is quiescing")

    def _receipt(self, job) -> dict[str, Any]:
        return json.loads(job["quiesce_json"]) if job["quiesce_json"] else {"generations": []}

    @staticmethod
    def _phase(job, receipt: dict[str, Any], name: str, *, deadline: Any = None,
               detail: str | None = None) -> None:
        set_phase(receipt, name, at=job["db_now"], job_id=job["id"], slug=job["operation_slug"],
                  deadline=deadline if deadline is not None else job["quiesce_deadline_at"],
                  detail=detail)

    def _write(self, conn, job_id: str, values: dict[str, Any], *, deadline_from: int | None = None):
        sets = [f"{key}=:{key}" for key in values]
        if deadline_from is not None:
            sets.append("quiesce_deadline_at=COALESCE(quiesce_deadline_at,"
                        " clock_timestamp() + (:timeout * interval '1 second'))")
        result = conn.execute(text(f"UPDATE ops_jobs SET {', '.join(sets)} WHERE id=:id"),
                              {**values, "id": job_id, "timeout": deadline_from})
        if result.rowcount == 1 and "state" in values:
            if values["state"] in (JOB_FAILED, JOB_CANCELLED):
                _finish_unsubmitted_sequence(conn, job_id, values.get("error_text") or values["state"])
            append_job_transition_by_id(self.events, conn, job_id)

    @staticmethod
    def _open_expired(conn, job, snapshot) -> bool:
        """A job that has not opened its hold within ``quiesce_timeout_seconds``
        of submission fails: nothing else bounds a preflight that keeps failing
        or a slot that never frees, and its caller waits for the receipt."""
        return bool(conn.execute(text(
            "SELECT clock_timestamp() >= CAST(:submitted AS timestamptz) + (:timeout * interval '1 second')"
        ), {"submitted": open_budget_start(job["submitted_at"], json.loads(job["quiesce_json"] or "{}")),
            "timeout": float(snapshot["quiesce"]["timeout_seconds"])}).scalar())

    def _fail_unopened(self, conn, job, note: str | None, *, receipt=None) -> StepResult:
        detail = f"; last: {note}" if note else ""
        return self._fail(conn, job, "quiesce_timeout: the hold did not open within quiesce_timeout_seconds"
                                     f" of submission; no action submitted{detail}", receipt=receipt)

    def note_unopened(self, job_id: str, error: str) -> StepResult:
        """Record why a not-yet-opened job cannot open (a preflight failure),
        failing it once its open deadline has passed."""
        with self.engine.begin() as conn:
            job = self._claim(conn, job_id)
            if job is None:
                return StepResult("not_owner")
            if job["quiesce_gate_id"] is not None:
                return StepResult("opened")
            if self._open_expired(conn, job, json.loads(job["invocation_snapshot_json"])):
                return self._fail_unopened(conn, job, error)
            receipt = self._receipt(job)
            self._phase(job, receipt, "preflight_blocked")
            self._write(conn, job["id"], {"error_text": error, "quiesce_json": json.dumps(receipt)})
            return StepResult("preflight_blocked")

    def wait_for_call(self, job_id: str, *, note: str, limit_seconds: float, gave_up: str) -> StepResult:
        """Hold no bot while a call is live: keep the hold unopened, or release
        one whose turns are still ending (it opens again after the call). Fail
        once calls have kept the job waiting ``limit_seconds`` in total."""
        with self.engine.begin() as conn:
            job = self._claim(conn, job_id)
            if job is None:
                return StepResult("not_owner")
            receipt, now = self._receipt(job), job["db_now"]
            waited = 0.0
            if wait := receipt.get("call_wait"):
                waited = wait["seconds"]
                if receipt["phase"]["name"] == "waiting_call":  # The same call as on the last pass.
                    waited += (now - datetime.fromisoformat(wait["until"])).total_seconds()
            receipt["call_wait"] = {"seconds": waited, "until": _utc_iso(now)}
            if waited >= limit_seconds:
                return self._fail(conn, job, gave_up, receipt=receipt)
            if job["quiesce_gate_id"] is not None:
                release_job_gates(conn, job["id"])
                receipt["roster"] = []
            self._phase(job, receipt, "waiting_call")
            self._write(conn, job["id"], {"error_text": note, "quiesce_json": json.dumps(receipt),
                                          "quiesce_gate_id": None, "quiesce_deadline_at": None})
            return StepResult("waiting_call")

    def refuse_unopened(self, job_id: str, error: str) -> StepResult:
        """Fail a not-yet-opened job at once: its pinned worker provably cannot
        run fenced (TASK-1169 S3), so waiting out its open deadline helps nobody."""
        with self.engine.begin() as conn:
            job = self._claim(conn, job_id)
            if job is None:
                return StepResult("not_owner")
            if job["quiesce_gate_id"] is not None:
                return StepResult("opened")
            return self._fail(conn, job, error)

    def _open(self, conn, job, snapshot) -> StepResult:
        if self._open_expired(conn, job, snapshot):
            return self._fail_unopened(conn, job, job["error_text"])
        holders = slot_holders(conn, job["operation_slug"], exclude_job_id=job["id"])
        if (sequence_conflict(conn, snapshot, operation_slug=job["operation_slug"], exclude_job_id=job["id"])
                or slot_cap_reached(holders, snapshot["execution"].get("max_concurrent"))):
            receipt = self._receipt(job)
            self._phase(job, receipt, "waiting_slot")
            self._write(conn, job["id"], {"error_text": "waiting for a concurrency slot before quiescing",
                                          "quiesce_json": json.dumps(receipt)})
            return StepResult("waiting_slot")
        receipt = self._receipt(job)
        # An earlier hold was released for a call: a turn it saw end without a
        # confirmed exit may still run, so carry it over.
        predecessor = receipt["generations"][-1] if receipt["generations"] else None
        activated = self.gates.activate(conn, self._spec(job, snapshot), predecessor)
        job = self._observe(conn, job)
        receipt["generations"].append(activated.gate.id)
        receipt["roster"] = [{"turn_id": m.turn_id, "drained": None, "reason": None}
                             for m in activated.members]
        receipt["observed_at"] = _utc_iso(job["db_now"])
        # Activation can itself wait for targets/turns. Never restart the
        # unopened budget after that wait; a newly inserted gate is released
        # by failure in this same transaction, never exposed as a live hold.
        if self._open_expired(conn, job, snapshot):
            return self._fail_unopened(conn, job, job["error_text"], receipt=receipt)
        timeout = int(snapshot["quiesce"]["timeout_seconds"])
        self._phase(job, receipt, "draining", deadline=job["db_now"] + timedelta(seconds=timeout))
        self._write(conn, job["id"], {"quiesce_gate_id": activated.gate.id, "error_text": None,
                                      "quiesce_json": json.dumps(receipt)},
                    deadline_from=timeout)
        return StepResult("opened")

    def _hold(self, conn, job, snapshot) -> StepResult:
        gate_id = job["quiesce_gate_id"]
        receipt = self._receipt(job)
        # As with the job claim, decide liveness only after any row-lock wait.
        conn.execute(text("SELECT id FROM system_gates WHERE id=:id FOR UPDATE"), {"id": gate_id})
        if not extend_gate(conn, gate_id, owner_id=job["id"], ttl_seconds=self.gate_ttl_seconds, fresh=True):
            job = self._observe(conn, job)
            if job["past_deadline"]:
                return self._fail(conn, job, "quiesce_lost: the hold lapsed and the deadline has passed")
            activated = self.gates.activate(conn, self._spec(job, snapshot), gate_id)
            gate_id = activated.gate.id
            receipt["generations"].append(gate_id)
            self._write(conn, job["id"], {"quiesce_gate_id": gate_id, "quiesce_json": json.dumps(receipt)})
        statuses = list(self.gates.drain_status(conn, gate_id))
        escalations = _escalations(conn, gate_id)
        from ..delivery.gate_steer_escalation import KIND_QUIESCE_ABORT

        aborts = _escalations(conn, gate_id, KIND_QUIESCE_ABORT)
        job = self._observe(conn, job)
        receipt["roster"] = [_status_row(s, escalations.get(s.member_id), aborts.get(s.member_id))
                             for s in statuses]
        receipt["observed_at"] = _utc_iso(job["db_now"])
        if all(s.drained for s in statuses):
            return self._dispatch(conn, job, snapshot, gate_id, receipt)
        if job["past_deadline"]:
            return self._fail(conn, job, "quiesce_timeout: held turns did not drain before the deadline",
                              receipt=receipt)
        self._phase(job, receipt, "draining")
        self._write(conn, job["id"], {"quiesce_json": json.dumps(receipt)})
        return StepResult("holding")

    def _dispatch(self, conn, job, snapshot, gate_id: int, receipt) -> StepResult:
        # The same catalog/conflict fence as a normal claim, inside the fenced
        # dispatch transaction. step() already holds these sorted operation
        # locks before the job/gate locks, including throughout drain checks.
        operations = lock_snapshot_operations(conn, snapshot, operation_slug=job["operation_slug"])
        if reason := snapshot_changed_reason(snapshot, operations):
            return self._fail(conn, job, reason, receipt=receipt)
        if sequence_conflict(conn, snapshot, operation_slug=job["operation_slug"], exclude_job_id=job["id"]):
            job = self._observe(conn, job)
            if job["past_deadline"]:
                return self._fail(conn, job, "quiesce_timeout: waiting for an operation sequence slot",
                                  receipt=receipt)
            self._phase(job, receipt, "waiting_slot")
            self._write(conn, job["id"], {"error_text": "waiting for an operation sequence slot",
                                          "quiesce_json": json.dumps(receipt)})
            return StepResult("waiting_slot")
        execution = snapshot["execution"]
        timeout = int(execution["timeout_seconds"])
        cover = int(execution["start_delay_seconds"]) + timeout + 2 * self.margin_seconds
        row = conn.execute(text(
            "UPDATE system_gates SET expires_at=GREATEST(expires_at,"
            " clock_timestamp() + (:cover * interval '1 second'))"
            " WHERE id=:id AND owner_id=:owner AND released_at IS NULL"
            "   AND expires_at > clock_timestamp() + (:margin * interval '1 second')"
            " RETURNING expires_at - ((:timeout + :margin) * interval '1 second') AS start_not_after"
        ), {"cover": float(cover), "id": gate_id, "owner": job["id"],
            "margin": float(self.margin_seconds), "timeout": float(timeout)}).first()
        job = self._observe(conn, job)
        if row is None:
            # Renewal/drain observation is not proof of current liveness: a
            # lapse or lost margin also refuses dispatch. Rebuild next step.
            self._phase(job, receipt, "dispatch_pending")
            self._write(conn, job["id"], {"quiesce_json": json.dumps(receipt)})
            return StepResult("cas_retry")
        fence = {"generation": gate_id, "start_not_after": row[0].isoformat()}
        receipt["outcome"] = "drained"
        self._phase(job, receipt, "dispatched")
        self._write(conn, job["id"], {
            "state": JOB_DISPATCHING, "host_unit_name": f"llm-bawt-ops-{job['id']}",
            "quiesce_fence_json": json.dumps(fence, sort_keys=True),
            "quiesce_json": json.dumps(receipt), "error_text": None,
        })
        conn.execute(text("UPDATE ops_jobs SET dispatched_at=clock_timestamp() WHERE id=:id"), {"id": job["id"]})
        return StepResult("dispatched", dispatch=True)

    def _fail(self, conn, job, error: str, *, receipt=None) -> StepResult:
        job = self._observe(conn, job)
        receipt = receipt or self._receipt(job)
        receipt["outcome"] = error.split(":", 1)[0] if ":" in error else "failed"
        self._phase(job, receipt, "failed", detail=receipt["outcome"])
        self._write(conn, job["id"], {"state": JOB_FAILED, "error_text": error,
                                      "quiesce_json": json.dumps(receipt)})
        conn.execute(text("UPDATE ops_jobs SET finished_at=clock_timestamp() WHERE id=:id"), {"id": job["id"]})
        release_job_gates(conn, job["id"])
        return StepResult("failed")

    # -- reconciler sweep -------------------------------------------------

    def release_terminal(self) -> list[str]:
        """Release every unreleased gate owned by a terminal job."""
        with self.engine.begin() as conn:
            owners = [row[0] for row in conn.execute(text(
                "SELECT DISTINCT g.owner_id FROM system_gates g JOIN ops_jobs j ON j.id=g.owner_id"
                " WHERE g.owner_kind='job' AND g.released_at IS NULL AND j.state = ANY(:terminal)"
                " ORDER BY g.owner_id"
            ), {"terminal": list(JOB_TERMINAL_STATES)}).all()]
            for owner in owners:
                release_job_gates(conn, owner)
        return owners


def build_quiesce_driver(engine, *, factory: Callable[..., QuiesceDriver] = QuiesceDriver):
    """The reconciler's driver, or ``None`` off PostgreSQL (quiesce jobs then
    stay visibly QUIESCING until a PostgreSQL-backed reconciler runs)."""
    try:
        return factory(engine)
    except QuiesceUnavailable:
        logger.warning("quiesce driver unavailable: the ops store is not PostgreSQL")
        return None


__all__ = [
    "ACK_FINISHED", "ACK_STATUSES", "AckNoteRequired", "GATE_TTL_SECONDS", "LEASE_SECONDS", "MARGIN_SECONDS", "QuiesceDriver",
    "QuiesceUnavailable", "StepResult", "TurnGates", "build_quiesce_driver",
    "caller_instruction", "cancel_pending_controls", "cancel_quiesce_job", "record_ack",
    "release_job_gates", "scope_covers_bot", "set_phase",
]
