"""Resume the bots a quiesce job held once it ends (TASK-1798).

A quiesce job ends the running turns in its scope before it runs
(:mod:`.quiesce`). Nothing started them again: a bot whose turn was cut sat
idle until someone wrote to it. This sender closes that loop, from the app
process beside :class:`.receipt_callback.QuiesceReceiptSender`:

* Every bot with a member row in any of the job's gate generations gets one
  ``OPS_RESUME`` note, into its running turn or as a new one when idle,
  carrying its own ``ops_quiesce_ack`` note, once the job is terminal and its
  target is up: the job succeeded, or it never ran
  (``dispatched_at`` unset: a quiesce timeout or a cancel left the service
  untouched). Bots that were idle have no member row and get nothing, and a
  bot whose latest ack is ``finished`` (TASK-2121: nothing left to resume, its
  note names what wakes it next) is not resumed either.
* A job that ran and did not succeed may have left its target down, so its
  held bots are not resumed. Each coordinator bot (a non-private bot holding a
  role with the ``ops_resume_coordinator_capability`` setting's capability)
  gets one ``OPS_RESUME_BLOCKED`` notice naming them instead.
* The job's own caller is skipped when it already gets the terminal receipt
  (a receipt callback, or an approval continuation).

Exactly once: each delivery's idempotency key is ``ops-resume:<job>:<bot>``
(``ops-resume-blocked:`` for coordinators), and ``ops_resume_notices`` records
each send plus a ``done`` row per job, so a crash mid-job re-reads the same
deliveries rather than sending more. Only jobs that finished within
:data:`RECENT_SECONDS` are considered, and never bots
for old jobs: only jobs that finished after its first run (the ``EPOCH`` row)
count, and a held bot is one whose turn the job actually stopped. Framing text is registry-owned (:mod:`.quiesce_prompts`).
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from sqlalchemy import text

from ..approvals.models import (
    CONT_DELIVERED, CONT_DISPATCHING, CONT_FAILED, CONT_PENDING, CONT_SUPPRESSED,
)
from ..bot_identities import SYSTEM_BOT_ID
from ..bot_tags.grants import capability_holders
from ..delivery.notice import send_system_notice, with_facts
from ..prompts.text import prompt_text
from .models import JOB_SUCCEEDED, JOB_TERMINAL_STATES
from .quiesce import ACK_FINISHED
from .quiesce_prompts import RESUME_BLOCKED_KEY, RESUME_KEY

logger = logging.getLogger(__name__)

COORDINATOR_CAPABILITY_SETTING = "ops_resume_coordinator_capability"
RECENT_SECONDS = 6 * 3600
NOTE_LIMIT = 2000
DONE_BOT = "*"
# ops_resume_notices (EPOCH, EPOCH, done): when this sender first ran. Jobs that
# finished before it are never resumed, so deploying it resends nothing.
EPOCH = "*"

_DUE = """
    SELECT j.id FROM ops_jobs j
    WHERE j.state = ANY(:terminal) AND j.finished_at > now() - make_interval(secs => :recent)
      AND j.finished_at > (SELECT e.created_at FROM ops_resume_notices e
                           WHERE e.job_id = :epoch AND e.bot_id = :epoch AND e.kind = 'done')
      AND EXISTS (SELECT 1 FROM system_gates g JOIN gate_members m ON m.gate_id = g.id
                  WHERE g.owner_kind = 'job' AND g.owner_id = j.id)
      AND NOT EXISTS (SELECT 1 FROM ops_resume_notices n
                      WHERE n.job_id = j.id AND n.kind = 'done')
    ORDER BY j.finished_at, j.id LIMIT :limit
"""

# Held means the job actually stopped that turn: its control ask was sent
# (steering/cancelled), the bot acked "stopping", or the holdout abort
# stopped it (TASK-3045). A turn that ended on its
# own (not_needed), the job caller's own turn (self) and an unstarted turn the
# hold requeued (revoked_unstarted: it gets its work back) are not held.
_HELD_MEMBER = """m.disposition <> 'revoked_unstarted' AND m.control_state <> 'self'
      AND (m.control_state IN ('steering', 'cancelled') OR m.ack_status = 'stopping'
           OR EXISTS (SELECT 1 FROM gate_escalations e WHERE e.gate_id = m.gate_id
                      AND e.kind = 'quiesce_abort' AND e.subject = CAST(m.id AS TEXT)
                      AND e.outcome LIKE 'aborted%'))"""

# One row per held bot: its latest ack across every generation of the job.
_HELD = f"""
    SELECT DISTINCT ON (m.bot_id) m.bot_id, m.ack_status, m.ack_note, t.user_id,
           (SELECT e.outcome FROM gate_escalations e WHERE e.gate_id = m.gate_id
              AND e.kind = 'quiesce_abort' AND e.subject = CAST(m.id AS TEXT)
              AND e.outcome LIKE 'aborted%' LIMIT 1) AS abort_outcome
    FROM system_gates g JOIN gate_members m ON m.gate_id = g.id
    LEFT JOIN turn_logs t ON t.id = m.turn_id
    WHERE g.owner_kind = 'job' AND g.owner_id = :job
      AND {_HELD_MEMBER}
    ORDER BY m.bot_id, m.acked_at DESC NULLS LAST, m.id DESC
"""

_TERMINAL_SQL = ", ".join(f"'{state}'" for state in sorted(JOB_TERMINAL_STATES))
# The same caller ``_receipt_bot`` skips, in SQL, and how its approval's result
# reached it: in that approval's own finished turn, or by a steer it started.
# "delivered" alone also covers a steer nobody saw land.
_RECEIPT_BOT = """CASE WHEN COALESCE(j.receipt_callback_json, '') <> ''
        THEN CAST(j.receipt_callback_json AS json)->>'bot_id'
        WHEN j.approval_request_id IS NOT NULL THEN j.caller_bot_id END"""
_APPROVAL_READ = f"""EXISTS (SELECT 1 FROM turn_logs at WHERE at.id = 'turn-' || a.continuation_id)
        OR EXISTS (SELECT 1 FROM inter_bot_deliveries s
                   JOIN delivery_events se ON se.delivery_id = s.id AND se.kind = 'STARTED'
                   WHERE s.author_entity_type = 'bot' AND s.author_entity_id = '{SYSTEM_BOT_ID}'
                     AND s.sender_bot_id = '{SYSTEM_BOT_ID}' AND s.target_bot_id = m.bot_id
                     AND s.idempotency_key = 'approval-cont-steer' || chr(58) || a.id)"""


def resume_of_turn(turn: str) -> str:
    """SQL: how the quiesce that held turn ``turn`` (a SQL expression) left its bot.

    One ``resume`` column, no row for a turn no quiesce job ever held:

    * ``waiting``: the job is still open, or what wakes the bot isn't read yet.
    * ``resumed``: the bot has its session back: it started on its resume note
      or, for the job's own caller, on the job's result. Or it had said nothing
      was left to resume.
    * ``none``: nothing brings this turn's work back.

    Being sent or accepted is not being read: an accepted note can still die in
    the queue. Until the job ends every member counts, because the marks that
    make a turn held are written just after the turn's own ending.
    """
    return f"""
        SELECT CASE
            WHEN j.state NOT IN ({_TERMINAL_SQL}) THEN 'waiting'
            WHEN ({_HELD_MEMBER}) IS NOT TRUE THEN 'none'
            WHEN m.ack_status='{ACK_FINISHED}' THEN 'resumed'
            WHEN (o.status='DELIVERED' AND o.delivery_mode <> 'steer') OR EXISTS (
                SELECT 1 FROM delivery_events oe WHERE oe.kind='STARTED'
                  AND oe.delivery_id=COALESCE(o.batch_head_id, o.id)) THEN 'resumed'
            WHEN o.status IN ('QUEUED','STEERING','DISPATCHING') THEN 'waiting'
            WHEN o.status IN ('FAILED','CANCELLED') THEN 'none'
            WHEN a.continuation_state IN ('{CONT_PENDING}','{CONT_DISPATCHING}') THEN 'waiting'
            WHEN a.continuation_state='{CONT_DELIVERED}' AND ({_APPROVAL_READ}) THEN 'resumed'
            WHEN a.continuation_state IN ('{CONT_DELIVERED}','{CONT_FAILED}','{CONT_SUPPRESSED}') THEN 'none'
            WHEN dn.job_id IS NOT NULL AND o.id IS NULL
                 AND m.bot_id IS DISTINCT FROM ({_RECEIPT_BOT}) THEN 'none'
            WHEN j.finished_at > now() - make_interval(secs => {RECENT_SECONDS}) THEN 'waiting'
            ELSE 'none' END AS resume
        FROM gate_members m
        JOIN system_gates g ON g.id=m.gate_id AND g.owner_kind='job'
        JOIN ops_jobs j ON j.id=g.owner_id
        LEFT JOIN ops_resume_notices n ON n.job_id=j.id AND n.bot_id=m.bot_id AND n.kind='resume'
        LEFT JOIN inter_bot_deliveries o ON o.id=COALESCE(n.delivery_id,
            CASE WHEN m.bot_id=({_RECEIPT_BOT}) THEN j.receipt_callback_delivery_id END)
        LEFT JOIN tool_approval_requests a ON a.id=j.approval_request_id AND m.bot_id=j.caller_bot_id
            AND COALESCE(j.receipt_callback_json, '')=''
        LEFT JOIN ops_resume_notices dn ON dn.job_id=j.id AND dn.bot_id='{DONE_BOT}' AND dn.kind='done'
        WHERE m.turn_id={turn}
        ORDER BY m.id DESC LIMIT 1"""


def resumable(job) -> bool:
    """Whether ``job`` left its target up: it succeeded, or it never ran."""
    return job.state == JOB_SUCCEEDED or getattr(job, "dispatched_at", None) is None


class QuiesceResumeSender:
    """Deliver due resume notices; one job's failure never stops the rest."""

    def __init__(self, ops, deliveries, *, coordinator_capability: Callable[[], str | None],
                 on_enqueued=None):
        self.ops = ops
        self.deliveries = deliveries
        # Read live each job, so a settings edit applies without a restart.
        self.coordinator_capability = coordinator_capability
        self.on_enqueued = on_enqueued

    @property
    def engine(self):
        return self.ops.store.engine

    def deliver_due(self, *, limit: int = 20) -> list[str]:
        self._mark(EPOCH, EPOCH, "done", None)  # first run only: ON CONFLICT keeps it
        with self.engine.connect() as conn:
            due = [row[0] for row in conn.execute(text(_DUE), {
                "terminal": list(JOB_TERMINAL_STATES), "recent": RECENT_SECONDS, "epoch": EPOCH,
                "limit": int(limit)}).all()]
        done = []
        for job_id in due:
            try:
                self.deliver(job_id)
                done.append(job_id)
            except Exception:
                logger.exception("ops resume failed for job %s; retrying next cycle", job_id)
        return done

    def deliver(self, job_id: str) -> list[str]:
        """Send ``job_id``'s notices and mark it done; the delivery ids sent."""
        job = self.ops.store.get_job(job_id)
        if job is None or job.state not in JOB_TERMINAL_STATES:
            return []
        with self.engine.connect() as conn:
            held = [dict(row) for row in conn.execute(text(_HELD), {"job": job_id}).mappings()]
        skip = self._receipt_bot(job)
        held = [member for member in held if member["bot_id"] != skip]
        if resumable(job):
            # TASK-2121: a bot whose latest ack is "finished" said nothing is
            # left to resume and named what wakes it next; don't wake it.
            # A failed job still names it to coordinators below.
            sent = [self._resume(job, member) for member in held
                    if member["ack_status"] != ACK_FINISHED]
            skipped = [m["bot_id"] for m in held if m["ack_status"] == ACK_FINISHED]
            if skipped:
                logger.info("ops job %s: no resume for finished bots %s", job_id, skipped)
        else:
            sent = self._escalate(job, held) if held else []
        self._mark(job_id, DONE_BOT, "done", None)
        return sent

    # -- targets ----------------------------------------------------------

    @staticmethod
    def _receipt_bot(job) -> str | None:
        """The caller that already gets this job's terminal receipt, if any."""
        if getattr(job, "receipt_callback_json", None):
            return json.loads(job.receipt_callback_json).get("bot_id")
        if getattr(job, "approval_request_id", None):
            return getattr(job, "caller_bot_id", None)
        return None

    def _coordinators(self) -> list[str]:
        capability = self.coordinator_capability()
        if not isinstance(capability, str) or not capability.strip():
            return []
        with self.engine.connect() as conn:
            return capability_holders(conn, capability)

    # -- sends ------------------------------------------------------------

    @staticmethod
    def _facts(job) -> dict[str, Any]:
        facts = {"job_id": job.id, "operation": job.operation_slug, "state": job.state}
        return {**facts, "error_text": job.error_text} if job.error_text else facts

    @staticmethod
    def _note(member: dict[str, Any]) -> dict[str, Any]:
        note = {"bot_id": member["bot_id"], "ack_status": member["ack_status"],
                "ack_note": (member["ack_note"] or None) and member["ack_note"][:NOTE_LIMIT]}
        if member.get("abort_outcome"):
            # TASK-3045: the system stopped this turn; say so in the resume facts.
            note["abort"] = member["abort_outcome"]
        return note

    def _resume(self, job, member: dict[str, Any]) -> str:
        bot_id = member["bot_id"]
        facts = {**self._facts(job), **self._note(member)}
        # TASK-4113: work the hold kept back can start the bot's turn before this
        # note exists. The note joins that turn, whatever its card; waiting for
        # its end would only start a turn with nothing left to do.
        record = self._send(job, bot_id, member.get("user_id"), RESUME_KEY, facts,
                            key=f"ops-resume:{job.id}:{bot_id}", kind="OPS_RESUME",
                            prefer_steer=True)
        self._mark(job.id, bot_id, "resume", record.id)
        return record.id

    def _escalate(self, job, held: list[dict[str, Any]]) -> list[str]:
        coordinators = self._coordinators()
        if not coordinators:
            logger.error("ops job %s ended %s after it ran; held bots %s were not resumed and"
                         " no coordinator is set (%s)", job.id, job.state,
                         [m["bot_id"] for m in held], COORDINATOR_CAPABILITY_SETTING)
            return []
        facts = {**self._facts(job), "held_bots": [self._note(m) for m in held]}
        sent = []
        for bot_id in coordinators:
            record = self._send(job, bot_id, None, RESUME_BLOCKED_KEY, facts,
                                key=f"ops-resume-blocked:{job.id}:{bot_id}",
                                kind="OPS_RESUME_BLOCKED")
            self._mark(job.id, bot_id, "escalation", record.id)
            sent.append(record.id)
        return sent

    def _send(self, job, bot_id: str, user_id: str | None, prompt_key: str,
              facts: dict[str, Any], *, key: str, kind: str, prefer_steer: bool = False):
        record, _ = send_system_notice(
            self.deliveries, bot_id, with_facts(prompt_text(prompt_key, bot_id), facts),
            key=key, kind=kind, user=user_id,
            metadata={"ops_job_id": job.id, "ops_resume": True}, prefer_steer=prefer_steer,
            announce=self.on_enqueued,
        )
        return record

    def _mark(self, job_id: str, bot_id: str, kind: str, delivery_id: str | None) -> None:
        with self.engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO ops_resume_notices (job_id, bot_id, kind, delivery_id)"
                " VALUES (:job, :bot, :kind, :delivery) ON CONFLICT DO NOTHING"
            ), {"job": job_id, "bot": bot_id, "kind": kind, "delivery": delivery_id})


__all__ = ["COORDINATOR_CAPABILITY_SETTING", "QuiesceResumeSender", "RECENT_SECONDS", "resumable",
           "resume_of_turn"]
