"""The database reads behind the chain check (TASK-2700).

One :func:`gather` per pass reads everything at once: which bots are still
busy, and which cards have something working on them. An open turn counts
only if it started within :data:`OPEN_TURN_HOURS`, so an orphaned turn row
the reaper has not settled yet cannot hide a broken chain forever.
"""
from __future__ import annotations

from sqlalchemy import text

from ..ops.models import JOB_OPEN_STATES
from ..turn_task import resolve_turn_tasks
from .rules import Evidence
from ..statuses import DELIVERY_PENDING

OPEN_TURN_HOURS = 6
#: Message kinds of the chain check's own notices.
OWNER_KIND = "TASK_CHAIN_BREAK"
ESCALATION_KIND = "TASK_CHAIN_ESCALATION"
EVENT_KIND = "TASK_CHAIN_EVENT"
#: Finished work, to the card's coordinator, or to the bot a person asked when there is none.
REVIEW_KIND = "TASK_REVIEW"
RESULT_KIND = "TASK_HANDOFF_RESULT"
CHAIN_KINDS = (OWNER_KIND, ESCALATION_KIND, EVENT_KIND)
#: ``prompt_occurrences`` states of a wake-up that is firing now.
FIRING_OCCURRENCE = ("pending", "queued", "running")

_OPEN_TURNS = text("""
    SELECT id, bot_id FROM turn_logs
    WHERE ended_at IS NULL AND created_at > now() - make_interval(hours => :hours)
""")

# A delivery stays DISPATCHING until the dispatcher settles it after its turn
# ends, so one whose turn already ended is not pending work: it is the very
# turn whose end is being checked. A restart retry also counts for the cards of
# the messages it carries: their own rows are FAILED (TASK-4706).
_PENDING_DELIVERIES = text("""
    SELECT d.target_bot_id, m.task_id, m.message_kind FROM inter_bot_deliveries d
    JOIN LATERAL (
        SELECT d.task_id, d.message_kind
        UNION ALL
        SELECT k.task_id, k.message_kind FROM inter_bot_deliveries k
        WHERE k.id IN (SELECT jsonb_array_elements_text(d.metadata_json->'batch_carried_ids')
                       WHERE jsonb_typeof(d.metadata_json->'batch_carried_ids')='array')
          AND k.metadata_json->>'batch_carried_by'=d.id) m ON true
    WHERE d.status = ANY(:pending)
      AND NOT (d.status = 'DISPATCHING' AND EXISTS (
          SELECT 1 FROM turn_logs t
          WHERE t.id IN (d.target_turn_id, 'turn-' || d.id) AND t.ended_at IS NOT NULL))
""")

_ACTIVE_JOBS = text("""
    SELECT id, operation_slug, caller_bot_id, caller_turn_id FROM ops_jobs
    WHERE state = ANY(:open)
""")

_WAKEUPS = text("""
    SELECT ps.task_id, j.bot_id, j.next_run_at FROM prompt_schedules ps
    JOIN scheduled_jobs j ON j.id = ps.job_id
    WHERE ps.task_id IS NOT NULL
      AND ((ps.lifecycle = 'active' AND j.enabled)
           OR EXISTS (SELECT 1 FROM prompt_occurrences o
                      WHERE o.job_id = ps.job_id AND o.state = ANY(:firing)))
""")

# A gated tool call waiting on an approver: the approver's answer is the
# card's next event. When it resolves, the checker re-checks the requester.
_PENDING_APPROVALS = text("""
    SELECT id, bot_id, turn_id, tool_name FROM tool_approval_requests
    WHERE status = 'pending'
""")

# TASK-2719: an ops catalog edit batch waiting on a person. Its decision wakes
# the proposer on the proposing turn's card. A database without the table
# (or the column, before the ops bootstrap adds it) has none pending.
_PENDING_CATALOG = text("""
    SELECT DISTINCT batch_id, proposed_by, proposer_turn_id FROM ops_catalog_proposals
    WHERE status = 'pending' AND proposer_turn_id IS NOT NULL
""")


def _when(value) -> str:
    return value.strftime("%Y-%m-%d %H:%M UTC") if value is not None else "now"


def gather(conn) -> Evidence:
    """Every bot still busy and every card with a next event, as of now."""
    evidence = Evidence()
    open_turns = conn.execute(_OPEN_TURNS, {"hours": OPEN_TURN_HOURS}).mappings().all()
    for row in open_turns:
        evidence.add_busy(row["bot_id"], "a turn is running")
    for turn in resolve_turn_tasks(conn, turn_ids=[row["id"] for row in open_turns]) if open_turns else []:
        evidence.add_running(turn.task_ref, f"{turn.bot_id} has a turn running on it")

    for row in conn.execute(_PENDING_DELIVERIES, {"pending": list(DELIVERY_PENDING)}).mappings():
        evidence.add_busy(row["target_bot_id"], "a delivery to it is queued or running")
        if row["message_kind"] in CHAIN_KINDS:
            # The chain check's own notice is not the card's next event: the
            # card is judged again when the turn it starts ends.
            evidence.add_running(row["task_id"], f"a chain notice to {row['target_bot_id']} is pending")
        else:
            evidence.add_card(row["task_id"], f"a delivery to {row['target_bot_id']} is queued or running")

    jobs = conn.execute(_ACTIVE_JOBS, {"open": list(JOB_OPEN_STATES)}).mappings().all()
    for row in jobs:
        evidence.add_busy(row["caller_bot_id"], f"its ops job {row['operation_slug']} is running")
    caller_turns = {row["caller_turn_id"]: row for row in jobs if row["caller_turn_id"]}
    for turn in resolve_turn_tasks(conn, turn_ids=list(caller_turns)) if caller_turns else []:
        evidence.add_card(turn.task_ref, f"ops job {caller_turns[turn.turn_id]['operation_slug']} is running")

    for row in conn.execute(_WAKEUPS, {"firing": list(FIRING_OCCURRENCE)}).mappings():
        evidence.add_card(row["task_id"], f"a wake-up for {row['bot_id']} at {_when(row['next_run_at'])}")

    approvals = {row["turn_id"]: row for row in conn.execute(_PENDING_APPROVALS).mappings().all()}
    for turn in resolve_turn_tasks(conn, turn_ids=list(approvals)) if approvals else []:
        row = approvals[turn.turn_id]
        evidence.add_card(turn.task_ref, f"{row['bot_id']}'s {row['tool_name']} call is waiting on approval")

    batches = {row["proposer_turn_id"]: row for row in conn.execute(_PENDING_CATALOG).mappings()}
    for turn in resolve_turn_tasks(conn, turn_ids=list(batches)) if batches else []:
        row = batches[turn.turn_id]
        evidence.add_card(turn.task_ref, f"{row['proposed_by']}'s ops catalog edit {row['batch_id'][:8]}"
                                         " is waiting on a person's decision")
    return evidence


__all__ = ["CHAIN_KINDS", "ESCALATION_KIND", "EVENT_KIND", "FIRING_OCCURRENCE", "OPEN_TURN_HOURS",
           "OWNER_KIND", "RESULT_KIND", "REVIEW_KIND", "gather"]
