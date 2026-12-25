"""Escalate a quiesce control stuck behind a long-running tool (TASK-1748).

A quiesce control row steers its pinned run at ``priority=next``: it lands at
the next tool boundary. A run inside one long tool (a ten-minute ``gh run
watch``) has no boundary until the tool ends, so the hold waits on it. Once a
control row has been DELIVERED (queued on the pinned run) for
``ESCALATE_AFTER_SECONDS`` and the member has not drained, this pass asks the
bridge to escalate that queued command: interrupt the tool and run the request
now, inside the registry frame ``ops.quiesce_interrupt_frame``.

Rules:

* One attempt per member, stamped before the RPC and never retried: the
  bridge's own rule is that an unconfirmed escalation is never retried.
* Only a run whose pinned capabilities include ``escalate``.
* The bridge refuses (``escalation_other_queued``) when any other command is
  queued on the run, because the sweep would mark it started and the quiesce
  would then drop it. The member then waits for the job's existing deadline.
* Authority is the member's live link to its control row, the same link
  ``DeliveryControlGrant`` admits on; the row and pin are re-read under the
  bot's lock before the stamp.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping

from sqlalchemy import text as sa_text

from ..steer_capabilities import ESCALATE
from ..delivery.gate_steer_escalation import (
    KIND_QUIESCE_ABORT,
    KIND_QUIESCE_ESCALATE,
    record_gate_escalation,
    set_escalation_outcome,
)
from ..ops.quiesce import ABORT_MARKER
from ..delivery.system_gate_admission import LIVE_MEMBER_SQL, control_target
from ..delivery.turn_admission import lock_target

log = logging.getLogger(__name__)

# Long enough for any ordinary tool call to reach its boundary; short against
# the quiesce deadline (minutes), so a stuck run stops holding a restart.
ESCALATE_AFTER_SECONDS = 60

ESCALATED = "escalated"
REFUSED = "refused"
UNCERTAIN = "uncertain"

# A member ready to escalate: linked to its control row, that row queued on
# the run for the grace period, no attempt yet, and its turn still running.
_DUE_SQL = (
    "m.control_state = 'steering'"
    " AND NOT EXISTS (SELECT 1 FROM gate_escalations e WHERE e.gate_id = m.gate_id"
    "   AND e.kind = 'quiesce_escalate' AND e.subject = CAST(m.id AS TEXT))"
    " AND t.id IS NOT NULL AND t.ended_at IS NULL"
    " AND EXISTS (SELECT 1 FROM inter_bot_deliveries d"
    "   WHERE d.id = m.control_delivery_id AND d.lane = 'control' AND d.status = 'DELIVERED'"
    "     AND d.delivered_at <= clock_timestamp() - (:grace * interval '1 second'))"
)


@dataclass(frozen=True)
class EscalationAsk:
    member_id: int
    gate_id: int
    bot_id: str
    message_id: str
    session_key: str
    backend: str
    request_id: str


@dataclass
class EscalationPass:
    attempted: int = 0
    escalated: int = 0


class QuiesceEscalator:
    """Interrupts each stuck held run once, with the quiesce request."""

    BATCH = 16

    def __init__(self, store, *, grace_seconds: int = ESCALATE_AFTER_SECONDS):
        self.store = store
        self.engine = store.engine
        self.grace_seconds = grace_seconds

    def due(self) -> list[tuple[int, str]]:
        with self.engine.connect() as conn:
            rows = conn.execute(sa_text(
                LIVE_MEMBER_SQL.format(where=_DUE_SQL) + " ORDER BY m.id LIMIT :limit"
            ), {"grace": float(self.grace_seconds), "limit": self.BATCH}).mappings().all()
        return [(int(row["id"]), row["bot_id"]) for row in rows]

    def claim(self, member_id: int, bot_id: str) -> EscalationAsk | None:
        """Re-check one member under its bot's lock and stamp the one attempt."""
        with self.engine.begin() as conn:
            lock_target(conn, bot_id)
            row = conn.execute(sa_text(
                LIVE_MEMBER_SQL.format(where=f"m.id = :id AND m.bot_id = :bot AND {_DUE_SQL}")
                + " FOR UPDATE OF m SKIP LOCKED"
            ), {"id": member_id, "bot": bot_id, "grace": float(self.grace_seconds)}).mappings().first()
            if row is None:
                return None
            ask = self._ask(conn, row)
            if ask is None:
                return None
            if not self._stamp(conn, row):
                return None
            return ask

    def _ask(self, conn, row: Mapping[str, Any]) -> EscalationAsk | None:
        target = control_target(row)
        if target is None or not target.backend or not target.session_key:
            return None
        if ESCALATE not in target.steer_caps:
            self._stamp(conn, row, outcome=f"{REFUSED}:escalate_unsupported")
            return None
        control = conn.execute(sa_text(
            "SELECT d.user_message_id, d.metadata_json->'control'->'target_run'->>'agent_request_id' AS pinned"
            " FROM gate_members m JOIN inter_bot_deliveries d ON d.id = m.control_delivery_id"
            " WHERE m.id = :id"
        ), {"id": row["id"]}).mappings().first()
        if control is None or control["pinned"] != target.request_id or not control["user_message_id"]:
            return None
        return EscalationAsk(int(row["id"]), int(row["gate_id"]), row["bot_id"], str(control["user_message_id"]),
                             target.session_key, target.backend, target.request_id)

    # --- the record (one attempt, then its outcome) ------------------------

    # The shared gate_escalations row (TASK-1749): its insert is the one-shot
    # stamp, keyed by member id; the outcome is filled in after the RPC.
    @staticmethod
    def _stamp(conn, row: Mapping[str, Any], *, outcome: str = "attempting") -> bool:
        return record_gate_escalation(
            conn, gate_id=int(row["gate_id"]), bot_id=row["bot_id"], kind=KIND_QUIESCE_ESCALATE,
            subject=str(row["id"]), actor="system:quiesce", turn_id=row.get("turn_id"),
            outcome=outcome,
        )

    def record(self, ask: EscalationAsk, outcome: str) -> None:
        with self.engine.begin() as conn:
            set_escalation_outcome(conn, gate_id=ask.gate_id, kind=KIND_QUIESCE_ESCALATE,
                                   subject=str(ask.member_id), outcome=outcome[:500])

    # --- one pass ----------------------------------------------------------

    async def run_pass(self, subscriber) -> EscalationPass:
        import asyncio

        from ..ops.quiesce_prompts import render_quiesce_interrupt_frame

        result = EscalationPass()
        if subscriber is None:
            return result
        for member_id, bot_id in await asyncio.to_thread(self.due):
            ask = await asyncio.to_thread(self.claim, member_id, bot_id)
            if ask is None:
                continue
            result.attempted += 1
            outcome = await self._escalate(subscriber, ask, render_quiesce_interrupt_frame)
            result.escalated += outcome == ESCALATED
            log.info("quiesce escalation member=%s bot=%s %s", ask.member_id, ask.bot_id, outcome)
            await asyncio.to_thread(self.record, ask, outcome)
        return result

    @staticmethod
    async def _escalate(subscriber, ask: EscalationAsk, render_frame) -> str:
        import asyncio

        try:
            frame = await asyncio.to_thread(render_frame, ask.bot_id)
            reply = await subscriber.send_steer(
                session_key=ask.session_key, message="", message_id=ask.message_id,
                backend=ask.backend, target_request_id=ask.request_id,
                request_id=f"quiesce_escalate_{ask.member_id}",
                origin="system", escalate=True, interrupt_frame=frame,
            )
        except TimeoutError as exc:
            return f"{UNCERTAIN}:{exc or 'timeout'}"
        except Exception as exc:  # never fails the sweep; the deadline still applies
            return f"{UNCERTAIN}:{exc.__class__.__name__}:{exc}"
        if reply.get("ok"):
            return ESCALATED
        return f"{REFUSED}:{reply.get('error') or 'rejected'}"


# --- abort fallback (TASK-3045) -------------------------------------------
#
# A member that can't be steered (its backend has no ``next`` cap, so it is
# ``unsupported``), whose escalation was refused, or that simply ignored the
# ask, would otherwise hold the job until its quiesce deadline fails it. Once
# it has been enrolled for ``ABORT_AFTER_SECONDS`` with its turn still
# running and no ack, the run gets one system Stop (the same abort a user
# Stop uses), recorded as a ``quiesce_abort`` escalation, so the op goes
# ahead and the resume notice tells the bot its turn was stopped.

ABORT_AFTER_SECONDS = 180
ABORT_SOURCE = "quiesce_abort"
# TASK-3176: a member that acked "stopping" (or whose escalation the bridge
# refused) has said its turn should end; a subagent or background task can
# still hold the turn open for minutes. Past this grace it gets the same Stop,
# which tears down the CLI and its recorded descendants. "finished" is left
# alone: that turn ends on its own.
STOPPING_ABORT_AFTER_SECONDS = 20

_ABORT_DUE_SQL = (
    "m.control_state NOT IN ('self', 'not_needed', 'cancelled')"
    " AND m.disposition <> 'revoked_unstarted'"
    " AND ("
    "   (m.ack_status IS NULL"
    "    AND m.created_at <= clock_timestamp() - (:grace * interval '1 second'))"
    "   OR (m.ack_status = 'stopping'"
    "    AND m.acked_at <= clock_timestamp() - (:stop_grace * interval '1 second'))"
    "   OR (m.ack_status IS NULL AND EXISTS (SELECT 1 FROM gate_escalations r"
    "     WHERE r.gate_id = m.gate_id AND r.kind = 'quiesce_escalate'"
    "       AND r.subject = CAST(m.id AS TEXT) AND r.outcome LIKE 'refused%'"
    "       AND r.created_at <= clock_timestamp() - (:stop_grace * interval '1 second'))))"
    " AND (j.caller_turn_id IS NULL OR m.turn_id <> j.caller_turn_id)"
    " AND t.id IS NOT NULL AND t.ended_at IS NULL"
    " AND NOT EXISTS (SELECT 1 FROM gate_escalations e WHERE e.gate_id = m.gate_id"
    "   AND e.kind = 'quiesce_abort' AND e.subject = CAST(m.id AS TEXT))"
)


@dataclass(frozen=True)
class AbortAsk:
    member_id: int
    gate_id: int
    bot_id: str
    turn_id: str


class QuiesceHoldoutAborter:
    """Stops each quiesce holdout once, after the abort grace."""

    BATCH = 16

    def __init__(self, store, *, grace_seconds: int = ABORT_AFTER_SECONDS,
                 stopping_grace_seconds: int = STOPPING_ABORT_AFTER_SECONDS):
        self.store = store
        self.engine = store.engine
        self.grace_seconds = grace_seconds
        self.stopping_grace_seconds = stopping_grace_seconds

    def _graces(self) -> dict[str, float]:
        return {"grace": float(self.grace_seconds), "stop_grace": float(self.stopping_grace_seconds)}

    def due(self) -> list[tuple[int, str]]:
        with self.engine.connect() as conn:
            rows = conn.execute(sa_text(
                LIVE_MEMBER_SQL.format(where=_ABORT_DUE_SQL) + " ORDER BY m.id LIMIT :limit"
            ), {**self._graces(), "limit": self.BATCH}).mappings().all()
        return [(int(row["id"]), row["bot_id"]) for row in rows]

    def claim(self, member_id: int, bot_id: str) -> AbortAsk | None:
        """Re-check one member under its bot's lock and stamp the one abort."""
        with self.engine.begin() as conn:
            lock_target(conn, bot_id)
            row = conn.execute(sa_text(
                LIVE_MEMBER_SQL.format(where=f"m.id = :id AND m.bot_id = :bot AND {_ABORT_DUE_SQL}")
                + " FOR UPDATE OF m SKIP LOCKED"
            ), {"id": member_id, "bot": bot_id, **self._graces()}).mappings().first()
            if row is None or not record_gate_escalation(
                conn, gate_id=int(row["gate_id"]), bot_id=row["bot_id"], kind=KIND_QUIESCE_ABORT,
                subject=str(row["id"]), actor="system:quiesce", turn_id=row["turn_id"],
                outcome="attempting",
            ):
                return None
            # Same transaction as the stamp, on the member row itself: an ack
            # that waits on this row lock rechecks the marker and is refused,
            # and one that committed first made the row ineligible above.
            conn.execute(sa_text("UPDATE gate_members SET control_error = :marker WHERE id = :id"),
                         {"marker": ABORT_MARKER, "id": int(row["id"])})
            return AbortAsk(int(row["id"]), int(row["gate_id"]), row["bot_id"], row["turn_id"])

    def record(self, ask: AbortAsk, outcome: str) -> None:
        with self.engine.begin() as conn:
            set_escalation_outcome(conn, gate_id=ask.gate_id, kind=KIND_QUIESCE_ABORT,
                                   subject=str(ask.member_id), outcome=outcome[:500])

    async def run_pass(self, service, abort=None) -> int:
        import asyncio

        if abort is None:
            from .turn_abort import abort_turn as abort
        stopped = 0
        for member_id, bot_id in await asyncio.to_thread(self.due):
            ask = await asyncio.to_thread(self.claim, member_id, bot_id)
            if ask is None:
                continue
            try:
                turn = await asyncio.to_thread(service._turn_log_store.get_turn, ask.turn_id)
                outcome = (await abort(service, turn, source=ABORT_SOURCE, peer=None)
                           if turn is not None else "already_completed")
            except Exception as exc:  # never fails the sweep; the deadline still applies
                outcome = f"{UNCERTAIN}:{exc.__class__.__name__}:{exc}"
            stopped += outcome.startswith("aborted")
            log.warning("quiesce holdout abort member=%s bot=%s turn=%s %s",
                        ask.member_id, ask.bot_id, ask.turn_id, outcome)
            await asyncio.to_thread(self.record, ask, outcome)
        return stopped


def build_aborter(store) -> QuiesceHoldoutAborter | None:
    engine = getattr(store, "engine", None)
    if getattr(getattr(engine, "dialect", None), "name", None) != "postgresql":
        return None
    return QuiesceHoldoutAborter(store)


def build_escalator(store) -> QuiesceEscalator | None:
    """The app's escalator, or None off PostgreSQL (gates are PostgreSQL-only)."""
    engine = getattr(store, "engine", None)
    if getattr(getattr(engine, "dialect", None), "name", None) != "postgresql":
        return None
    return QuiesceEscalator(store)


__all__ = [
    "ABORT_AFTER_SECONDS", "ABORT_SOURCE", "STOPPING_ABORT_AFTER_SECONDS", "AbortAsk", "ESCALATED", "ESCALATE_AFTER_SECONDS",
    "EscalationAsk", "EscalationPass", "QuiesceEscalator", "QuiesceHoldoutAborter",
    "REFUSED", "UNCERTAIN", "build_aborter", "build_escalator",
]
