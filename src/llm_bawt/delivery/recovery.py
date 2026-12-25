"""Recovery: settle or re-arm deliveries no live dispatcher is working.

Two entry points. ``recover_expired`` handles claims whose lease ran out or
whose dispatcher died. ``settle_uncertain`` handles a bot steer whose execution
is UNCERTAIN (design §4.4, C1 = TASK-2480).

``settle_uncertain`` is called inside the transaction (and target lock) of the event
that ended the attempt: an ``uncertain`` lifecycle from the bridge, or the
target run ending while the accepted steer never reported STARTED.

Order (first match decides):

a. explicit user Stop of the target run -> UNKNOWN "stopped"; never resent.
b. excluded from automatic resend (session reset, reset-only / typed
   follow-up, CONTEXT_MAINTENANCE, RESTART_RETRY's producer exclusions other
   than ``restart_retry_of``) -> UNKNOWN with that reason. MANUAL_RETRY's set
   is not used: it excludes ordinary chat, which automatic resend allows.
c. lineage already used its one resend (``restart_retry_of`` on the row, an
   existing same-producer child, or a cross-producer sibling) -> UNKNOWN
   "already resent".
d. otherwise one ``system`` resend carrying the may-already-have-run note
   (``restart_retry`` extended from HOST_SHUTDOWN to unfinished teardown).

Proven NOT_RUN never reaches here: the steer fence reopens it at k+1.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Mapping

from sqlalchemy import text as sa_text
from sqlalchemy.engine import Connection

from . import events
from .ledger import DeliveryTransitionEvents
from .record import DeliveryRecord
from .settle import DELIVERED, FAILED, settle, settle_stopped
from .state import EventKind, unknown_error
from .steer_fence import (
    SteerLifecycleFence, fail_conflict, has_conflict, pending_rejection, steer_started,
)
from ..statuses import TURN_SUCCEEDED

logger = logging.getLogger(__name__)

RESENT = "resent"
UNKNOWN = "unknown"

# TASK-1258: set on a turn delivery that lease recovery FAILED after its turn
# ended, until restart_retry_recovered decides whether to restart-retry it.
RESTART_RETRY_PENDING = "restart_retry_pending"


def _exclusion(row: Mapping[str, Any]) -> str | None:
    from .retry import RESTART_RETRY

    metadata = row.get("metadata_json") or {}
    payload = row.get("payload_json") or {}
    if (row.get("session_policy") or "continue") != "continue":
        return "session_reset"
    if row.get("message_kind") == "CONTEXT_MAINTENANCE":
        return "context_maintenance"
    if payload.get("inter_bot_reset_only") or payload.get("inter_bot_typed_follow_up"):
        return "reset_or_follow_up"
    for key in sorted(RESTART_RETRY.refused_metadata - {RESTART_RETRY.marker}):
        if key in metadata:
            return f"excluded:{key}"
    return None


def _already_resent(conn, row: Mapping[str, Any]) -> bool:
    from .retry import RESTART_RETRY, _existing_child

    if RESTART_RETRY.marker in (row.get("metadata_json") or {}):
        return True
    same = conn.execute(sa_text("""
        SELECT 1 FROM inter_bot_deliveries
        WHERE target_bot_id=:target AND idempotency_key=:key LIMIT 1
    """), {"target": row["target_bot_id"], "key": RESTART_RETRY.key(row["id"])}).first()
    if same is not None:
        return True
    return _existing_child(conn, DeliveryRecord.from_mapping(row), RESTART_RETRY) is not None


def _fail(conn, row: Mapping[str, Any], error: str, outcome: str) -> Mapping[str, Any]:
    return settle(conn, row["id"], FAILED, expect=None, error=error, outcome=outcome,
                  reason_code="outcome_uncertain")


def settle_uncertain(store, conn, row: Mapping[str, Any], cause: str
                     ) -> tuple[DeliveryRecord, DeliveryRecord | None]:
    """Dispose of one UNCERTAIN steer attempt; caller holds target + row locks.

    Returns ``(original, child)``; ``child`` is the annotated resend, if any.
    """
    attempt = int(row.get("attempt_no") or 1)
    events.record(conn, row["id"], attempt, EventKind.UNCERTAIN, {"cause": cause})
    turn_id = row.get("target_turn_id")
    if turn_id and store.explicit_stop_requested(conn, turn_id):
        reason = "stopped"
    else:
        reason = _exclusion(row) or ("already_resent" if _already_resent(conn, row) else None)
    if reason is not None:
        failed = _fail(conn, row, unknown_error(reason), UNKNOWN)
        return DeliveryRecord.from_mapping(failed), None

    from .retry import RESTART_RETRY, _retry

    failed = _fail(conn, row, f"outcome_uncertain ({cause}); resent once with a note", RESENT)
    try:
        with conn.begin_nested():
            result = _retry(store, row["id"], RESTART_RETRY, connection=conn)
    except Exception as error:  # a refused/failed resend leaves it visibly UNKNOWN
        logger.warning("uncertain steer %s resend refused: %s", row["id"], error)
        result = None
    if result is None:
        failed = _fail(conn, row, unknown_error("resend_refused"), UNKNOWN)
        return DeliveryRecord.from_mapping(failed), None
    child, _created = result
    conn.execute(sa_text(
        "UPDATE inter_bot_deliveries SET resent_from_id=:orig WHERE id=:id AND resent_from_id IS NULL"
    ), {"orig": row["id"], "id": child.id})
    logger.info("uncertain steer %s (%s) resent as %s", row["id"], cause, child.id)
    return DeliveryRecord.from_mapping(failed), child


def settle_parked_after_run(store, target_turn_id: str) -> list[tuple[DeliveryRecord, DeliveryRecord | None]]:
    """The target run ended: every accepted steer into it that never STARTED is UNCERTAIN."""
    if store.engine is None or not target_turn_id:
        return []
    from ..utils.bot_lock import lock_target

    settled = []
    with store.engine.begin() as conn:
        target = conn.execute(sa_text(
            "SELECT bot_id FROM turn_logs WHERE id=:id"
        ), {"id": target_turn_id}).scalar_one_or_none()
        if target is None:
            return []
        lock_target(conn, target)
        rows = conn.execute(sa_text("""
            SELECT * FROM inter_bot_deliveries
            WHERE target_turn_id=:turn AND status='STEERING' AND kind='ADDITION'
              AND claim_token IS NULL
            ORDER BY ordinal FOR UPDATE
        """), {"turn": target_turn_id}).mappings().all()
        for row in rows:
            if steer_started(row):
                continue  # STARTED already settles DELIVERED; never re-sent
            settled.append(settle_uncertain(store, conn, row, "run_ended_without_start"))
    return settled


def settle_ended_parked(store) -> list[DeliveryRecord]:
    """Dispatcher-sweep entry: settle accepted steers whose target run has ended.

    Such a row is the FIFO head again (it no longer has the open-run
    exemption), so nothing later can claim before this disposes of it.
    """
    if store.engine is None:
        return []
    with store.engine.connect() as conn:
        turn_ids = conn.execute(sa_text("""
            SELECT DISTINCT d.target_turn_id FROM inter_bot_deliveries d
            JOIN turn_logs t ON t.id=d.target_turn_id
            WHERE d.status='STEERING' AND d.kind='ADDITION' AND d.claim_token IS NULL
              AND t.ended_at IS NOT NULL
        """)).scalars().all()
    settled: list[DeliveryRecord] = []
    for turn_id in turn_ids:
        for original, child in settle_parked_after_run(store, turn_id):
            settled.append(original)
            if child is not None:
                settled.append(child)
    return settled


def _stamp_start_terminal(conn: Connection, row) -> Mapping[str, Any] | None:
    """TASK-2480: crash recovery applies the same terminal rule as the live path.

    A START with STARTED evidence gets DONE/outcome done if its turn ended ok,
    otherwise UNCERTAIN/outcome unknown; the restart-retry sweep that follows
    turns that into the one noted resend or a visible UNKNOWN.
    """
    if EventKind.STARTED not in events.kinds_for(conn, row["id"], int(row.get("attempt_no") or 1)):
        return None
    if row["status"] == "DELIVERED":
        events.record_event(conn, row, EventKind.DONE, {"via": "lease_recovery"})
        outcome = "done"
    elif row["status"] == "FAILED":
        events.record_event(conn, row, EventKind.UNCERTAIN, {"via": "lease_recovery"})
        outcome = "unknown"
    else:
        return None
    return conn.execute(sa_text(
        "UPDATE inter_bot_deliveries SET outcome=:outcome WHERE id=:id RETURNING *"
    ), {"id": row["id"], "outcome": outcome}).mappings().first()


def expire_own_claims(store, *, claim_owner: str, turn_ids: list[str]) -> list[str]:
    """Hand this process's confirmed-stopped turn claims to its successor (TASK-1286).

    Only ``lease_expires_at`` changes, so the next leader's first
    ``recover_expired`` sends each row down the unchanged lease-expired
    branch. The caller passes only turns whose worker and stream thread
    have provably exited. Steer rows never qualify: nothing proves a steer
    RPC has gone quiet, so they keep their lease.
    """
    if store.engine is None or not turn_ids:
        return []
    with store.engine.begin() as conn:
        conn.exec_driver_sql("SET LOCAL lock_timeout = '2s'")
        conn.exec_driver_sql("SET LOCAL statement_timeout = '2s'")
        released = conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET lease_expires_at=now(), updated_at=now()
            WHERE claim_owner=:owner AND status='DISPATCHING'
              AND delivery_mode='turn' AND turn_id = ANY(:turn_ids)
            RETURNING id
        """), {"owner": claim_owner, "turn_ids": list(turn_ids)}).scalars().all()
    return list(released)


def recover_expired(store, *, live_owner: str | None = None) -> list[DeliveryRecord]:
    """Recover expired claims; singleton fencing excludes live peers.

    TASK-1286 #2: a user-stopped ordinary turn whose claim no live
    dispatcher owns (claim_owner != live_owner, so no in-process _dispatch
    settles it) is cancelled now. Other foreign claims whose turn has not
    ended wait out the lease. Reset ambiguity recovery honors a recorded
    Stop too, while preserving the evidence that forbids reset replay.
    """
    if store.engine is None:
        return []
    orphan = (" OR (d.delivery_mode='turn' AND t.ended_at IS NOT NULL"
              " AND d.claim_owner IS DISTINCT FROM :live_owner)") if live_owner else ""
    params = {"live_owner": live_owner} if orphan else {}
    select_expired = f"""
        SELECT d.*, t.status AS turn_status, t.ended_at AS turn_ended_at,
               t.error_text AS turn_error_text,
               t.terminal_protocol_state AS turn_protocol_state,
               d.lease_expires_at < now() AS lease_expired
        FROM inter_bot_deliveries d
        LEFT JOIN turn_logs t ON t.id=d.turn_id
        WHERE d.status IN ('STEERING','DISPATCHING')
          AND (d.lease_expires_at < now(){orphan})
    """
    with store.engine.connect() as conn:
        expired_ids = conn.execute(sa_text(
            f"SELECT id FROM ({select_expired}) AS expired ORDER BY ordinal"
        ), params).scalars().all()
    recovered: list[DeliveryRecord] = []
    for delivery_id in expired_ids:
        # Each in its own transaction: one bad row must not hold up every
        # other bot's recovery.
        try:
            with store.engine.begin() as conn:
                row = conn.execute(sa_text(f"{select_expired} AND d.id=:id FOR UPDATE OF d"),
                                   {**params, "id": delivery_id}).mappings().first()
                record = _recover_claim(store, conn, row) if row is not None else None
        except Exception:
            logger.exception("Lease recovery failed for delivery %s; the next sweep retries it", delivery_id)
            continue
        if record is not None:
            recovered.append(record)
    # TASK-1258: a turn its host killed on a whole-stack restart gets the
    # same restart retry as the live dispatcher's aborted branch. Every
    # sweep finishes pending ones, including those an earlier sweep left.
    from .retry import restart_retry_recovered
    recovered.extend(restart_retry_recovered(store))
    # TASK-2480: accepted steers whose run ended without their STARTED.
    recovered.extend(settle_ended_parked(store))
    return recovered


def _recover_claim(store, conn: Connection, row) -> DeliveryRecord | None:
    """Settle or re-arm one locked claim; None when it is left as it is."""
    from .store import EXPIRED_ACCEPTED_ERROR, fail_reserved_turn, settle_expired_accepted
    from ..service.session_lifecycle.recovery import NewSessionRecovery
    from ..service.turn_terminal_reservations import interrupt_protocol_reservation

    is_turn = row.get("delivery_mode") != "steer"
    accepted = row.get("transport_accepted_at") is not None
    if (is_turn and row.get("turn_protocol_state") not in (None, "reserved")
            and row.get("turn_ended_at") is None):
        # Delivery-lease expiry is not execution failure. The fenced
        # terminal recovery owner must observe/stop/commit this run;
        # putting it back in QUEUED would authorize inference again.
        # A later pass settles the delivery from the committed row.
        return None
    # TASK-3707: a turn already committed by terminal recovery
    # under a dead owner settles now; holding it for the lease
    # left the bot idle with queued work behind it.
    orphan_ended = is_turn and row.get("turn_ended_at") is not None
    if not row["lease_expired"] and not orphan_ended and (
            (accepted and NewSessionRecovery.is_reset(row))
            or not store.explicit_stop_requested(conn, row["turn_id"])):
        return None
    if is_turn and accepted:
        if NewSessionRecovery.is_reset(row) and (
            row.get("turn_ended_at") is None
            or row.get("turn_status") not in TURN_SUCCEEDED
            or row.get("turn_error_text")
        ):
            return NewSessionRecovery.mark_ambiguous(
                conn, delivery_id=row["id"], claim_token=row["claim_token"],
                status=row["status"],
                reason="accepted reset outcome is ambiguous; never replay provider reset",
            )
    user_stopped = is_turn and store.explicit_stop_requested(conn, row["turn_id"])
    if has_conflict(row) and not user_stopped:
        # TASK-2480: STARTED and a not-run proof for one attempt
        # (this claim's, or an earlier rejected one that ran).
        return fail_conflict(conn, row, "lease_expired_with_conflict")
    if user_stopped:
        updated = settle_stopped(conn, row["id"], row["turn_id"], expect=None)
        # TASK-1232 P4: a user Stop ends the turn too. Settling only
        # the delivery leaves an open turn blocking later messages.
        interrupt_protocol_reservation(
            conn, row["turn_id"], audit_key="user_stop", audit={"cause": "delivery_stopped"})
        return DeliveryRecord.from_mapping(updated)
    finish = partial(settle, conn, row["id"], expect=None, reason_code="lease_recovery")
    if is_turn and row.get("turn_ended_at") is not None:
        if row.get("turn_status") in TURN_SUCCEEDED and not row.get("turn_error_text"):
            updated = finish(DELIVERED, error=None)
        else:
            # TASK-1258: the pending marker commits with FAILED, so a
            # restart retry interrupted after this commit is retried
            # by a later sweep (restart_retry_recovered clears it).
            updated = finish(FAILED, error=row["last_error"] or "target turn ended unsuccessfully",
                             metadata={RESTART_RETRY_PENDING: True})
        return DeliveryRecord.from_mapping(_stamp_start_terminal(conn, updated) or updated)
    if not is_turn and steer_started(row):
        # TASK-2480: its own STARTED committed before the claim
        # settled (app lost between). STARTED is the delivery
        # proof and is never re-queued.
        return DeliveryRecord.from_mapping(finish(DELIVERED, error=None, kind="ADDITION"))
    if not is_turn and (proof := pending_rejection(row)) is not None:
        # TASK-1300: this claim's command is proven not to have run;
        # leave its target at k+1 instead of replaying the frozen k.
        # TASK-2480: the same reopen as the lifecycle path, so the
        # NOT_RUN attempt budget applies here too.
        return SteerLifecycleFence.reopen_claimed(conn, row, proof)
    if accepted and row["transport_accepted_at"] < datetime.now(timezone.utc) - timedelta(days=7):
        updated = finish(FAILED, error=EXPIRED_ACCEPTED_ERROR)
        settle_expired_accepted(conn, updated)
        return DeliveryRecord.from_mapping(updated)
    if int(row["attempt_count"] or 0) >= int(row["max_attempts"] or 0):
        updated = finish(FAILED, error="delivery attempts exhausted before completion")
        fail_reserved_turn(conn, updated["turn_id"], updated["last_error"])
        return DeliveryRecord.from_mapping(updated)
    requeued = conn.execute(sa_text("""
        UPDATE inter_bot_deliveries SET status='QUEUED', claim_token=NULL, claim_owner=NULL,
            lease_expires_at=NULL, available_at=now(), next_retry_at=now(),
            last_error='delivery lease expired; retrying same logical message', updated_at=now()
        WHERE id=:id RETURNING *
    """), {"id": row["id"]}).mappings().one()
    DeliveryTransitionEvents.stage(conn, requeued, reason_code="lease_recovery")
    return DeliveryRecord.from_mapping(requeued)

__all__ = [
    "RESENT", "RESTART_RETRY_PENDING", "UNKNOWN", "expire_own_claims", "recover_expired",
    "settle_ended_parked", "settle_parked_after_run", "settle_uncertain",
]
