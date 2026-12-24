"""Lease recovery for durable deliveries whose claim no live dispatcher works.

Extracted from ``inter_bot_delivery`` (TASK-1286 D0, monolith gate) without a
behavior change; ``InterBotDeliveryStore.recover_expired`` delegates here.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

from sqlalchemy import text as sa_text
from sqlalchemy.engine import Connection

from .inter_bot_delivery_ledger import DeliveryTransitionEvents
from .inter_bot_delivery_record import DeliveryRecord
from .inter_bot_inbox_claim import INBOX, inbox_marker
from .inter_bot_delivery_steer_fence import (
    has_conflict, pending_rejection, steer_started,
)

# TASK-1258: set on a turn delivery that lease recovery FAILED after its turn
# ended, until restart_retry_recovered decides whether to restart-retry it.
RESTART_RETRY_PENDING = "restart_retry_pending"


def _stamp_start_terminal(conn: Connection, row) -> Mapping[str, Any] | None:
    """TASK-2480: crash recovery applies the same terminal rule as the live path.

    A START with STARTED evidence gets DONE/outcome done if its turn ended ok,
    otherwise UNCERTAIN/outcome unknown; the restart-retry sweep that follows
    turns that into the one noted resend or a visible UNKNOWN.
    """
    from .delivery.events import kinds_for, record_event
    from .delivery.state import EventKind

    if EventKind.STARTED not in kinds_for(conn, row["id"], int(row.get("attempt_no") or 1)):
        return None
    if row["status"] == "DELIVERED":
        record_event(conn, row, EventKind.DONE, {"via": "lease_recovery"})
        outcome = "done"
    elif row["status"] == "FAILED":
        record_event(conn, row, EventKind.UNCERTAIN, {"via": "lease_recovery"})
        outcome = "unknown"
    else:
        return None
    return conn.execute(sa_text(
        "UPDATE inter_bot_deliveries SET outcome=:outcome WHERE id=:id RETURNING *"
    ), {"id": row["id"], "outcome": outcome}).mappings().first()


class DeliveryLeaseRecovery:
    """Settle or re-arm expired and orphaned claims against a store."""

    @staticmethod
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

    @staticmethod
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
        from .service.session_lifecycle.recovery import NewSessionRecovery
        from .service.turn_terminal_reservations import interrupt_protocol_reservation
        recovered: list[DeliveryRecord] = []
        orphan = (" OR (d.delivery_mode='turn' AND t.ended_at IS NOT NULL"
                  " AND d.claim_owner IS DISTINCT FROM :live_owner)") if live_owner else ""
        with store.engine.begin() as conn:
            rows = conn.execute(sa_text(f"""
                SELECT d.*, t.status AS turn_status, t.ended_at AS turn_ended_at,
                       t.error_text AS turn_error_text,
                       t.terminal_protocol_state AS turn_protocol_state,
                       d.lease_expires_at < now() AS lease_expired
                FROM inter_bot_deliveries d
                LEFT JOIN turn_logs t ON t.id=d.turn_id
                WHERE d.status IN ('STEERING','DISPATCHING')
                  AND (d.lease_expires_at < now(){orphan})
                ORDER BY d.ordinal FOR UPDATE OF d
            """), {"live_owner": live_owner} if orphan else {}).mappings().all()
            from .inter_bot_delivery import EXPIRED_ACCEPTED_ERROR, settle_expired_accepted

            for row in rows:
                marker = inbox_marker(row)
                if marker is not None:
                    if marker.get("phase") != "claimed":
                        # A replacement bridge has no in-memory dedup. Expiry
                        # is never proof that a possible SDK write did not run.
                        continue
                    # No write permission was issued. Clear the obsolete run
                    # binding; a fresh claim rechecks all admission contracts.
                    updated = conn.execute(sa_text("""
                        UPDATE inter_bot_deliveries SET status='QUEUED',
                            delivery_mode=NULL, target_turn_id=NULL,
                            claim_token=NULL, claim_owner=NULL, lease_expires_at=NULL,
                            available_at=now(), next_retry_at=now(),
                            attempt_count=GREATEST(attempt_count - 1, 0),
                            metadata_json=metadata_json || CAST(:merge AS jsonb),
                            last_error='inbox claim expired before write authorization',
                            updated_at=now() WHERE id=:id RETURNING *
                    """), {"id": row["id"], "merge": json.dumps({INBOX: None})}).mappings().one()
                    DeliveryTransitionEvents.stage(conn, updated, reason_code="inbox_claim_expired")
                    recovered.append(DeliveryRecord.from_mapping(updated))
                    continue
                is_turn = row.get("delivery_mode") != "steer"
                expired = False
                accepted = row.get("transport_accepted_at") is not None
                if (is_turn and row.get("turn_protocol_state") not in (None, "reserved")
                        and row.get("turn_ended_at") is None):
                    # Delivery-lease expiry is not execution failure. The fenced
                    # terminal recovery owner must observe/stop/commit this run;
                    # putting it back in QUEUED would authorize inference again.
                    # A later pass settles the delivery from the committed row.
                    continue
                # TASK-3707: a turn already committed by terminal recovery
                # under a dead owner settles now; holding it for the lease
                # left the bot idle with queued work behind it.
                orphan_ended = is_turn and row.get("turn_ended_at") is not None
                if not row["lease_expired"] and not orphan_ended and (
                        (accepted and NewSessionRecovery.is_reset(row))
                        or not store._explicit_stop_requested(conn, row["turn_id"])):
                    continue
                if is_turn and accepted:
                    if NewSessionRecovery.is_reset(row) and (
                        row.get("turn_ended_at") is None
                        or row.get("turn_status") not in ("ok", "completed")
                        or row.get("turn_error_text")
                    ):
                        ambiguous = NewSessionRecovery.mark_ambiguous(
                            conn, delivery_id=row["id"], claim_token=row["claim_token"],
                            status=row["status"],
                            reason="accepted reset outcome is ambiguous; never replay provider reset",
                        )
                        if ambiguous:
                            recovered.append(ambiguous)
                        continue
                user_stopped = is_turn and store._explicit_stop_requested(conn, row["turn_id"])
                if has_conflict(row) and not user_stopped:
                    # TASK-2480: STARTED and a not-run proof for one attempt
                    # (this claim's, or an earlier rejected one that ran).
                    from .inter_bot_delivery_steer_fence import fail_conflict
                    settled = fail_conflict(conn, row, "lease_expired_with_conflict")
                    if settled is not None:
                        recovered.append(settled)
                    continue
                if user_stopped:
                    settlement, reason_code = store._stopped_turn_settlement(conn, row["turn_id"])
                    assignments = (f"{settlement}, claim_token=NULL, claim_owner=NULL, "
                                   "lease_expires_at=NULL, next_retry_at=NULL")
                elif is_turn and row.get("turn_ended_at") is not None:
                    success = (
                        row.get("turn_status") in ("ok", "completed")
                        and not row.get("turn_error_text")
                    )
                    assignments = (
                        "status='DELIVERED', delivered_at=COALESCE(delivered_at, now()), claim_token=NULL, claim_owner=NULL, lease_expires_at=NULL, last_error=NULL"
                        if success else
                        # TASK-1258: the pending marker commits with FAILED, so a
                        # restart retry interrupted after this commit is retried
                        # by a later sweep (restart_retry_recovered clears it).
                        "status='FAILED', claim_token=NULL, claim_owner=NULL, lease_expires_at=NULL, last_error=COALESCE(last_error, 'target turn ended unsuccessfully'), "
                        f"metadata_json=COALESCE(metadata_json, '{{}}'::jsonb) || '{{\"{RESTART_RETRY_PENDING}\": true}}'::jsonb"
                    )
                elif not is_turn and steer_started(row):
                    # TASK-2480: its own STARTED committed before the claim
                    # settled (app lost between). STARTED is the delivery
                    # proof and is never re-queued.
                    assignments = ("status='DELIVERED', delivered_at=COALESCE(delivered_at, now()), "
                                   "kind='ADDITION', claim_token=NULL, claim_owner=NULL, "
                                   "lease_expires_at=NULL, next_retry_at=NULL, last_error=NULL")
                elif not is_turn and (proof := pending_rejection(row)) is not None:
                    # TASK-1300: this claim's command is proven not to have run;
                    # leave its target at k+1 instead of replaying the frozen k.
                    # TASK-2480: the same reopen as the lifecycle path, so the
                    # NOT_RUN attempt budget applies here too.
                    from .inter_bot_delivery_steer_fence import SteerLifecycleFence
                    settled = SteerLifecycleFence.reopen_claimed(conn, row, proof)
                    if settled is not None:
                        recovered.append(settled)
                    continue
                elif (
                    row.get("transport_accepted_at") is not None
                    and row["transport_accepted_at"]
                    < datetime.now(timezone.utc) - timedelta(days=7)
                ):
                    expired = True
                    assignments = "status='FAILED', claim_token=NULL, claim_owner=NULL, lease_expires_at=NULL, last_error=:error"
                elif int(row["attempt_count"] or 0) < int(row["max_attempts"] or 0):
                    assignments = "status='QUEUED', claim_token=NULL, claim_owner=NULL, lease_expires_at=NULL, available_at=now(), next_retry_at=now(), last_error='delivery lease expired; retrying same logical message'"
                else:
                    assignments = "status='FAILED', claim_token=NULL, claim_owner=NULL, lease_expires_at=NULL, last_error='delivery attempts exhausted before completion'"
                updated = conn.execute(sa_text(
                    f"UPDATE inter_bot_deliveries SET {assignments}, updated_at=now() WHERE id=:id RETURNING *"
                ), {"id": row["id"], "error": EXPIRED_ACCEPTED_ERROR}).mappings().one()
                if expired:
                    settle_expired_accepted(conn, updated)
                if is_turn and not user_stopped and row.get("turn_ended_at") is not None:
                    updated = _stamp_start_terminal(conn, updated) or updated
                DeliveryTransitionEvents.stage(conn, updated, reason_code=reason_code if user_stopped else "lease_recovery")
                if user_stopped:
                    # TASK-1232 P4: a user Stop ends the turn too. Settling only
                    # the delivery leaves an open turn blocking later messages.
                    interrupt_protocol_reservation(
                        conn, row["turn_id"], audit_key="user_stop", audit={"cause": "delivery_stopped"})
                recovered.append(DeliveryRecord.from_mapping(updated))
        # TASK-1258: a turn its host killed on a whole-stack restart gets the
        # same restart retry as the live dispatcher's aborted branch. Every
        # sweep finishes pending ones, including those an earlier sweep left.
        from .inter_bot_delivery_retry import restart_retry_recovered
        recovered.extend(restart_retry_recovered(store))
        # TASK-2480: accepted steers whose run ended without their STARTED.
        from .delivery.recovery import settle_ended_parked
        recovered.extend(settle_ended_parked(store))
        return recovered
