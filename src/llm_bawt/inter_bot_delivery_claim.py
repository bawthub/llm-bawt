"""Target-locked FIFO claim and reset precondition for durable deliveries."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from sqlalchemy import text as sa_text

from .agent_context import SessionPolicy
from .inter_bot_auto_delivery import (
    claimed_generation, hold_for_next_turn, is_auto, on_same_card, unsent_steer,
)
from .inter_bot_delivery_ledger import DeliveryTransitionEvents
from .inter_bot_delivery_record import DeliveryRecord
from .inter_bot_delivery_user import resolve_delivery_user
from .inter_bot_inbox_claim import INBOX, InboxRunBinding, claimed_metadata, eligible, inbox_marker
from .inter_bot_steer_only import (
    NO_ACTIVE_RUN, UNSUPPORTED_BACKEND, is_steer_only, settle_not_needed,
)
from .maintenance_delivery import MaintenanceBarrier
from .sessions.private_prompts import (
    PROMPT_KEY, UNPROTECTED_MESSAGE, UNPROTECTED_STEER_MESSAGE, session_is_private,
)
from .steer_capabilities import IMAGES, NEXT, NOW, run_steer_caps
from .utils.error_text import is_bad_input

QUEUED = "QUEUED"
STEERING = "STEERING"
DISPATCHING = "DISPATCHING"


# A queued row whose claim keeps raising holds its bot's whole queue. It waits
# longer after each failure, then fails with the reason so the queue moves on.
MAX_CLAIM_ERRORS = 5
CLAIM_ERROR_BACKOFF_SECONDS = 5


def note_claim_error(store, target: str, delivery_id: str, exc: Exception) -> None:
    """Count a failed claim on its row; fail the row once it has had enough."""
    from .service.turn_admission import lock_target

    error = f"{type(exc).__name__}: {exc}"[:500]
    with store.engine.begin() as conn:
        lock_target(conn, target)
        head = conn.execute(sa_text(
            "SELECT * FROM inter_bot_deliveries WHERE id=:id AND status='QUEUED' FOR UPDATE"
        ), {"id": delivery_id}).mappings().first()
        if head is None:
            return
        metadata = head["metadata_json"] if isinstance(head["metadata_json"], dict) else {}
        count = int(metadata.get("claim_errors") or 0) + 1
        if count >= MAX_CLAIM_ERRORS:
            fail_unstarted(store, conn, head, f"Could not be started after {count} tries: {error}",
                           reason_code="claim_failed")
            return
        conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET last_error=:error, updated_at=now(),
                metadata_json=CAST(:metadata AS jsonb),
                available_at=now() + make_interval(secs => :delay)
            WHERE id=:id
        """), {"id": delivery_id, "error": error,
               "metadata": json.dumps({**metadata, "claim_errors": count}, default=str),
               "delay": CLAIM_ERROR_BACKOFF_SECONDS * 2 ** (count - 1)})


class DeliveryClaim:
    """Choose the next target action against a locked store transaction."""

    def claim_next(
        store,
        target_bot_id: str,
        *,
        claim_owner: str,
        steer_capable: bool | frozenset[str],
        lease_seconds: int = 300,
        inbox_run: InboxRunBinding | None = None,
    ) -> DeliveryRecord | None:
        """Atomically choose STEERING for an active steerable run or safe dispatch.

        Whether the active run can be steered is its own pinned capability
        (TASK-1243, ``steer_capabilities``). ``steer_capable`` is only what a
        run of this bot would bind now: it decides for a run not bound yet.
        A bool is the legacy form (True = every capability).
        """
        if store.engine is None:
            return None
        target = target_bot_id.strip().lower()
        if inbox_run is not None and inbox_run.bot_id != target:
            return None
        attempt: dict[str, str] = {}
        try:
            return DeliveryClaim._claim(
                store, target, attempt, claim_owner=claim_owner, steer_capable=steer_capable,
                lease_seconds=lease_seconds, inbox_run=inbox_run,
            )
        except Exception as exc:
            if "id" in attempt and is_bad_input(exc):
                note_claim_error(store, target, attempt["id"], exc)
            raise

    def _claim(
        store, target: str, attempt: dict[str, str], *, claim_owner: str,
        steer_capable: bool | frozenset[str], lease_seconds: int, inbox_run: InboxRunBinding | None,
    ) -> DeliveryRecord | None:
        """The claim transaction; ``attempt["id"]`` is the row it was working on."""
        claim_token = f"claim-{uuid.uuid4().hex}"
        from .service.turn_admission import lock_target
        from .service.turn_gates import GateActor, gate_blocks, live_gate_for_owner
        from .service.user_stop_hold import hold_owner

        with store.engine.begin() as conn:
            # The one per-bot admission lock, so a claim linearizes with gate
            # activation and every other admission edge (TASK-1233).
            lock_target(conn, target)
            from .inter_bot_control_lane import ControlClaim
            from .inter_bot_preclaim import load_claim_head, load_user_bypass

            # TASK-1431: a control row steers its pinned run past a held head.
            # It reserves nothing; a head settled here comes back terminal.
            control = None if inbox_run is not None else ControlClaim.claim(
                conn, target, claim_owner=claim_owner, lease_seconds=lease_seconds,
            )
            if control is not None:
                return control
            # A user-Stop hold lets the user's own chat run ahead of the held
            # backlog; every other gate still applies to it (TASK-1327).
            head, exempt_owner = None, None
            if inbox_run is None and live_gate_for_owner(conn, hold_owner(target), fresh=True) is not None:
                head = load_user_bypass(conn, target, store.config)
                exempt_owner = hold_owner(target) if head else None
            if head is None and inbox_run is None:
                # TASK-1749: the user's Send now row passes the gates it names.
                head = load_user_bypass(conn, target, store.config, send_now=True)
            if head is None:
                head = load_claim_head(conn, target, store.config)
            from .service.gate_steer_escalation import roster_send_now_turn, send_now_exemption

            jumped = False  # TASK-1758: at most one steer row passes a held head
            while True:
                if head:
                    attempt["id"] = head["id"]
                forced = send_now_exemption(conn, head) if head else frozenset()
                if (
                    not head
                    or head["status"] != QUEUED
                    or head["available_at"] > datetime.now(timezone.utc)
                    or inbox_marker(head) is not None
                ):
                    return None
                if store._explicit_stop_requested(conn, head["turn_id"]):
                    settlement, reason_code = store._stopped_turn_settlement(conn, head["turn_id"])
                    DeliveryTransitionEvents.stage(conn, conn.execute(sa_text(f"""
                        UPDATE inter_bot_deliveries SET {settlement},
                            next_retry_at=NULL, updated_at=now()
                        WHERE id=:id AND status='QUEUED' RETURNING *
                    """), {"id": head["id"]}).mappings().first(), reason_code=reason_code)
                    return None
                from .service.approval_fanout import claim_fence
                from .service.house_continuation import claim_fence as house_move_fence

                # TASK-1661: an approval notice whose approver lost eligibility (or
                # whose card was decided) since enqueue is cancelled, not run.
                fenced, fence_code = claim_fence(conn, head), "approval_fenced"
                if fenced is None:
                    # TASK-3935: so is a house move's follow-up after a Stop, or
                    # once another message already started the next turn.
                    fenced = house_move_fence(conn, head, stop_requested=store._explicit_stop_requested)
                    fence_code = "house_move_not_needed"
                if fenced is not None:
                    cancelled = conn.execute(sa_text("""
                        UPDATE inter_bot_deliveries SET status='CANCELLED',
                            next_retry_at=NULL, last_error=:reason, updated_at=now()
                        WHERE id=:id AND status='QUEUED' RETURNING *
                    """), {"id": head["id"], "reason": fenced}).mappings().first()
                    DeliveryTransitionEvents.stage(conn, cancelled, reason_code=fence_code)
                    if cancelled is not None:
                        # TASK-2142: a requeued notice's re-armed row must not outlive it.
                        from .service.turn_terminal_reservations import interrupt_protocol_reservation
                        interrupt_protocol_reservation(
                            conn, cancelled["turn_id"], audit={"cause": fenced, "by": "delivery_cancelled"})
                    return None
                if gate_blocks(conn, target, GateActor("delivery_claim", head["turn_id"]),
                               exclude_owner_id=exempt_owner, exclude_gate_ids=forced) is not None:
                    # A live system gate holds the head: it stays QUEUED with no
                    # attempt spent and nothing written, and the target's FIFO
                    # waits behind it. The first sweep after release claims it.
                    # An explicit Stop above still settles under a gate.
                    return None
                from .service.session_lifecycle.recovery import NewSessionRecovery

                if NewSessionRecovery.refuse_accepted_replay(conn, head):
                    return None
                if (head.get("metadata_json") or {}).get("new_session_intent"):
                    from .service.session_lifecycle.lifecycle import NewSessionLifecycle

                    if NewSessionLifecycle.skip_stale_claim(conn, head):
                        return None
                payload = head["payload_json"] if isinstance(head["payload_json"], dict) else {}
                policy = SessionPolicy(head.get("session_policy") or SessionPolicy.CONTINUE.value)
                # TASK-3968: the session decides, not the marker: an earlier
                # version queued private rows with their words and no marker.
                unprotected = PROMPT_KEY not in payload and session_is_private(conn, payload.get("session_id"))
                if unprotected and not (
                    head.get("delivery_mode") == "turn" and head.get("transport_accepted_at") is not None
                ):
                    settle_unprotected(store, conn, head)
                    return None
                private = unprotected or PROMPT_KEY in payload  # never steered
                prefer_steer = bool(payload.get("prefer_steer", True)) and not private
                steer_only = is_steer_only(payload)
                from .service.turn_admission import (
                    classify_target, private_reservation, write_reservation,
                )
                # Same classified view save_turn admits against (TASK-1082). Only an
                # unambiguous executing row is a steer target; a fenced reservation
                # or several open rows fail closed (wait), never "newest row wins".
                state = classify_target(conn, target, exclude_turn_id=head["turn_id"])
                busy = not state.idle
                active = state.executing
                if active is None and state.kind == "reserved" and len(state.rows) == 1:
                    # TASK-1067: a fallback reservation whose own delivery the target
                    # already accepted is a committed start, not an idle fence. Later
                    # deliveries steer into it (the bridge answers "not ready" until
                    # the run registers) instead of queueing behind it.
                    committed = conn.execute(sa_text("""
                        SELECT 1 FROM inter_bot_deliveries
                        WHERE turn_id=:turn_id AND status='DISPATCHING'
                          AND transport_accepted_at IS NOT NULL
                    """), {"turn_id": state.rows[0]["id"]}).first()
                    if committed:
                        active = state.rows[0]
                if (busy and active is not None and is_auto(payload)
                        and (head.get("delivery_mode") != "steer" or unsent_steer(head))
                        and not on_same_card(conn, active, head.get("task_id"), payload)):
                    # TASK-2773: an auto row steers only a turn on its own card;
                    # otherwise it waits for that turn to end, for good. A
                    # possibly-sent steer generation keeps its pinned target.
                    converted = hold_for_next_turn(conn, head)
                    if converted is None:
                        return None
                    if jumped:
                        # It may not pass the held head as a wait row; look
                        # for another jumper behind it instead.
                        head, jumped, exempt_owner = held_head, False, held_exempt
                        continue
                    head = converted
                    payload = head["payload_json"] if isinstance(head["payload_json"], dict) else {}
                    prefer_steer = False
                # TASK-1243: the active run's own pinned capability decides; the
                # bot's current answer only stands in for a run not bound yet.
                provisional = _provisional_caps(steer_capable)
                run_caps = provisional if active is None else run_steer_caps(
                    backend=active.get("agent_backend"), caps=active.get("agent_steer_caps"),
                    provisional=provisional,
                )
                # Bridge admission is running-only, never the provisional
                # committed reservation compatibility path above.
                owned_inbox_run = InboxRunBinding.read(conn, target=target, active=state.executing)
                if inbox_run is not None and owned_inbox_run != inbox_run:
                    return None
                can_steer = NEXT in run_caps
                if payload.get("voice_input"):
                    from .service.steer_session import voice_steer_target_ready

                    can_steer = can_steer and voice_steer_target_ready(
                        conn, active, bot_id=target, user_id=payload.get("user"),
                        session_id=payload.get("session_id"),
                    )
                elif (payload.get("user_text_steer") and prefer_steer
                      and not (head.get("delivery_mode") == "steer" and head.get("target_turn_id"))):
                    # A pinned steer generation keeps its retry (existing_steer
                    # below); only an unsent row is fenced here.
                    # TASK-3406: queued user text steers only a ready run in its
                    # own conversation; otherwise it is an ordinary wait row
                    # (later rows may still jump it, as before).
                    from .service.ordinary_turn_queue import payload_steer_attachment_ids
                    from .service.steer_session import voice_steer_target_ready

                    # TASK-3718: stored images ride only a run that takes them.
                    if payload_steer_attachment_ids(payload):
                        can_steer = can_steer and IMAGES in run_caps
                    prefer_steer = can_steer and voice_steer_target_ready(
                        conn, active, bot_id=target, user_id=payload.get("user"),
                        session_id=payload.get("session_id"),
                    )
                    if busy and not prefer_steer:
                        # Record it as a wait row, so the jumper fence (TASK-1803/
                        # 3257) treats it exactly like any other turn-end wait.
                        conn.execute(sa_text("""
                            UPDATE inter_bot_deliveries
                            SET payload_json = jsonb_set(payload_json, '{prefer_steer}', 'false')
                            WHERE id=:id AND status='QUEUED'
                        """), {"id": head["id"]})
                # TASK-1749: a forced chat row interrupts a run that takes `now`;
                # any other run is never silently `next`-steered: the row waits
                # for that turn to end, then starts past the hold.
                # TASK-3968: a row sent from a selected conversation interrupts
                # only a run in that conversation.
                prefer_steer = prefer_steer or (
                    bool(forced) and NOW in run_caps and not private
                    and _same_conversation(conn, active, target, payload)
                )
                if steer_only and not can_steer:
                    # TASK-1431: nothing here can be steered, so the row is not
                    # needed; it never waits for or starts a turn.
                    return settle_not_needed(conn, head["id"], UNSUPPORTED_BACKEND)
                try:
                    delivery_user_id = resolve_delivery_user(store.config, payload.get("user"))
                except ValueError as exc:
                    fail_unstarted(store, conn, head, str(exc), reason_code="user_unresolved")
                    return None
                if any(str(row.get("user_id") or "") != delivery_user_id for row in state.rows):
                    return None
                if busy and policy != SessionPolicy.CONTINUE:
                    # Reset is an ordered precondition, never an interrupt. Wait until
                    # the authoritative active turn ends; do not steer or rotate under it.
                    return None
                existing_steer = (
                    head.get("delivery_mode") == "steer"
                    and head.get("target_turn_id")
                    and prefer_steer
                )
                rejected_same_turn = (
                    head.get("delivery_mode") == "steer_rejected"
                    and head.get("target_turn_id")
                    and active
                    and active["id"] == head["target_turn_id"]
                )
                inbox_head = bool(
                    owned_inbox_run is not None
                    and eligible(head, user_id=delivery_user_id, config=store.config)
                )
                if inbox_run is not None and not inbox_head and (prefer_steer or jumped):
                    return None
                if inbox_head and inbox_run is None:
                    # The bound run opted in. Only its actual active-client
                    # owner may claim; the app still owns idle and special rows.
                    return None
                if existing_steer:
                    # A steer RPC may have reached the bridge even if the app timed
                    # out before seeing its result. Always retry the SAME deterministic
                    # RPC/message against the SAME turn until it proves not accepted;
                    # only then may the dispatcher clear steer intent for idle fallback.
                    status = STEERING
                    target_turn_id = head["target_turn_id"]
                    delivery_mode = "steer"
                elif MaintenanceBarrier(conn, target).prepare(head) is not None:
                    return None
                elif busy:
                    if active is None:
                        # Reserved by another producer, or ambiguous open rows.
                        return None
                    if rejected_same_turn:
                        # This exact active row definitively rejected the deterministic
                        # steer RPC. Wait for it to end rather than hot-looping or
                        # starting an overlapping fallback turn. A newer active row
                        # may still be steered on the next claim.
                        return None
                    if can_steer and not prefer_steer and not jumped:
                        # TASK-1758: this head waits for the turn to end; a
                        # later steer row may still steer into that run.
                        from .inter_bot_preclaim import load_steer_jumper, mark_waiting_for_turn_end

                        mark_waiting_for_turn_end(conn, head["id"])
                        jumper = load_steer_jumper(conn, head, store.config)
                        if jumper is None or jumper["status"] != QUEUED:
                            return None
                        held_head, held_exempt = head, exempt_owner
                        head, jumped, exempt_owner = jumper, True, None
                        continue
                    if not can_steer or not prefer_steer:
                        return None
                    status = STEERING
                    target_turn_id = active["id"]
                    delivery_mode = "steer"
                elif steer_only:
                    # Idle target: a steer_only row settles as not needed under this
                    # lock, with no reservation and no fallback turn (TASK-1431).
                    return settle_not_needed(conn, head["id"], NO_ACTIVE_RUN)
                else:
                    status = DISPATCHING
                    target_turn_id = head["turn_id"]
                    delivery_mode = "turn"
                    user_id = delivery_user_id
                    from .service.session_lifecycle.lifecycle import NewSessionLifecycle

                    preparation = conn.begin_nested()
                    payload, _, _ = NewSessionLifecycle.rotate_delivery_claim(
                        conn, head=head, payload=payload,
                        target_bot_id=target, user_id=user_id,
                    )
                    NewSessionLifecycle.bind_wait_predecessor(
                        conn, head, bot_id=target, user_id=user_id,
                    )
                    user_prompt = head["message"]
                    from . import inter_bot_batch

                    # TASK-1252 S1: an idle opted-in bot drains the plain rows
                    # behind this head in the same turn. The head keeps owning it.
                    if not forced and inter_bot_batch.enabled(conn, target):
                        followers = inter_bot_batch.take_followers(
                            conn, head, user_id=user_id, config=store.config,
                        )
                        if followers:
                            payload, user_prompt = inter_bot_batch.attach(
                                conn, head, followers, payload,
                            )
                    assistant_message_id = payload.get("assistant_message_id")
                    if unprotected:
                        # A turn its bridge already accepted: reattach to that run
                        # without writing the words again.
                        user_prompt, payload = "", private_reservation(payload)
                    if not write_reservation(
                        conn,
                        turn_id=head["turn_id"],
                        bot_id=target,
                        user_id=user_id,
                        user_prompt=user_prompt,
                        request_json=payload,
                        trigger_message_id=head["user_message_id"],
                        assistant_message_id=assistant_message_id,
                    ):
                        # Undo preparation, but settle the unusable queue head
                        # in the outer transaction so it cannot wedge later work.
                        preparation.rollback()
                        return settle_refused_reservation(conn, head)
                    preparation.commit()
                    if forced:
                        roster_send_now_turn(conn, bot_id=target, turn_id=head["turn_id"],
                                             delivery_id=head["id"], gate_ids=forced)
                row = conn.execute(sa_text("""
                    UPDATE inter_bot_deliveries SET
                        status=:status, attempt_count=attempt_count+1,
                        dispatch_started_at=now(),
                        lease_expires_at=now() + (:lease * interval '1 second'),
                        claim_token=:claim_token, claim_owner=:claim_owner,
                        target_turn_id=:target_turn_id, delivery_mode=:delivery_mode,
                        kind=CASE WHEN :status='STEERING' THEN 'ADDITION' ELSE 'START' END,
                        metadata_json=metadata_json || CAST(:inbox_merge AS jsonb),
                        next_retry_at=NULL, last_error=NULL, updated_at=now()
                    WHERE id=:id AND status='QUEUED'
                    RETURNING *
                """), {
                    "id": head["id"],
                    "status": status,
                    "lease": max(60, lease_seconds),
                    "claim_token": claim_token,
                    "claim_owner": claim_owner,
                    "target_turn_id": target_turn_id,
                    "delivery_mode": delivery_mode,
                    "inbox_merge": json.dumps({
                        **({INBOX: claimed_metadata(inbox_run, head)} if inbox_run else {}),
                        # TASK-2773: from here this generation may reach the bridge.
                        **(claimed_generation(head) if status == STEERING else {}),
                    }),
                }).mappings().first()
                DeliveryTransitionEvents.stage(conn, row)
                if row is not None:
                    from .delivery import events
                    from .delivery.state import EventKind

                    # TASK-2480: per-attempt evidence starts at the claim.
                    events.record(conn, row["id"], int(row.get("attempt_no") or 1), EventKind.CLAIMED,
                                  {"mode": row.get("delivery_mode"), "turn_id": row.get("target_turn_id")})
                break
        return DeliveryRecord.from_mapping(row) if row else None


def _same_conversation(conn, active, target: str, payload: dict) -> bool:
    """Whether ``active`` runs in the conversation the row was sent from, if it names one."""
    selected = (payload.get("session_id") or "").strip()
    if not selected:
        return True
    if active is None:
        return False
    from .service.steer_session import owned_turn_destination

    destination = owned_turn_destination(
        conn, turn_id=active["id"], bot_id=target, user_id=active["user_id"])
    return destination is not None and destination[1] == selected


def fail_unstarted(store, conn, head, error: str, *, reason_code: str) -> None:
    """Fail a queued head that must not run.

    A recovered legacy claim may still own an open reservation. Release it
    under the caller's target lock only when the delivery and turn evidence
    prove it was never accepted or started.
    """
    if head.get("delivery_mode") == "turn" and head.get("transport_accepted_at") is None:
        from .service.turn_admission import release_reservation

        release_reservation(
            store.engine, head["turn_id"], connection=conn,
            delivery_id=head["id"], bot_id=head["target_bot_id"],
            trigger_message_id=head["user_message_id"],
        )
    DeliveryTransitionEvents.stage(conn, conn.execute(sa_text("""
        UPDATE inter_bot_deliveries SET status='FAILED',
            last_error=:error, next_retry_at=NULL, updated_at=now()
        WHERE id=:id AND status='QUEUED' RETURNING *
    """), {"id": head["id"], "error": error}).mappings().first(), reason_code=reason_code)


def settle_unprotected(store, conn, head) -> None:
    """End a private row queued with its words by an earlier version, unsent.

    A steer that may have reached its turn is never replayed as a new one: its
    own STARTED proves delivery, otherwise the outcome is reported as unknown.
    """
    from .inter_bot_delivery_steer_fence import steer_started

    if steer_started(head):
        DeliveryTransitionEvents.stage(conn, conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET status='DELIVERED', kind='ADDITION',
                delivered_at=COALESCE(delivered_at, now()), last_error=NULL,
                next_retry_at=NULL, updated_at=now()
            WHERE id=:id AND status='QUEUED' RETURNING *
        """), {"id": head["id"]}).mappings().first(), reason_code="private_steer_started")
        return
    maybe_sent = head.get("transport_accepted_at") is not None or (
        head.get("delivery_mode") == "steer" and not unsent_steer(head))
    fail_unstarted(
        store, conn, head, UNPROTECTED_STEER_MESSAGE if maybe_sent else UNPROTECTED_MESSAGE,
        reason_code="private_steer_uncertain" if maybe_sent else "private_unprotected",
    )


def settle_refused_reservation(conn, head) -> DeliveryRecord | None:
    """A consumed protocol ID is never new inference or a permanently stuck head."""
    turn = conn.execute(sa_text("""
        SELECT ended_at, status, error_text FROM turn_logs WHERE id=:id
    """), {"id": head["turn_id"]}).mappings().first()
    success = bool(turn and turn["ended_at"] is not None
                   and turn["status"] in {"ok", "completed"} and not turn["error_text"])
    error = None if success else (
        turn["error_text"] if turn and turn["ended_at"] is not None and turn["error_text"]
        else "Turn identity already consumed; recovery owns its outcome. A new delivery is required for an explicit retry."
    )
    row = conn.execute(sa_text("""
        UPDATE inter_bot_deliveries SET status=:status, last_error=:error,
            delivered_at=CASE WHEN :success THEN COALESCE(delivered_at, now()) ELSE delivered_at END,
            claim_token=NULL, claim_owner=NULL, lease_expires_at=NULL,
            next_retry_at=NULL, updated_at=now()
        WHERE id=:id AND status='QUEUED' RETURNING *
    """), {"id": head["id"], "status": "DELIVERED" if success else "FAILED",
            "success": success, "error": error}).mappings().first()
    DeliveryTransitionEvents.stage(conn, row, reason_code="terminal_reservation_refused")
    return DeliveryRecord.from_mapping(row) if row else None


def _provisional_caps(steer_capable: bool | frozenset[str]) -> frozenset[str]:
    from .steer_capabilities import ALL_STEER_CAPS, NO_STEER_CAPS

    if isinstance(steer_capable, bool):
        return ALL_STEER_CAPS if steer_capable else NO_STEER_CAPS
    return frozenset(steer_capable)
