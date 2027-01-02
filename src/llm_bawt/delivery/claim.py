"""Target-locked FIFO claim and reset precondition for durable deliveries."""
from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text as sa_text

from ..agent_context import SessionPolicy
from .settle import (
    CANCELLED, DELIVERED, DISPATCHING, FAILED, QUEUED, STEERING, settle, settle_stopped,
)
from .auto import (
    claimed_generation, hold_for_next_turn, is_auto, on_same_card, unsent_steer,
)
from .ledger import DeliveryTransitionEvents
from .record import DeliveryRecord
from .user import resolve_delivery_user
from .steer_session import run_still_starting
from .steer_only import (
    INTERRUPTS_KEY, NO_ACTIVE_RUN, UNSUPPORTED_BACKEND, is_interrupt, is_steer_only, settle_not_needed,
)
from ..maintenance_delivery import MaintenanceBarrier
from ..sessions.private_prompts import (
    PROMPT_KEY, UNPROTECTED_MESSAGE, UNPROTECTED_STEER_MESSAGE, session_is_private,
)
from ..steer_capabilities import NEXT, NOW, run_steer_caps
from ..utils.error_text import is_bad_input
from ..statuses import TURN_SUCCEEDED


# A queued row whose claim keeps raising holds its bot's whole queue. It waits
# longer after each failure, then fails with the reason so the queue moves on.
MAX_CLAIM_ERRORS = 5
CLAIM_ERROR_BACKOFF_SECONDS = 5


def note_claim_error(store, target: str, delivery_id: str, exc: Exception) -> None:
    """Count a failed claim on its row; fail the row once it has had enough."""
    from ..utils.bot_lock import lock_target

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


#: What a decision can ask for instead of ending the claim.
_PASS_HEAD = object()     # this head waits for the turn to end; try one later steer row
_BACK_TO_HEAD = object()  # that later row turned out to wait too; try another behind the head
_FROM_THE_TOP = object()  # choose again: the user's words go first, or the turn a row was sent into ended


def claim_next(
    store,
    target_bot_id: str,
    *,
    claim_owner: str,
    steer_capable: bool | frozenset[str],
    lease_seconds: int = 300,
) -> DeliveryRecord | None:
    """Atomically choose STEERING for an active steerable run or safe dispatch.

    Whether the active run can be steered is its own pinned capability
    (TASK-1243, ``steer_capabilities``). ``steer_capable`` is only what a
    run of this bot would bind now: it decides for a run not bound yet.
    A bool is the legacy form (True = every capability).
    """
    if store.engine is None:
        return None
    from .control_lane import ControlClaim
    from ..utils.bot_lock import lock_target

    target = target_bot_id.strip().lower()
    claim = None
    try:
        with store.engine.begin() as conn:
            # The one per-bot admission lock, so a claim linearizes with gate
            # activation and every other admission edge (TASK-1233).
            lock_target(conn, target)
            # TASK-1431: a control row steers its pinned run past a held head.
            # It reserves nothing; a head settled here comes back terminal.
            control = ControlClaim.claim(
                conn, target, claim_owner=claim_owner, lease_seconds=lease_seconds,
            )
            if control is not None:
                return control
            claim = _Claim(store, conn, target, claim_owner, lease_seconds,
                           _provisional_caps(steer_capable))
            return claim.run()
    except Exception as exc:
        if claim is not None and claim.working_on and is_bad_input(exc):
            note_claim_error(store, target, claim.working_on, exc)
        raise


@dataclass(frozen=True)
class _Message:
    """One locked queued row and what its sender asked for."""

    head: Mapping[str, Any]
    payload: dict
    policy: SessionPolicy
    unprotected: bool  # a private row an earlier version queued with its words
    private: bool      # never steered
    prefer_steer: bool
    steer_only: bool
    forced: frozenset  # the gates the user's Send now names


@dataclass(frozen=True)
class _Target:
    """The bot's open turns, and the one a message could steer into."""

    rows: Sequence[Mapping[str, Any]]
    busy: bool
    active: Mapping[str, Any] | None
    caps: frozenset[str]


def _payload(head) -> dict:
    return head["payload_json"] if isinstance(head["payload_json"], dict) else {}


@dataclass
class _Claim:
    """Choose the next action for one bot, inside its locked transaction.

    ``run`` picks the row, ``may_run`` drops or holds one that must not run,
    ``decide`` compares it with the bot's open turns, and ``steer`` or
    ``start`` takes it.
    """

    store: Any
    conn: Any
    target: str
    owner: str
    lease_seconds: int
    provisional_caps: frozenset[str]
    #: The row being worked on, for the caller's error count.
    working_on: str | None = None

    def run(self) -> DeliveryRecord | None:
        from .preclaim import WAITING_FOR_TURN_END, load_steer_jumper, mark_waiting
        from .gate_steer_escalation import send_now_exemption
        from .into_running_turn import restore

        restore(self.conn, self.target)
        head, exempt_owner = self.first_row()
        held = None  # TASK-1758: at most one steer row passes a held head
        while head:
            self.working_on = head["id"]
            forced = send_now_exemption(self.conn, head)
            if not self.may_run(head, exempt_owner, forced):
                return None
            step = self.decide(head, forced, jumped=held is not None)
            if step is _PASS_HEAD:
                mark_waiting(self.conn, head["id"], WAITING_FOR_TURN_END)
                held = head, exempt_owner
                head, exempt_owner = load_steer_jumper(self.conn, head, self.store.config), None
            elif step is _BACK_TO_HEAD:
                (head, exempt_owner), held = held, None
            elif step is _FROM_THE_TOP:
                (head, exempt_owner), held = self.first_row(), None
            else:
                return step
        return None

    def first_row(self) -> tuple[Mapping[str, Any] | None, str | None]:
        """The row to consider, and the hold it may pass."""
        from .preclaim import load_claim_head, load_sent_into_turn, load_user_bypass
        from .turn_gates import live_gate_for_owner
        from .user_stop_hold import hold_owner

        conn, target, config = self.conn, self.target, self.store.config
        # A user-Stop hold lets the user's own chat run ahead of the held
        # backlog; every other gate still applies to it (TASK-1327).
        if live_gate_for_owner(conn, hold_owner(target), fresh=True) is not None:
            if head := load_user_bypass(conn, target, config):
                return head, hold_owner(target)
        # TASK-1749: the user's Send now row passes the gates it names.
        head = load_user_bypass(conn, target, config, send_now=True)
        if head is None:
            head = load_sent_into_turn(conn, target, config)  # TASK-4824
        return (load_claim_head(conn, target, config) if head is None else head), None

    def may_run(self, head, exempt_owner: str | None, forced: frozenset) -> bool:
        """Whether this row may go now; one that must never run is settled here."""
        conn = self.conn
        if head["status"] != QUEUED or head["available_at"] > datetime.now(timezone.utc):
            return False
        if self.store.explicit_stop_requested(conn, head["turn_id"]):
            settle_stopped(conn, head["id"], head["turn_id"], expect=QUEUED)
            return False
        if self.cancel_unneeded(head):
            return False
        from .into_running_turn import goes_into_open_turn
        from .live_call_hold import WAITING_FOR_CALL, waits_for_call
        from .preclaim import mark_waiting
        from .turn_gates import GateActor, gate_blocks

        if not forced and waits_for_call(head) and not goes_into_open_turn(conn, head):
            # The user's own words would have headed the queue, so none wait.
            mark_waiting(conn, head["id"], WAITING_FOR_CALL)
            return False
        if gate_blocks(conn, self.target, GateActor("delivery_claim", head["turn_id"]),
                       exclude_owner_id=exempt_owner, exclude_gate_ids=forced) is not None:
            # A live system gate holds the head: it stays QUEUED with no
            # attempt spent and nothing written, and the target's FIFO
            # waits behind it. The first sweep after release claims it.
            # An explicit Stop above still settles under a gate.
            return False
        from ..service.session_lifecycle.recovery import NewSessionRecovery

        if NewSessionRecovery.refuse_accepted_replay(conn, head):
            return False
        if (head.get("metadata_json") or {}).get("new_session_intent"):
            from ..service.session_lifecycle.lifecycle import NewSessionLifecycle

            return not NewSessionLifecycle.skip_stale_claim(conn, head)
        return True

    def cancel_unneeded(self, head) -> bool:
        """Cancel an automatic row whose reason to run is gone; True when it was."""
        from ..service.approval_fanout import claim_fence
        from .house_continuation import claim_fence as house_move_fence

        # TASK-1661: an approval notice whose approver lost eligibility (or
        # whose card was decided) since enqueue is cancelled, not run.
        reason, code = claim_fence(self.conn, head), "approval_fenced"
        if reason is None:
            # TASK-3935: so is a house move's follow-up after a Stop, or
            # once another message already started the next turn.
            reason = house_move_fence(self.conn, head, stop_requested=self.store.explicit_stop_requested)
            code = "house_move_not_needed"
        if reason is None:
            return False
        cancelled = settle(self.conn, head["id"], CANCELLED, expect=QUEUED, error=reason, reason_code=code)
        if cancelled is not None:
            # TASK-2142: a requeued notice's re-armed row must not outlive it.
            from ..service.turn_terminal_reservations import interrupt_protocol_reservation
            interrupt_protocol_reservation(
                self.conn, cancelled["turn_id"], audit={"cause": reason, "by": "delivery_cancelled"})
        return True

    def decide(self, head, forced: frozenset, *, jumped: bool):
        """Settle, hold, steer or start one row that may run."""
        from .into_running_turn import BEFORE_KEY, SENT_INTO_TURN_KEY, restore, take_along

        conn = self.conn
        message = self.read(head, forced)
        if message.unprotected and not (
            head.get("delivery_mode") == "turn" and head.get("transport_accepted_at") is not None
        ):
            settle_unprotected(self.store, conn, head)
            return None
        target = self.look_at_target(head)
        sent_into = message.payload.get(SENT_INTO_TURN_KEY) if BEFORE_KEY in message.payload else None
        if sent_into and (target.active is None or target.active["id"] != sent_into) and restore(conn, self.target):
            return _FROM_THE_TOP  # it ended during this claim: a live call holds the row again
        if self.auto_row_waits(message, target):
            converted = hold_for_next_turn(conn, head)
            if converted is None:
                return None
            if jumped:
                # It may not pass the held head as a wait row; look
                # for another jumper behind it instead.
                return _BACK_TO_HEAD
            head = converted
            message = replace(message, head=head, payload=_payload(head), prefer_steer=False)
        can_steer, prefer_steer = self.steer_choice(message, target)
        if message.steer_only and not can_steer:
            # TASK-1431: nothing here can be steered, so the row is not
            # needed; it never waits for or starts a turn.
            return settle_not_needed(conn, head["id"], UNSUPPORTED_BACKEND)
        try:
            user_id = resolve_delivery_user(self.store.config, message.payload.get("user"), connection=conn)
        except ValueError as exc:
            fail_unstarted(self.store, conn, head, str(exc), reason_code="user_unresolved")
            return None
        if any(str(row.get("user_id") or "") != user_id for row in target.rows):
            return None
        if target.busy and message.policy != SessionPolicy.CONTINUE:
            # Reset is an ordered precondition, never an interrupt. Wait until
            # the authoritative active turn ends; do not steer or rotate under it.
            return None
        if head.get("delivery_mode") == "steer" and head.get("target_turn_id") and prefer_steer:
            # A steer RPC may have reached the bridge even if the app timed
            # out before seeing its result. Always retry the SAME deterministic
            # RPC/message against the SAME turn until it proves not accepted;
            # only then may the dispatcher clear steer intent for idle fallback.
            return self.steer(head, head["target_turn_id"])
        if MaintenanceBarrier(conn, self.target).prepare(head) is not None:
            return None
        if not target.busy:
            if message.steer_only:
                # Idle target: a steer_only row settles as not needed under this
                # lock, with no reservation and no fallback turn (TASK-1431).
                return settle_not_needed(conn, head["id"], NO_ACTIVE_RUN)
            return self.start(message, user_id)
        if target.active is None:
            # Reserved by another producer, or ambiguous open rows.
            return None
        if head.get("delivery_mode") == "steer_rejected" and target.active["id"] == head.get("target_turn_id"):
            # This exact active row definitively rejected the deterministic
            # steer RPC. Wait for it to end rather than hot-looping or
            # starting an overlapping fallback turn. A newer active row
            # may still be steered on the next claim. Another sender's
            # steer needn't wait with it (TASK-4933).
            return _PASS_HEAD if can_steer and not jumped else None
        interrupt = is_interrupt(message.payload)
        if can_steer and prefer_steer:
            from ..service.approval_fanout import claim_fence

            # TASK-5186: everything else waiting goes into that turn with it.
            if take_along(conn, self.target, turn_id=target.active["id"], user_id=user_id,
                          config=self.store.config, fence=claim_fence, lead=head):
                return _FROM_THE_TOP
            return self.steer(head, target.active["id"],
                              interrupts=NOW in target.caps if interrupt else None)
        if interrupt and not can_steer:
            from .preclaim import WAITING_FOR_TURN_END, mark_waiting

            mark_waiting(conn, head["id"], WAITING_FOR_TURN_END)
        # TASK-1758: this head waits for the turn to end; a later steer row may
        # still steer into that run.
        return _PASS_HEAD if can_steer and not jumped else None

    def read(self, head, forced: frozenset) -> _Message:
        payload = _payload(head)
        # TASK-3968: the session decides, not the marker: an earlier
        # version queued private rows with their words and no marker.
        unprotected = PROMPT_KEY not in payload and session_is_private(self.conn, payload.get("session_id"))
        private = unprotected or PROMPT_KEY in payload
        return _Message(
            head=head, payload=payload,
            policy=SessionPolicy(head.get("session_policy") or SessionPolicy.CONTINUE.value),
            unprotected=unprotected, private=private,
            prefer_steer=bool(payload.get("prefer_steer", True)) and not private,
            steer_only=is_steer_only(payload), forced=forced,
        )

    def look_at_target(self, head) -> _Target:
        """Same classified view save_turn admits against (TASK-1082).

        Only an unambiguous executing row is a steer target; a fenced
        reservation or several open rows fail closed (wait), never "newest row
        wins".
        """
        from .turn_admission import classify_target

        state = classify_target(self.conn, self.target, exclude_turn_id=head["turn_id"])
        active = state.executing
        if active is None and state.kind == "reserved" and len(state.rows) == 1:
            # TASK-1067: a fallback reservation whose own delivery the target
            # already accepted is a committed start, not an idle fence. Later
            # deliveries steer into it (the bridge answers "not ready" until
            # the run registers) instead of queueing behind it.
            committed = self.conn.execute(sa_text("""
                SELECT 1 FROM inter_bot_deliveries
                WHERE turn_id=:turn_id AND status='DISPATCHING'
                  AND transport_accepted_at IS NOT NULL
            """), {"turn_id": state.rows[0]["id"]}).first()
            if committed:
                active = state.rows[0]
        # TASK-1243: the active run's own pinned capability decides; the
        # bot's current answer only stands in for a run not bound yet.
        caps = self.provisional_caps if active is None else run_steer_caps(
            backend=active.get("agent_backend"), caps=active.get("agent_steer_caps"),
            provisional=self.provisional_caps,
        )
        return _Target(rows=state.rows, busy=not state.idle, active=active, caps=caps)

    def auto_row_waits(self, message: _Message, target: _Target) -> bool:
        """TASK-2773: an auto row steers only a turn on its own card.

        Otherwise it waits for that turn to end, for good. A possibly-sent
        steer generation keeps its pinned target.
        """
        head = message.head
        return (target.busy and target.active is not None and is_auto(message.payload)
                and (head.get("delivery_mode") != "steer" or unsent_steer(head))
                and not on_same_card(self.conn, target.active, head.get("task_id"), message.payload))

    def steer_choice(self, message: _Message, target: _Target) -> tuple[bool, bool]:
        """Whether the running turn can take this row, and whether the row wants that."""
        head, payload, active = message.head, message.payload, target.active
        from .images import steer_takes_attachments

        can_steer, prefer_steer = NEXT in target.caps, message.prefer_steer
        # TASK-3718, TASK-5031: images ride only a run that takes them.
        if payload.get("voice_input"):
            can_steer = (can_steer and steer_takes_attachments(payload, target.caps)
                         and self.ready_in_own_conversation(active, payload))
        elif (payload.get("user_text_steer") and prefer_steer
              and not (head.get("delivery_mode") == "steer" and head.get("target_turn_id"))):
            # A pinned steer generation keeps its retry (see ``decide``);
            # only an unsent row is fenced here.
            # TASK-3406: queued user text steers only a ready run in its
            # own conversation; otherwise it is an ordinary wait row
            # (later rows may still jump it, as before).
            can_steer = can_steer and steer_takes_attachments(payload, target.caps)
            prefer_steer = can_steer and self.ready_in_own_conversation(active, payload)
            if NEXT in target.caps and run_still_starting(target, payload.get("user")):
                # TASK-4807: it may join once the run is bound, and until then
                # nothing behind it may jump into that run first.
                return False, False
            if target.busy and not prefer_steer:
                # Record it as a wait row, so the jumper fence (TASK-1803/
                # 3257) treats it exactly like any other turn-end wait.
                self.conn.execute(sa_text("""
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
            bool(message.forced) and NOW in target.caps and not message.private
            and _same_conversation(self.conn, active, self.target, payload)
        )
        return can_steer, prefer_steer

    def ready_in_own_conversation(self, active, payload: dict) -> bool:
        from .steer_session import voice_steer_target_ready

        return voice_steer_target_ready(
            self.conn, active, bot_id=self.target, user_id=payload.get("user"),
            session_id=payload.get("session_id"),
        )

    def start(self, message: _Message, user_id: str) -> DeliveryRecord | None:
        """Reserve the row's own turn on an idle bot, then take the row."""
        from . import batch
        from .gate_steer_escalation import roster_send_now_turn
        from ..service.session_lifecycle.lifecycle import NewSessionLifecycle
        from .turn_admission import private_reservation, write_reservation

        conn, head = self.conn, message.head
        preparation = conn.begin_nested()
        payload, _, _ = NewSessionLifecycle.rotate_delivery_claim(
            conn, head=head, payload=message.payload, target_bot_id=self.target, user_id=user_id,
        )
        NewSessionLifecycle.bind_wait_predecessor(conn, head, bot_id=self.target, user_id=user_id)
        user_prompt = head["message"]
        # TASK-1252 S1: an idle bot with batching on drains the plain rows
        # behind this head in the same turn. The head keeps owning it.
        if not message.forced and batch.enabled(conn, self.target):
            followers = batch.take_followers(
                conn, head, user_id=user_id, config=self.store.config)
            if followers:
                payload, user_prompt = batch.attach(conn, head, followers, payload)
        assistant_message_id = payload.get("assistant_message_id")
        if message.unprotected:
            # A turn its bridge already accepted: reattach to that run
            # without writing the words again.
            user_prompt, payload = "", private_reservation(payload)
        if not write_reservation(
            conn, turn_id=head["turn_id"], bot_id=self.target, user_id=user_id,
            user_prompt=user_prompt, request_json=payload,
            trigger_message_id=head["user_message_id"], assistant_message_id=assistant_message_id,
        ):
            # Undo preparation, but settle the unusable queue head
            # in the outer transaction so it cannot wedge later work.
            preparation.rollback()
            return settle_refused_reservation(conn, head)
        preparation.commit()
        if message.forced:
            roster_send_now_turn(conn, bot_id=self.target, turn_id=head["turn_id"],
                                 delivery_id=head["id"], gate_ids=message.forced)
        return self.take(head, DISPATCHING, kind="START", mode="turn", target_turn_id=head["turn_id"])

    def steer(self, head, target_turn_id: str, *, interrupts: bool | None = None) -> DeliveryRecord | None:
        """``interrupts`` is set when an interrupt row picks a turn; its retries keep it."""
        # TASK-2773: from here this generation may reach the bridge.
        metadata = claimed_generation(head)
        if interrupts is not None:
            metadata[INTERRUPTS_KEY] = interrupts
        return self.take(head, STEERING, kind="ADDITION", mode="steer", target_turn_id=target_turn_id,
                         metadata=metadata)

    def take(self, head, status: str, *, kind: str, mode: str, target_turn_id: str,
             metadata: dict | None = None) -> DeliveryRecord | None:
        """Give the row to this worker under a new claim and lease."""
        row = self.conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET
                status=:status, attempt_count=attempt_count+1,
                dispatch_started_at=now(),
                lease_expires_at=now() + (:lease * interval '1 second'),
                claim_token=:claim_token, claim_owner=:claim_owner,
                target_turn_id=:target_turn_id, delivery_mode=:mode, kind=:kind,
                metadata_json=metadata_json || CAST(:metadata AS jsonb),
                next_retry_at=NULL, last_error=NULL, updated_at=now()
            WHERE id=:id AND status='QUEUED'
            RETURNING *
        """), {
            "id": head["id"], "status": status, "kind": kind, "mode": mode,
            "lease": max(60, self.lease_seconds), "target_turn_id": target_turn_id,
            "claim_token": f"claim-{uuid.uuid4().hex}", "claim_owner": self.owner,
            "metadata": json.dumps(metadata or {}),
        }).mappings().first()
        DeliveryTransitionEvents.stage(self.conn, row)
        if row is None:
            return None
        from . import events
        from .state import EventKind

        # TASK-2480: per-attempt evidence starts at the claim.
        events.record(self.conn, row["id"], int(row.get("attempt_no") or 1), EventKind.CLAIMED,
                      {"mode": mode, "turn_id": target_turn_id})
        return DeliveryRecord.from_mapping(row)


def _same_conversation(conn, active, target: str, payload: dict) -> bool:
    """Whether ``active`` runs in the conversation the row was sent from, if it names one."""
    selected = (payload.get("session_id") or "").strip()
    if not selected:
        return True
    if active is None:
        return False
    from .steer_session import owned_turn_destination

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
        from .turn_admission import release_reservation

        release_reservation(
            store.engine, head["turn_id"], connection=conn,
            delivery_id=head["id"], bot_id=head["target_bot_id"],
            trigger_message_id=head["user_message_id"],
        )
    settle(conn, head["id"], FAILED, expect=QUEUED, error=error, reason_code=reason_code)


def settle_unprotected(store, conn, head) -> None:
    """End a private row queued with its words by an earlier version, unsent.

    A steer that may have reached its turn is never replayed as a new one: its
    own STARTED proves delivery, otherwise the outcome is reported as unknown.
    """
    from .steer_fence import steer_started

    if steer_started(head):
        settle(conn, head["id"], DELIVERED, expect=QUEUED, error=None, kind="ADDITION",
               reason_code="private_steer_started")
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
                   and turn["status"] in TURN_SUCCEEDED and not turn["error_text"])
    error = None if success else (
        turn["error_text"] if turn and turn["ended_at"] is not None and turn["error_text"]
        else "Turn identity already consumed; recovery owns its outcome. A new delivery is required for an explicit retry."
    )
    row = settle(conn, head["id"], DELIVERED if success else FAILED, expect=QUEUED, error=error,
                 reason_code="terminal_reservation_refused")
    return DeliveryRecord.from_mapping(row) if row else None


def _provisional_caps(steer_capable: bool | frozenset[str]) -> frozenset[str]:
    from ..steer_capabilities import ALL_STEER_CAPS, NO_STEER_CAPS

    if isinstance(steer_capable, bool):
        return ALL_STEER_CAPS if steer_capable else NO_STEER_CAPS
    return frozenset(steer_capable)
