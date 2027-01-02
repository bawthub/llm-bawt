"""FIFO head loading and optional producer gates, before any turn reservation.

Lock order is target advisory lock (owned by caller), ScheduledJob, then
inter_bot_deliveries. Never lock a delivery and subsequently its schedule.
Ordinary callbacks have no prompt origin and retain their existing semantics.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import text
from sqlmodel import Session, select

from ..bot_identities import SYSTEM_BOT_ID
from .settle import CANCELLED, DELIVERED, FAILED, QUEUED, settle
from ..statuses import TURN_SUCCEEDED


# A DISPATCHING row whose fallback turn the target accepted and has not ended:
# already delivered in order, so it neither heads the queue nor fences a jump.
_ACCEPTED_OPEN_DISPATCH = """
    ((d.status='DISPATCHING'
    AND d.transport_accepted_at IS NOT NULL
    AND EXISTS (
        SELECT 1 FROM turn_logs t
        WHERE t.id=d.turn_id AND t.ended_at IS NULL
    ))
    -- TASK-2480: an accepted bot steer waits STEERING (claim released) for
    -- its STARTED; like an accepted dispatch it no longer holds the head
    -- while the run it was steered into is open.
    OR (d.status='STEERING' AND d.kind='ADDITION' AND d.claim_token IS NULL
    AND d.transport_accepted_at IS NOT NULL
    AND EXISTS (
        SELECT 1 FROM turn_logs t
        WHERE t.id=d.target_turn_id AND t.ended_at IS NULL
    )))
"""


# A follower has been accepted exactly when its still-running head has.
_ACCEPTED_BATCH_FOLLOWER = """
    d.delivery_mode='batched' AND EXISTS (
        SELECT 1 FROM inter_bot_deliveries h
        WHERE h.id=d.batch_head_id AND h.status='DISPATCHING'
          AND h.transport_accepted_at IS NOT NULL
          AND EXISTS (SELECT 1 FROM turn_logs t
                      WHERE t.id=h.turn_id AND t.ended_at IS NULL))
"""


# A QUEUED row that still holds the target's open turn (TASK-3830): lease
# recovery requeued it after an app restart so its next claim reattaches to the
# run. Only that claim can free the target, so nothing may be tried before it.
_HOLDS_OPEN_TURN = """
    (d.status='QUEUED' AND EXISTS (
        SELECT 1 FROM turn_logs t
        WHERE t.id=d.turn_id AND t.ended_at IS NULL
    ))
"""


def head_candidate(conn, target: str):
    """The target's FIFO head row, unlocked; None when the lane is empty.

    The one definition of "head" (``load_claim_head`` locks and vetoes this
    row; ``deliveries.queue`` health reads it, TASK-1458). The queue page sorts
    its waiting rows by the same ``HEAD_ORDER``.

    TASK-3257: not plain FIFO. Claimed work (STEERING/DISPATCHING) still
    heads, then a requeued row that holds the target's open turn (TASK-3830);
    among ready QUEUED rows an ops resume notice goes first, then the
    user's own chat, then everything else, each class in ordinal order. After
    a restart the user's messages waited minutes behind bot deliveries and the
    resume notice arrived after the bot had already moved on.
    """
    order = "d.ordinal ASC"
    if conn.dialect.name == "postgresql":
        order = HEAD_ORDER
    return conn.execute(text(f"""
        SELECT d.* FROM inter_bot_deliveries d
        WHERE d.target_bot_id=:target AND d.lane='normal'
          AND d.status IN ('QUEUED','STEERING','DISPATCHING')
          AND NOT ({_ACCEPTED_OPEN_DISPATCH})
          AND d.delivery_mode IS DISTINCT FROM 'batched'
        ORDER BY {order} LIMIT 1
    """), {"target": target}).mappings().first()


# What a user typed or said to the bot, not a schedule of theirs.
_USER_CHAT = """
    (d.author_entity_type = 'user' AND d.metadata_json->'prompt_schedule' IS NULL
     AND (d.metadata_json->'ordinary_chat' IS NOT NULL
          OR d.metadata_json->'maintenance_user_queue' IS NOT NULL))
"""


def _behind_own_retry(row: str, only: str = "") -> str:
    """An older message of the same user is waiting for its retry (TASK-4933).

    A steer refused as the reply ended, say. ``row`` must not be answered
    before it. ``only`` narrows which older messages (alias ``e``) count.
    """
    return f"""EXISTS (
        SELECT 1 FROM inter_bot_deliveries e
        WHERE e.target_bot_id={row}.target_bot_id AND e.lane='normal' AND e.status='QUEUED'
          AND e.ordinal < {row}.ordinal AND e.available_at > CURRENT_TIMESTAMP
          AND e.author_entity_id IS NOT DISTINCT FROM {row}.author_entity_id
          AND {_USER_CHAT.replace('d.', 'e.')} {only}
    )"""


# Head priority (TASK-3257): claimed work, then the open turn's own requeued row
# (TASK-3830), then a ready ops resume, then the user's ready chat, then what
# their Send now let past a live call (TASK-4824), then the rest.
# A delayed row keeps its plain place, and its author's newer chat stays behind it.
_PRIORITY = f"""CASE
    WHEN d.status <> 'QUEUED' THEN 0
    WHEN {_HOLDS_OPEN_TURN} THEN 1
    WHEN d.available_at > CURRENT_TIMESTAMP THEN 5
    WHEN d.message_kind = 'OPS_RESUME' THEN 2
    WHEN {_USER_CHAT} THEN CASE WHEN {_behind_own_retry('d')} THEN 5 ELSE 3 END
    WHEN d.metadata_json->'passes_call' IS NOT NULL THEN 4
    ELSE 5 END"""
HEAD_ORDER = f"{_PRIORITY}, d.ordinal ASC"


def user_bypass_candidate(conn, target: str, *, send_now: bool = False):
    """The ready user chat row a user-Stop hold would let run ahead, unlocked.

    PostgreSQL only (``clock_timestamp``); callers ask only under a live hold,
    which exists only there. See ``load_user_bypass`` for the rule.
    ``send_now`` asks only for a row the user forced past a gate (TASK-1749).
    """
    forced = "AND c.metadata_json->'send_now' IS NOT NULL" if send_now else ""
    # A Send now passes the user's own waiting messages, except another Send now.
    behind = _behind_own_retry("c", forced.replace("c.", "e."))
    return conn.execute(text(f"""
        SELECT c.* FROM inter_bot_deliveries c
        WHERE c.target_bot_id=:target AND c.status='QUEUED' AND c.lane='normal'
          AND c.author_entity_type='user'
          AND c.metadata_json->'ordinary_chat' IS NOT NULL
          AND c.metadata_json->'prompt_schedule' IS NULL
          AND c.available_at <= clock_timestamp() {forced}
          AND NOT {behind}
          AND NOT EXISTS (
              SELECT 1 FROM inter_bot_deliveries d
              WHERE d.target_bot_id=:target AND d.lane='normal'
                AND d.status IN ('STEERING','DISPATCHING')
                AND NOT ({_ACCEPTED_OPEN_DISPATCH})
                AND NOT ({_ACCEPTED_BATCH_FOLLOWER})
          )
          AND NOT EXISTS (
              SELECT 1 FROM inter_bot_deliveries d
              WHERE d.target_bot_id=:target AND d.lane='normal'
                AND d.id <> c.id AND {_HOLDS_OPEN_TURN}
          )
        ORDER BY c.ordinal ASC LIMIT 1
    """), {"target": target}).mappings().first()


def load_user_bypass(conn, target: str, config, *, send_now: bool = False):
    """The user's own chat row a user-Stop hold lets through, locked; else None.

    TASK-1327: under a live ``user_stop:<target>`` gate (the caller checked it
    under the target lock) the earliest ready QUEUED row the user authored as
    ordinary chat may run ahead of the held backlog. Claimed work is never
    jumped: no bypass while any STEERING row or in-flight DISPATCHING row
    (``load_claim_head``'s own definition) exists for the target, nor while a
    requeued row still holds the target's open turn (TASK-3830). The row gets
    the same route veto a head gets. ``send_now`` (TASK-1749) applies the same
    rule to a row the user forced past a live system gate.
    """
    return _lock_queued(conn, user_bypass_candidate(conn, target, send_now=send_now), config)


def _lock_queued(conn, candidate, config):
    """Lock a row chosen out of order, with the same route veto a head gets; None if it moved on."""
    if not candidate:
        return None
    head = _lock_delivery(conn, candidate["id"])
    if not head or head["status"] != "QUEUED":
        return None
    meta = head.get("metadata_json") or {}
    if isinstance(meta, str):
        meta = json.loads(meta)
    if meta.get("message_route"):
        from ..route_dispatch_gate import check_route_claim

        return check_route_claim(conn, head, config)
    return head


# No claimed work is on its way to the target: one steer or start at a time.
_NOTHING_IN_FLIGHT = f"""NOT EXISTS (
              SELECT 1 FROM inter_bot_deliveries f
              WHERE f.target_bot_id=d.target_bot_id AND f.lane='normal'
                AND f.status IN ('STEERING','DISPATCHING')
                AND NOT ({_ACCEPTED_OPEN_DISPATCH.replace('d.', 'f.')})
                AND NOT ({_ACCEPTED_BATCH_FOLLOWER.replace('d.', 'f.')})
          )"""


# An older message of the same sender waits for its retry, or turn ``t`` refused
# it: one going along stays behind it (TASK-5186). BawtHub's notices are
# unrelated, and so is one for another conversation (none named: this one).
_BEHIND_ITS_SENDER = f"""EXISTS (
    SELECT 1 FROM inter_bot_deliveries e
    WHERE e.target_bot_id=d.target_bot_id AND e.lane='normal' AND e.status='QUEUED' AND e.ordinal < d.ordinal
      AND e.sender_bot_id IS NOT DISTINCT FROM d.sender_bot_id AND e.sender_bot_id <> '{SYSTEM_BOT_ID}'
      AND e.author_entity_type IS NOT DISTINCT FROM d.author_entity_type
      AND e.author_entity_id IS NOT DISTINCT FROM d.author_entity_id
      AND COALESCE(e.payload_json->>'session_id', d.payload_json->>'sent_into_session')
          IS NOT DISTINCT FROM d.payload_json->>'sent_into_session'
      AND (e.available_at > CURRENT_TIMESTAMP OR (e.delivery_mode='steer_rejected' AND e.target_turn_id=t.id)))"""


def load_sent_into_turn(conn, target: str, config):
    """The next row to go into the turn still running, locked; else None.

    One the user's Send now put there, or one going along with another message
    (TASK-5186, :mod:`.into_running_turn`), the user's own words first. A bot's
    goes along only once another message was accepted into that turn.

    TASK-4895: so does the user's Interrupt now, into whichever turn is running.
    TASK-4824: the user chose this message, so it passes whatever is queued
    before it, their own earlier messages included. Only for the turn they
    chose it for, and not once that run refused it: then it keeps its place.
    During a live call an interrupt goes only if it is the user's own.
    """
    if conn.dialect.name != "postgresql":
        return None
    from .into_running_turn import ALREADY_IN, BEFORE_KEY, GOES_AFTER_KEY, SENT_INTO_TURN_KEY, mark
    from .live_call_hold import held

    after = f"d.payload_json->>'{GOES_AFTER_KEY}'"
    users_only = ("AND (d.author_entity_type='user' OR d.metadata_json->'passes_call' IS NOT NULL"
                  " OR t.id = d.payload_json->>'sent_into_turn')" if held(target) else "")
    candidate = conn.execute(text(f"""
        SELECT d.* FROM inter_bot_deliveries d
        JOIN turn_logs t ON t.bot_id = d.target_bot_id AND t.ended_at IS NULL
          AND ((t.id = d.payload_json->>'sent_into_turn' AND (
                    {after} IS NULL OR (NOT {_BEHIND_ITS_SENDER} AND (
                        {after} = '{ALREADY_IN}' OR d.author_entity_type='user' OR EXISTS (
                            SELECT 1 FROM inter_bot_deliveries w
                            WHERE w.target_bot_id=d.target_bot_id AND w.target_turn_id=t.id AND w.id <> d.id
                              AND w.delivery_mode='steer'
                              AND w.transport_accepted_at >= CAST({after} AS timestamptz))))))
               OR (d.payload_json->>'interrupt' = 'true' AND t.lane = 'main' AND t.id <> d.turn_id))
        WHERE d.target_bot_id=:target AND d.lane='normal' AND d.status='QUEUED'
          AND d.available_at <= CURRENT_TIMESTAMP {users_only}
          AND (COALESCE(d.payload_json->>'prefer_steer', 'true') <> 'false'
               OR (t.id = d.payload_json->>'sent_into_turn' AND {after} IS NOT NULL))
          AND NOT (d.delivery_mode IS NOT DISTINCT FROM 'steer_rejected' AND d.target_turn_id = t.id)
          AND {_NOTHING_IN_FLIGHT}
          AND NOT EXISTS (
              SELECT 1 FROM inter_bot_deliveries h
              WHERE h.target_bot_id=d.target_bot_id AND h.lane='normal'
                AND h.id <> d.id AND {_HOLDS_OPEN_TURN.replace('d.', 'h.')}
          )
        ORDER BY (d.author_entity_type='user') DESC, d.ordinal ASC LIMIT 1
    """), {"target": target}).mappings().first()
    head = _lock_queued(conn, candidate, config)
    if head and GOES_AFTER_KEY in head["payload_json"] and BEFORE_KEY not in head["payload_json"]:
        return mark(conn, head, head["payload_json"][SENT_INTO_TURN_KEY],
                    own=head.get("author_entity_type") == "user")
    return head


def load_claim_head(conn, target: str, config):
    """Return the locked FIFO head, or None if its producer vetoed dispatch.

    A DISPATCHING delivery whose fallback turn the target has accepted and not
    yet ended is already delivered in order (it is that turn's trigger). It no
    longer heads the queue, so the next delivery may steer into the very turn it
    started instead of waiting for it to end (TASK-1067). Before acceptance, or
    once the turn has ended, it still blocks until marked terminal.
    """
    candidate = head_candidate(conn, target)
    if not candidate:
        return None
    meta = candidate.get("metadata_json") or {}
    if isinstance(meta, str):
        meta = json.loads(meta)
    origin = meta.get("prompt_schedule")
    if not origin:
        head = _lock_delivery(conn, candidate["id"])
        if head and meta.get("message_route"):
            from ..route_dispatch_gate import check_route_claim

            return check_route_claim(conn, head, config)
        return head

    from ..service.scheduled_prompts.models import PromptOccurrence, PromptSchedule
    from ..service.scheduled_prompts.delivery_state import gate_reason, receipt, schedule_author, transition
    from ..service.scheduler import ScheduledJob, JobRun

    # Origin metadata is only a hint; validate against the immutable outbox.
    with Session(bind=conn) as session:
        job = session.exec(select(ScheduledJob).where(
            ScheduledJob.id == origin.get("schedule_id")
        ).with_for_update()).first()
        head = _lock_delivery(conn, candidate["id"])
        if not head or head["status"] != "QUEUED":
            return head
        # Accepted recovery must keep its logical RPC, even past pause/deadline.
        if head.get("transport_accepted_at") is not None:
            terminal = conn.execute(text("""
                SELECT status, ended_at, error_text FROM turn_logs WHERE id=:id
            """), {"id": head["turn_id"]}).mappings().first()
            if terminal and terminal["ended_at"] is not None:
                succeeded = terminal["status"] in TURN_SUCCEEDED and not terminal["error_text"]
                settle(conn, head["id"], DELIVERED if succeeded else FAILED, expect=QUEUED,
                       error=None if succeeded else
                       terminal["error_text"] or "Target turn ended unsuccessfully",
                       reason_code="accepted_turn_ended")
                return None
            return head
        occurrence = session.get(PromptOccurrence, origin.get("occurrence_id"))
        schedule = session.get(PromptSchedule, job.id) if job else None
        run = session.get(JobRun, occurrence.run_id) if occurrence else None
        payload = head["payload_json"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        author = schedule_author(occurrence.snapshot_json) if occurrence else None
        valid = bool(job and schedule and occurrence and run
                     and occurrence.job_id == job.id
                     and head["author_entity_type"] == author.entity_type
                     and head["author_entity_id"] == author.entity_id
                     and head["target_bot_id"] == occurrence.snapshot_json["bot_id"]
                     and head["idempotency_key"] == f"schedule:{job.id}:occurrence:{occurrence.occurrence_key}"
                     and payload.get("session_id") == occurrence.session_id
                     and payload.get("user") == occurrence.snapshot_json["owner_user_id"]
                     and payload.get("bot_id") == occurrence.snapshot_json["bot_id"]
                     and payload.get("messages") == [{"role": "user", "content": occurrence.snapshot_json["prompt"]}]
                     and payload.get("augment_memory") == occurrence.snapshot_json["augment_memory"]
                     and payload.get("prefer_steer") is False
                     and head.get("session_policy", "continue") == "continue")
        now = datetime.now(timezone.utc)
        reason = gate_reason(job, schedule, occurrence, run, now) if valid else (
            "failed", "Scheduled delivery has no matching immutable outbox")
        if valid and reason is None and occurrence.snapshot_json.get("target_mode") == "auto":
            from ..route_dispatch_gate import route_opted_in

            if not route_opted_in(conn, occurrence.snapshot_json["owner_user_id"], head["target_bot_id"]):
                reason = "cancelled", "Automatic routing opt-in revoked before acceptance"
        if valid and reason is None:
            from types import SimpleNamespace
            from .prompt_capabilities import (
                CHAT_EXECUTION, prompt_target_is_chat, resolve_prompt_target,
            )
            try:
                bound = receipt(run).get("actual_model")
                if not bound or payload.get("model") != bound:
                    raise ValueError("Scheduled delivery has no bound model")
                target_service = SimpleNamespace(config=config)
                chat = occurrence.snapshot_json.get("execution") == CHAT_EXECUTION
                if chat != prompt_target_is_chat(target_service, occurrence.snapshot_json["bot_id"]):
                    # Never switch isolation semantics between prepare and accept.
                    raise ValueError("Scheduled target bot changed kind since it was prepared")
                resolve_prompt_target(target_service,
                                      occurrence.snapshot_json["bot_id"], bound,
                                      occurrence.snapshot_json["owner_user_id"])
                if chat or occurrence.snapshot_json.get("card_session") == "current":
                    # A chat turn runs in the owner's active conversation; the
                    # immutable request above already pins user, bot and model.
                    # TASK-3261: so does an unpinned card wake-up, whose session
                    # dispatch resolves under the target lock.
                    if occurrence.session_id is not None or payload.get("session_id") is not None:
                        raise ValueError("Unpinned scheduled delivery must not carry a thread")
                    owned = True
                else:
                    # TASK-3261: a card-routed wake-up (marker set server-side at
                    # prepare) may run in the owner's active session for that card.
                    card = bool(occurrence.snapshot_json.get("card_session"))
                    owned = conn.execute(text("""
                        SELECT id FROM sessions WHERE id=:id AND bot_id=:bot
                          AND user_id=:owner
                          AND (status='archived' OR (:card AND status='active'))
                    """), {"id": occurrence.session_id, "bot": head["target_bot_id"],
                           "card": card,
                           "owner": occurrence.snapshot_json["owner_user_id"]}).first()
                if not owned:
                    raise ValueError("Automation thread is missing, deleted, or active")
            except ValueError as exc:
                reason = "failed", str(exc)
        if reason:
            settle(conn, head["id"], FAILED if reason[0] == "failed" else CANCELLED, expect=QUEUED,
                   unaccepted=True, error=reason[1], reason_code="schedule_gate")
            conn.execute(text(
                "DELETE FROM turn_logs WHERE id=:id AND status='reserved'"
            ), {"id": head["turn_id"]})
            if valid:
                occurrence.delivery_id = head["id"]
                transition(session, job, schedule, occurrence, run, reason[0], now,
                           error=reason[1])
                session.flush()
            return None
        return head


def load_steer_jumper(conn, held_head, config):
    """The earliest later row that may steer past a held head, locked; else None.

    TASK-1758: a QUEUED head that must wait for the target's running turn to
    end (``prefer_steer`` false) must not hold back later rows that only ask
    to steer into that run. A steer lands mid-turn, ahead of anything queued
    for a turn, so letting it pass reorders nothing a sender relies on.
    Wait-for-turn-end rows never pass each other: they keep FIFO order. Only
    plain ready ``continue`` rows qualify (a prompt-schedule row or a reset is
    a turn of its own); the caller runs every claim check on the result.
    A steer also passes its own author's earlier wait-for-turn-end rows
    (TASK-1803): a sender that queued a message for after the turn and then
    asks to steer wants the steer now; holding it made one idle-only
    broadcast silence that sender's every steer for a whole running turn.
    This is a deliberate priority choice, revising the TASK-1758 same-author
    fence (review DESIGN r1 B1). That fence still holds for the author's other
    earlier rows (a reset, a scheduled prompt, a delayed steer), and no row
    passes while a steer or an unaccepted dispatch is in flight, so one pass
    happens at a time. While the user is on a live call only their own rows
    and what they sent on during it may pass (TASK-4807, TASK-4824).
    A head the open run refused to take is passed the same way (TASK-4933).
    """
    from .live_call_hold import held

    users_only = ("AND (d.author_entity_type='user' OR d.metadata_json->'passes_call' IS NOT NULL)"
                  if held(held_head["target_bot_id"]) else "")
    candidate = conn.execute(text(f"""
        SELECT d.* FROM inter_bot_deliveries d
        WHERE d.target_bot_id=:target AND d.lane='normal' AND d.status='QUEUED'
          AND d.ordinal > :ordinal AND d.available_at <= CURRENT_TIMESTAMP {users_only}
          AND COALESCE(d.session_policy, 'continue') = 'continue'
          AND d.metadata_json->'prompt_schedule' IS NULL
          AND COALESCE(d.payload_json->>'prefer_steer', 'true') <> 'false'
          -- The open run already refused this one; a later sender's may still go.
          AND NOT (d.delivery_mode IS NOT DISTINCT FROM 'steer_rejected' AND EXISTS (
              SELECT 1 FROM turn_logs t WHERE t.id=d.target_turn_id AND t.ended_at IS NULL))
          -- Causal boundary: never pass an earlier row of the same author,
          -- except its wait-for-turn-end rows (TASK-1803).
          AND NOT EXISTS (
              SELECT 1 FROM inter_bot_deliveries w
              WHERE w.target_bot_id=d.target_bot_id AND w.lane='normal'
                AND w.status='QUEUED' AND w.ordinal < d.ordinal
                -- Only a plain ready wait row is exempt; a reset, scheduled
                -- prompt or delayed row of the author still fences. So does a
                -- typed /new (TASK-1412): it resets the session, so a later
                -- steer must not land in the turn before it.
                -- A user's newer typed message never passes their older one
                -- (TASK-3257): their messages are answered in order. Spoken
                -- input still steers now (a live interjection in a call).
                AND NOT (
                    (w.author_entity_type IS DISTINCT FROM 'user'
                     OR COALESCE(d.payload_json->>'voice_input', 'false') = 'true')
                    AND COALESCE(w.payload_json->>'prefer_steer', 'true') = 'false'
                    AND COALESCE(w.session_policy, 'continue') = 'continue'
                    AND w.metadata_json->'prompt_schedule' IS NULL
                    AND w.metadata_json->'new_session_intent' IS NULL
                    AND w.available_at <= CURRENT_TIMESTAMP
                )
                AND w.sender_bot_id = d.sender_bot_id
                AND w.author_entity_type IS NOT DISTINCT FROM d.author_entity_type
                AND w.author_entity_id IS NOT DISTINCT FROM d.author_entity_id
          )
          -- One pass at a time: no jump while claimed work is in flight.
          AND {_NOTHING_IN_FLIGHT}
        ORDER BY d.ordinal ASC LIMIT 1
    """), {"target": held_head["target_bot_id"], "ordinal": held_head["ordinal"]}).mappings().first()
    return _lock_queued(conn, candidate, config)


# Visible on a held head while later steer rows pass it (TASK-1758).
WAITING_FOR_TURN_END = "Waiting for the target's running turn to end"


def mark_waiting(conn, head_id: str, reason: str) -> None:
    conn.execute(text("""
        UPDATE inter_bot_deliveries SET last_error=:reason, updated_at=CURRENT_TIMESTAMP
        WHERE id=:id AND status='QUEUED' AND last_error IS DISTINCT FROM :reason
    """), {"id": head_id, "reason": reason})


def _lock_delivery(conn, delivery_id):
    lock = " FOR UPDATE" if conn.dialect.name == "postgresql" else ""
    return conn.execute(text(
        "SELECT * FROM inter_bot_deliveries WHERE id=:id" + lock
    ), {"id": delivery_id}).mappings().first()
