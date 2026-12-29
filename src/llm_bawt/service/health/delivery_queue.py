"""``deliveries.queue`` health: name what waits, flag only waits nothing explains (TASK-1458).

The dispatcher acts on one row per target, so each target's waits are judged
by the row its claim (``delivery.claim.claim_next``) would take next, read with
the claim's own selectors and authorities:

* the candidate is the FIFO head (``delivery.preclaim.head_candidate``), or,
  under a live user-Stop hold, the user's ready chat row the hold lets run
  ahead (``user_bypass_candidate``), judged with that hold excluded exactly as
  the claim excludes it;
* a candidate already STEERING/DISPATCHING is in flight (OK) until its lease
  expires (Degraded, unless its turn still runs after an app restart and isn't
  stuck, see below); one in retry backoff is OK;
* target busy: ``turn_admission.classify_targets`` sees another open turn for
  the target (the candidate's own turn id excluded, as the claim does). OK;
* held: ``turn_gates.gate_blocks`` refuses the ``delivery_claim`` actor, i.e. a
  live quiesce/restart/stop gate is deliberately holding the target, or its
  user is on a live call (``delivery.live_call_hold``). OK;
* otherwise the target is idle and ungated, so the dispatcher should have
  claimed the candidate once it was due for ``STALE_QUEUED``: Degraded.

A row behind the candidate waits on it, so it inherits the candidate's verdict
and names it. No watchdog ends a long agent turn while its bridge says the run
is still going (``turn_terminal_recovery``). A wait behind a stuck turn is therefore Degraded too, so
it can't hide behind "target busy". Stuck means open longer than
``BUSY_TURN_CEILING`` with no tool call started or finished for
``SILENT_TURN_LIMIT``: age alone proves nothing, a long turn may be working
(TASK-3900). The check reads only; it locks and admits nothing.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import text

from ...delivery.live_call_hold import waits_for_call
from ...delivery.preclaim import head_candidate, user_bypass_candidate
from ...utils.health_status import DEGRADED, OK, health_check
from ...delivery.turn_admission import TargetState, classify_targets
from ...delivery.turn_gates import GateActor, gate_blocks, live_gate_for_owner
from ...delivery.user_stop_hold import hold_owner

NAME = "deliveries.queue"
STALE_QUEUED = timedelta(minutes=2)
# Agent turns, 14 days to 2026-10-25: p99.9 73 min, max 99 min.
BUSY_TURN_CEILING = timedelta(hours=2)
# The bridge lets one working tool run 10 min plus an hour's overrun
# (``turn_watchdog``). Longest gap between calls, 14 days to 2026-12-22: 59 min.
SILENT_TURN_LIMIT = timedelta(minutes=75)
SHOWN = 3  # deliveries named per group in the reason line
MAX_ITEMS = 50  # structured rows returned; ``item_count`` keeps the total
DEGRADED_WAITS = frozenset({"idle", "long_turn", "lease_expired"})

# Due (and created) over STALE_QUEUED ago, so a row just out of backoff isn't
# reported before a sweep could claim it.
_WAITING = text("""
    SELECT id, status, lane, target_bot_id, sender_bot_id, author_entity_type,
           author_entity_id, task_id, turn_id, created_at, available_at, lease_expires_at,
           delivery_mode
    FROM inter_bot_deliveries
    WHERE (status = 'QUEUED' AND available_at < :stale AND created_at < :stale)
       OR (status IN ('STEERING', 'DISPATCHING') AND lease_expires_at < :now)
    ORDER BY created_at, ordinal
""")

# The open turns ``delivery.recovery.recover_expired`` leaves to run on.
_RECOVERY_OWNED_TURN = text("""
    SELECT created_at FROM turn_logs
    WHERE id = :turn AND ended_at IS NULL AND terminal_protocol_state <> 'reserved'
""")

_TOOL_ACTIVITY = text("""
    SELECT MAX(created_at) AS started, MAX(ended_at) AS ended
    FROM tool_call_records WHERE turn_id = :turn
""")


def _utc(value) -> datetime:
    if isinstance(value, str):  # SQLite returns text timestamps
        value = datetime.fromisoformat(value)
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _span(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m"
    hours, minutes = divmod(seconds // 60, 60)
    return f"{hours}h{minutes}m" if minutes else f"{hours}h"


@dataclass(frozen=True)
class Verdict:
    wait: str  # busy | held | idle | pending | backoff | in_flight | long_turn | lease_expired
    detail: str


@dataclass(frozen=True)
class WaitingDelivery:
    """One delivery that has waited past its threshold, and why."""

    id: str
    status: str
    target: str
    sender: str
    task_id: str | None
    age_seconds: int
    wait: str
    detail: str
    behind: str | None = None  # the claim candidate this row queues behind

    @property
    def degraded(self) -> bool:
        return self.wait in DEGRADED_WAITS

    def describe(self) -> str:
        context = ", ".join(filter(None, (self.task_id, _span(self.age_seconds), self.detail)))
        return f"{self.target} ← {self.sender} ({context})"

    def as_dict(self) -> dict:
        return {
            "id": self.id, "status": self.status, "target": self.target,
            "sender": self.sender, "task_id": self.task_id,
            "age_seconds": self.age_seconds, "wait": self.wait,
            "detail": self.detail, "degraded": self.degraded, "behind": self.behind,
        }


class DeliveryQueueHealth:
    def __init__(self, engine):
        self.engine = engine

    def check(self, now: datetime) -> dict:
        with self.engine.connect() as conn:
            rows = conn.execute(_WAITING, {"now": now, "stale": now - STALE_QUEUED}).mappings().all()
            waits = _classify(conn, rows, now)
        stuck = [w for w in waits if w.degraded]
        normal = [w for w in waits if not w.degraded]
        parts = []
        if stuck:
            parts.append(_group(stuck, "delivery stuck", "deliveries stuck"))
        if normal:
            parts.append(_group(normal, "waiting as expected", "waiting as expected"))
        result = health_check(NAME, DEGRADED if stuck else OK, "; ".join(parts) or None)
        if waits:
            result["items"] = [w.as_dict() for w in (stuck + normal)[:MAX_ITEMS]]
            result["item_count"] = len(waits)
        return result


def _classify(conn, rows, now: datetime) -> list[WaitingDelivery]:
    queued = [row for row in rows if row["status"] == "QUEUED"]
    lanes = sorted({row["target_bot_id"] for row in queued if row["lane"] == "normal"})
    states = classify_targets(conn, {row["target_bot_id"] for row in queued})
    # Per target: candidate id -> verdict; the FIFO head is listed last.
    candidates = {target: _candidates(conn, target, states[target], now) for target in lanes}
    waits = []
    for row in rows:
        age = (now - _utc(row["created_at"])).total_seconds()
        if row["status"] != "QUEUED":
            waits.append(_waiting(row, age, _expired_lease(conn, row, now)))
            continue
        if row["lane"] != "normal":
            # Control rows steer a pinned run outside the FIFO (TASK-1431).
            waits.append(_waiting(row, age, _verdict(conn, row, states[row["target_bot_id"]], None, now)))
            continue
        own = candidates[row["target_bot_id"]]
        if row["id"] in own or not own:
            verdict = own.get(row["id"]) or _verdict(conn, row, states[row["target_bot_id"]], None, now)
            waits.append(_waiting(row, age, verdict))
            continue
        # Everything else waits on the FIFO head (listed last), not on itself.
        head_id, verdict = list(own.items())[-1]
        waits.append(_waiting(row, age, Verdict(verdict.wait, f"behind {_short(head_id)}: {verdict.detail}"),
                              behind=head_id))
    return waits


def _candidates(conn, target: str, state: TargetState, now: datetime) -> dict[str, Verdict]:
    """What ``claim_next`` would try for ``target``: candidate id -> verdict."""
    found = {}
    owner = hold_owner(target)
    if live_gate_for_owner(conn, owner, fresh=True) is not None:
        bypass = user_bypass_candidate(conn, target)
        if bypass is not None:
            found[bypass["id"]] = _verdict(conn, bypass, state, owner, now)
    head = head_candidate(conn, target)
    if head is not None and head["id"] not in found:
        found[head["id"]] = _verdict(conn, head, state, None, now)
    return found


def _silent_for(conn, turn_id: str, opened: datetime, now: datetime) -> timedelta | None:
    """How long a stuck turn has shown no tool activity; None if it isn't stuck."""
    if now - opened <= BUSY_TURN_CEILING:
        return None
    seen = conn.execute(_TOOL_ACTIVITY, {"turn": turn_id}).mappings().one()
    last = opened
    if seen["started"] is not None:
        last = max(last, _utc(seen["started"]))
    if seen["ended"] is not None:  # epoch seconds
        last = max(last, datetime.fromtimestamp(seen["ended"], UTC))
    silent = now - last
    return silent if silent > SILENT_TURN_LIMIT else None


def _expired_lease(conn, row, now: datetime) -> Verdict:
    """Judge a claimed row past its lease by the rule ``recover_expired`` uses.

    An app restart releases the claim while the bridge keeps running the turn;
    recovery leaves that delivery alone until the turn ends, so nobody renews
    the lease (TASK-3730).
    """
    if row["delivery_mode"] != "steer":
        started = conn.execute(_RECOVERY_OWNED_TURN, {"turn": row["turn_id"]}).scalar()
        if started is not None and _silent_for(conn, row["turn_id"], _utc(started), now) is None:
            return Verdict("in_flight", "running, reattached after restart")
    expired = (now - _utc(row["lease_expires_at"])).total_seconds()
    return Verdict("lease_expired", f"lease expired {_span(expired)} ago")


def _verdict(conn, row, state: TargetState, exempt_owner: str | None, now: datetime) -> Verdict:
    if row["status"] != "QUEUED":
        lease = row["lease_expires_at"]
        if lease is not None and _utc(lease) < now:
            return _expired_lease(conn, row, now)
        return Verdict("in_flight", f"{row['status'].lower()} in flight")
    due = _utc(row["available_at"])
    if due > now:
        return Verdict("backoff", f"retry due in {_span((due - now).total_seconds())}")
    # The claim classifies the target without the candidate's own turn id.
    others = TargetState(tuple(turn for turn in state.rows if turn["id"] != row["turn_id"]))
    if not others.idle:
        for turn in sorted(others.rows, key=lambda turn: _utc(turn["created_at"])):
            opened = _utc(turn["created_at"])
            silent = _silent_for(conn, turn["id"], opened, now)
            if silent is not None:
                return Verdict("long_turn", f"behind a turn open {_span((now - opened).total_seconds())}, "
                                            f"no tool activity for {_span(silent.total_seconds())}")
        return Verdict("busy", f"target busy: {others.kind}")
    gate = gate_blocks(conn, row["target_bot_id"], GateActor("delivery_claim", row["turn_id"]),
                       exclude_owner_id=exempt_owner)
    if gate is not None:
        return Verdict("held", f"held by {gate.mode} gate ({gate.owner_kind} {gate.owner_id})")
    if waits_for_call(row):
        return Verdict("held", "held while the user is on a live call")
    if now - max(due, _utc(row["created_at"])) > STALE_QUEUED:
        return Verdict("idle", "target idle, not picked up")
    return Verdict("pending", "target idle, claim due")


def _short(delivery_id: str) -> str:
    return delivery_id[:17]  # "delivery-" + 8 hex


def _waiting(row, age: float, verdict: Verdict, *, behind: str | None = None) -> WaitingDelivery:
    sender = row["author_entity_id"] if row["author_entity_type"] == "user" else row["sender_bot_id"]
    return WaitingDelivery(
        id=row["id"], status=row["status"], target=row["target_bot_id"], sender=sender,
        task_id=row["task_id"], age_seconds=int(age), wait=verdict.wait, detail=verdict.detail,
        behind=behind,
    )


def _group(waits: list[WaitingDelivery], one: str, many: str) -> str:
    named = ", ".join(w.describe() for w in waits[:SHOWN])
    more = f" +{len(waits) - SHOWN} more" if len(waits) > SHOWN else ""
    return f"{len(waits)} {one if len(waits) == 1 else many}: {named}{more}"
