"""Why a QUEUED delivery is still waiting (TASK-1676).

A queued message waits for the target's running turn, a live system gate (an
ops quiesce hold, or an operator freeze) or, unless it is the user's own, their
live call (:mod:`..delivery.live_call_hold`). The chat UI labels the wait, so
every QUEUED surface (the composer receipt, the hydrate rows, the lifecycle
event) carries the same readout::

    {"kind": "turn_running" | "system_hold" | "live_call",
     "gate": "quiesce" | "freeze" | "user_stop" | None}

It asks the gate exactly as the delivery claim does: the ``delivery_claim``
actor, with the target's user-Stop hold exempt for the user's own chat, since
that hold lets it run ahead (TASK-1327). A message from a bot or the system
(:mod:`.held_messages`) does wait behind that hold. A readout only: it takes
no lock and decides nothing.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable

from ..delivery.held import is_held_message
from ..delivery.live_call_hold import waits_for_call
from ..delivery.turn_gates import DENY, GateActor, GateBlock, gate_blocks
from ..delivery.user_stop_hold import hold_owner

logger = logging.getLogger(__name__)

TURN_RUNNING = "turn_running"
SYSTEM_HOLD = "system_hold"
LIVE_CALL = "live_call"
GATE_QUIESCE = "quiesce"
GATE_FREEZE = "freeze"
GATE_USER_STOP = "user_stop"


def reason_for(block: GateBlock | None) -> dict[str, Any]:
    """The wire reason for a delivery the gate ``block`` holds (None = no gate)."""
    if block is None:
        return {"kind": TURN_RUNNING, "gate": None}
    if block.owner_id.startswith(hold_owner("")):
        return {"kind": SYSTEM_HOLD, "gate": GATE_USER_STOP}
    return {"kind": SYSTEM_HOLD, "gate": GATE_FREEZE if block.mode == DENY else GATE_QUIESCE}


def waiting_gate(conn, target_bot_id: str, *, own_chat: bool = True) -> GateBlock | None:
    """The gate holding a row queued for ``target_bot_id``: the user's own chat, or not."""
    return gate_blocks(conn, target_bot_id, GateActor("delivery_claim"),
                       exclude_owner_id=hold_owner(target_bot_id) if own_chat else None)


def wait_reason(conn, target_bot_id: str, *, own_chat: bool = True) -> dict[str, Any]:
    """The reason one row queued for ``target_bot_id`` waits: the user's own chat, or not."""
    return reason_for(waiting_gate(conn, target_bot_id, own_chat=own_chat))


def wait_reasons(conn, targets: Iterable[tuple[str, bool]]) -> dict[tuple[str, bool], dict[str, Any]]:
    """:func:`wait_reason` for each distinct (target, own_chat), one gate read each."""
    return {(bot, own): wait_reason(conn, bot, own_chat=own) for bot, own in sorted(set(targets))}


def _own_chat(record: Any) -> bool:
    return bool((record.metadata or {}).get("ordinary_chat"))


def _for_record(reason: dict[str, Any], record: Any) -> dict[str, Any]:
    """``reason``, or the live call when no gate holds ``record`` but the call does."""
    if reason["kind"] == TURN_RUNNING and waits_for_call({**vars(record), "metadata_json": record.metadata}):
        return {"kind": LIVE_CALL, "gate": None}
    return reason


def is_waiting(record: Any) -> bool:
    """Does ``record`` get a wait reason: a QUEUED chat send or held message?"""
    return record.status == "QUEUED" and (_own_chat(record) or is_held_message(record))


def annotate_rows(engine, records: list[Any], views: list[dict[str, Any]], *,
                  held: bool = False) -> list[dict[str, Any]]:
    """Add ``wait_reason`` to each view whose record is a waiting chat row.

    With ``held``, also to those of bot and system messages. ``views`` are the
    records' projections, in the same order. A gate read failure leaves the
    views unannotated: the UI then keeps its turn wording.
    """
    waiting = [(record, view) for record, view in zip(records, views)
               if is_waiting(record) and (held or _own_chat(record))]
    if not waiting or engine is None:
        return views
    try:
        with engine.connect() as conn:
            reasons = wait_reasons(conn, [(r.target_bot_id, _own_chat(r)) for r, _ in waiting])
    except Exception:  # noqa: BLE001 - the listing never fails on its label (review r1 S1)
        logger.warning("could not read delivery wait reasons", exc_info=True)
        return views
    for record, view in waiting:
        view["wait_reason"] = _for_record(reasons[(record.target_bot_id, _own_chat(record))], record)
    return views


def record_wait_reason(engine, record: Any) -> dict[str, Any] | None:
    """The reason for one record, or None when it isn't waiting in a chat."""
    if engine is None or not is_waiting(record):
        return None
    with engine.connect() as conn:
        return _for_record(wait_reason(conn, record.target_bot_id, own_chat=_own_chat(record)), record)
