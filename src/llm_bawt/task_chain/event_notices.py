"""The notice that wakes a card's owner after a release or restart (TASK-4062).

A card has at most one waiting notice per owner. :func:`wake_owner` adds a new
event to the notice still queued, and :func:`drop_stale` cancels a notice whose
card has moved on, just before the dispatcher would start a turn for it.

The facts line of a notice is its whole state: ``event`` is the latest event
and ``earlier_events`` the ones it was already carrying.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from typing import Any

from sqlalchemy import text

from ..delivery.notice import send_system_notice, with_facts
from ..delivery.record import DeliveryRecord
from ..delivery.steer_only import NOT_NEEDED_PREFIX
from ..prompts.text import prompt_text
from . import prompts
from .evidence import EVENT_KIND, REVIEW_KIND
from .rules import card_key, owner, waits_on

logger = logging.getLogger(__name__)

SUPERSEDED = "superseded: a later notice for this card is queued"

# Queued and never tried: no turn, no attempt and no restart retry has used it,
# so changing or cancelling it can't touch work that already began.
_KEYS = {EVENT_KIND: "task-chain-event:", REVIEW_KIND: "task-review:"}
_UNTOUCHED = """
    d.message_kind = :kind AND d.status = 'QUEUED' AND d.delivery_mode IS NULL
    AND d.transport_accepted_at IS NULL AND starts_with(d.idempotency_key, :keys)
    AND NOT EXISTS (SELECT 1 FROM turn_logs t WHERE t.id = d.turn_id)
"""


def _queued_params(bot: str, kind: str) -> dict[str, Any]:
    return {"bot": bot.strip().lower(), "kind": kind, "keys": _KEYS[kind]}


def untouched_rows(store, target: str, kind: str) -> list[Mapping[str, Any]]:
    """``target``'s queued notices of ``kind`` that may still change, oldest first.

    Empty while the bot is busy: it starts nothing, and its running turn may
    still move the cards.
    """
    from ..delivery.turn_admission import peek_target

    if getattr(store, "engine", None) is None:
        return []
    params = _queued_params(target, kind)
    with store.engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT d.id, d.task_id, d.message, d.metadata_json->'task_chain'->>'entry' AS entry"
            " FROM inter_bot_deliveries d"
            f" WHERE d.target_bot_id = :bot AND {_UNTOUCHED} ORDER BY d.ordinal"), params).mappings().all()
    if not rows or not peek_target(store.engine, params["bot"], exclude_turn_id=None).idle:
        return []
    return list(rows)


def cancel_untouched(store, target: str, kind: str,
                     drops: list[tuple[Mapping[str, Any], str]]) -> list[DeliveryRecord]:
    """Cancel each ``(row, reason)``, unless the notice was used or rewritten since it was read."""
    from ..delivery.store import InterBotDeliveryStore
    from ..utils.bot_lock import lock_target

    if not drops:
        return []
    params, changed = _queued_params(target, kind), []
    with store.engine.begin() as conn:
        lock_target(conn, params["bot"])
        for row, reason in drops:
            current = conn.execute(text(
                f"SELECT d.* FROM inter_bot_deliveries d WHERE d.id = :id AND d.message = :message"
                f" AND {_UNTOUCHED} FOR UPDATE OF d"),
                {**params, "id": row["id"], "message": row["message"]}).mappings().first()
            cancelled = InterBotDeliveryStore.cancel_unaccepted_locked(conn, current, reason) if current else None
            if cancelled:
                changed.append(DeliveryRecord.from_mapping(cancelled))
    return changed


def read_facts(message: str) -> dict[str, Any]:
    """The JSON line :func:`with_facts` ended ``message`` with, or ``{}``."""
    try:
        facts = json.loads(message.rstrip().rsplit("\n", 1)[-1])
    except ValueError:
        return {}
    return facts if isinstance(facts, dict) else {}


def events_in(facts: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every event a notice carries, oldest first."""
    return [e for e in (*(facts.get("earlier_events") or ()), facts.get("event")) if isinstance(e, dict)]


def _facts(card: Mapping[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    facts = {"event": events[-1], "task": card_key(card), "title": card.get("title"),
             "waiting_on": card.get("waitingOn"), "waiting_reason": card.get("waitingReason")}
    if events[:-1]:
        facts["earlier_events"] = events[:-1]
    return facts


def wake_owner(store, bot: str, card: Mapping[str, Any],
               events: list[dict[str, Any]]) -> tuple[DeliveryRecord, bool]:
    """One notice telling ``bot`` that ``events`` (oldest first) fired for ``card``.

    Returns the notice and whether it already existed. Events the bot was
    already told about are not sent again. The caller announces the notice.
    """
    from ..utils.bot_lock import lock_target

    key = card_key(card)
    with store.engine.begin() as conn:
        lock_target(conn, bot)
        rows = conn.execute(text(
            f"SELECT d.*, ({_UNTOUCHED}) AS untouched FROM inter_bot_deliveries d"
            " WHERE d.target_bot_id = :bot AND d.task_id = :task AND d.message_kind = :kind"
            " ORDER BY d.ordinal DESC"), {**_queued_params(bot, EVENT_KIND), "task": key}).mappings().all()
        # A cancelled notice never reached the bot, so what it carried still counts as new.
        sent = [row for row in rows if row["status"] != "CANCELLED"]
        told = {e.get("id"): row for row in sent for e in events_in(read_facts(row["message"]))}
        new = [e for e in events if e["id"] not in told]
        if not new:
            return DeliveryRecord.from_mapping(told[events[-1]["id"]]), True
        queued = next((row for row in sent if row["untouched"]), None)
        if queued is not None:
            carried = events_in(read_facts(queued["message"]))
            message = with_facts(prompt_text(prompts.EVENT_KEY, bot, connection=conn), _facts(card, carried + new))
            row = conn.execute(text(
                "UPDATE inter_bot_deliveries SET message = :message, updated_at = now(),"
                " payload_json = jsonb_set(payload_json, '{messages,0,content}', to_jsonb(CAST(:message AS text)))"
                " WHERE id = :id RETURNING *"), {"id": queued["id"], "message": message}).mappings().one()
            return DeliveryRecord.from_mapping(row), True
        cancelled = len(rows) - len(sent)
        return send_system_notice(
            store, bot, with_facts(prompt_text(prompts.EVENT_KEY, bot, connection=conn), _facts(card, new)),
            key=f"task-chain-event:{new[-1]['id']}:{key}" + (f":{cancelled}" if cancelled else ""),
            kind=EVENT_KIND, user=None, task_id=key,
            metadata={"task_chain": {"kind": EVENT_KIND}}, connection=conn)


def _stale_reason(card: dict | None, bot: str, kind: str) -> str | None:
    """Why ``bot`` no longer needs the notice; None to keep it, or when the card can't be read."""
    from .wakeup_staleness import stale_reason

    if card is None:
        return None
    reason = stale_reason({"task_id": card_key(card), "task_owner_bot_id": bot, "bot_id": bot}, card)
    if reason is None and not waits_on(card, kind):
        reason = f"Skipped: {card_key(card)} is no longer waiting on a {kind.lower()}"
    return reason


def drop_stale(store, target: str, *, fetch: Callable[[str], dict | None] | None = None,
               protected: Callable[[str], bool] | None = None) -> list[DeliveryRecord]:
    """Cancel ``target``'s queued event notices that it no longer needs; the rows changed.

    Runs right before the bot's next claim. Cards live in BawtHub, so they are
    read before the target lock is taken. A card that is still waiting under a
    new owner takes its notice along.
    """
    from .wakeup_staleness import fetch_task

    bot, rows = target.strip().lower(), untouched_rows(store, target, EVENT_KIND)
    latest = {row["task_id"]: row["id"] for row in rows}
    cards = {ref: (fetch or fetch_task)(ref) for ref in latest}
    changed: list[DeliveryRecord] = []
    drops = []
    for row in rows:
        facts, card = read_facts(row["message"]), cards[row["task_id"]]
        kind = str(facts.get("waiting_on") or "")
        reason = _stale_reason(card, bot, kind) if kind else None
        if reason is not None:
            new_owner = owner(card)
            if new_owner not in (None, bot) and waits_on(card, kind) \
                    and not (protected or _is_protected)(new_owner):
                changed.append(wake_owner(store, new_owner, card, events_in(facts))[0])
            # The chain check judges the card again after a "not needed" drop.
            drops.append((row, f"{NOT_NEEDED_PREFIX} {reason}"))
        elif latest[row["task_id"]] != row["id"]:
            drops.append((row, SUPERSEDED))
    return changed + cancel_untouched(store, bot, EVENT_KIND, drops)


def _is_protected(bot: str) -> bool:
    from ..working_memory.policy import is_protected

    return bool(is_protected(bot))


__all__ = ["cancel_untouched", "drop_stale", "events_in", "read_facts", "untouched_rows", "wake_owner"]
