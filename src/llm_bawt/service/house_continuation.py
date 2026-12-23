"""Carry a bot straight on inside the house it just moved into (TASK-3935).

A turn stays on the bridge that admitted it, so work after ``self_house
move_in`` only reaches the house in a NEW turn. A move that changes the house
queues one durable system delivery for the same bot, session and task; it waits
for the moving turn to end like any delivery and then routes to the house (or
to the main bridge, if the house went down meanwhile).

The move's result then carries ``end_turn: true``: the Claude bridge's
PostToolUse hook stops the agent loop once the tools already running have
returned (``claude_code_bridge.event_ops``), and the text tells the model the
same.

Exactly one follow-up per moving turn (``house-move:<turn>``). The claim drops
it (:func:`claim_fence`) when the user pressed Stop, or when another message
already started a turn after the move: that turn ran in the house with the same
session, so a second one would only repeat it.
"""
from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import text as sa_text

from ..bot_identities import SYSTEM_BOT_ID

log = logging.getLogger(__name__)

MESSAGE_KIND = "HOUSE_MOVE_CONTINUE"
METADATA_KEY = "house_move_of"
PROMPT_KEY = "houses.move_in_continue"
HOUSE_SLOT = "{house}"
DEFAULT_CONTINUE = (
    "[House move: you moved into house {house} and your last turn ended so the work "
    "could carry on there. This new turn started by itself; nobody sent it. Pick up "
    "what you were doing from where you stopped, without repeating finished steps or "
    "moving again. BAWT_HOUSE in your shell names the house this turn runs in; if it "
    "is empty the house was not available and you are on the main bridge, so carry on "
    "there.]"
)
STOPPED = "The user stopped the bot after it moved house"
ALREADY_CONTINUED = "Another message already started the bot's next turn after the move"


def continuation_key(turn_id: str) -> str:
    return f"house-move:{turn_id}"


def render_prompt(house: str, bot_id: str) -> str:
    body = DEFAULT_CONTINUE
    try:
        from ..prompt_registry import get_prompt_resolver

        resolved = get_prompt_resolver().resolve(PROMPT_KEY, scope_type="bot", scope_id=bot_id)
        if resolved and (resolved.body or "").strip():
            body = resolved.body
    except Exception as error:  # a registry failure must not lose the instruction
        log.warning("prompt %s resolve failed, using seed: %s", PROMPT_KEY, error)
    return body.replace(HOUSE_SLOT, house)


def _moving_turn(conn, turn_id: str) -> dict[str, Any] | None:
    """The moving turn, or None when it owns no main conversation to continue."""
    from .turn_admission import MAIN_LANE

    row = conn.execute(sa_text(
        "SELECT user_id, history_session_id, lane FROM turn_logs WHERE id=:id"
    ), {"id": turn_id}).mappings().first()
    if row is None or row["lane"] != MAIN_LANE:
        return None  # a side chat's follow-up would land in the main conversation
    return dict(row)


def _task_ref(conn, turn_id: str) -> str | None:
    from ..turn_task import resolve_turn_tasks

    found = resolve_turn_tasks(conn, turn_ids=[turn_id])
    return found[0].task_ref if found else None


def enqueue(dispatcher: Any, context: Any, house: str) -> Any:
    """Queue the follow-up for the signed moving turn; its record, or None.

    None means nothing will start the next turn by itself, so the caller must
    not end this one. Never raises: the move is already committed.
    """
    try:
        store = getattr(dispatcher, "store", None)
        engine = getattr(store, "engine", None)
        if engine is None or context.identity_only:
            return None
        with engine.connect() as conn:
            turn = _moving_turn(conn, context.turn_id)
            if turn is None or store._explicit_stop_requested(conn, context.turn_id):
                return None
            task_id = _task_ref(conn, context.turn_id)
        bot_id = context.bot_id.strip().lower()
        prompt = render_prompt(house, bot_id)
        record, duplicate = store.enqueue(
            sender_bot_id=SYSTEM_BOT_ID, target_bot_id=bot_id, message=prompt,
            idempotency_key=continuation_key(context.turn_id), message_kind=MESSAGE_KIND,
            task_id=task_id,
            # A system notice: held behind a live gate, never refused by one.
            on_gate="hold",
            metadata={METADATA_KEY: context.turn_id, "house": house},
            payload={
                "bot_id": bot_id, "user": turn["user_id"],
                # The moving turn's own thread, not whichever is active later.
                "session_id": turn["history_session_id"] or None,
                "messages": [{"role": "user", "content": prompt}],
                "prefer_steer": False, "reply_mode": "async",
                "augment_memory": False, "stream": True,
            },
        )
    except Exception:
        log.exception("house move follow-up not queued for %s", getattr(context, "bot_id", "?"))
        return None
    try:
        if duplicate:
            dispatcher.wake(record.target_bot_id)
        else:
            dispatcher.announce_admitted(record)
    except Exception:  # the row is durable; the dispatcher sweep still finds it
        log.warning("house move follow-up announce failed for %s", context.turn_id)
    return record


def claim_fence(conn, head: dict[str, Any], *, stop_requested) -> str | None:
    """Why a claimed follow-up must not run now, or None to let it run.

    Called by the delivery claim under the target's ``lock_target``.
    ``stop_requested(conn, turn_id)`` is the store's user-Stop check.
    """
    if head.get("message_kind") != MESSAGE_KIND:
        return None
    from .turn_admission import MAIN_LANE
    from .turn_gates import live_gate_for_owner
    from .user_stop_hold import hold_owner

    moved = (head.get("metadata_json") or {}).get(METADATA_KEY)
    target = head["target_bot_id"]
    # A Stop that lands as the moving turn ends leaves only its queue hold.
    if stop_requested(conn, moved) or live_gate_for_owner(conn, hold_owner(target), fresh=True):
        return STOPPED
    later = conn.execute(sa_text("""
        SELECT 1 FROM turn_logs
        WHERE bot_id=:bot AND lane=:lane AND created_at > :queued
          AND id <> :moved AND id <> :own AND status NOT IN ('reserved', 'error')
        LIMIT 1
    """), {"bot": target, "lane": MAIN_LANE, "queued": head["created_at"],
           "moved": moved or "", "own": head["turn_id"]}).first()
    return ALREADY_CONTINUED if later else None


__all__ = ["DEFAULT_CONTINUE", "MESSAGE_KIND", "PROMPT_KEY", "claim_fence", "continuation_key", "enqueue"]
