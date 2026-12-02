"""Prompt-registry text of the chain-check notices (TASK-2700).

Each body is seed data, registered in :mod:`llm_bawt.prompt_definitions` and
resolved per target bot at send time, so it can be edited in the Prompt
Registry. A blank body or a registry failure falls back to the seed. The
notice's facts (card, what is missing, history) are appended as JSON.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

OWNER_KEY = "tasks.chain_break_owner"
DEFAULT_OWNER = (
    "[Chain check: a card you own has no next event. Your turn ended, and nothing "
    "will move this card on its own: no turn, delivery, wake-up, ops job or hold is "
    "working on it, and its status doesn't wait on an event the system tracks. The "
    "JSON below names the card and what is missing. Do one of these now:\n"
    "- Take the next step yourself, in this turn.\n"
    "- Give it a next event: send the work to the bot who acts next (with task_id), "
    "schedule a wake-up tagged with the card for the result you wait on, or start "
    "the job whose receipt wakes you.\n"
    "- Or set the status that says who acts: WAITING RELEASE or RESTART for those "
    "events, WAITING DECISION or EXTERNAL with a reason naming who acts and on what, "
    "REVIEW for the user, BLOCKED with the blocker, QUEUED if it is deliberately "
    "parked, or COMPLETED.\n"
    "If your turn ends again with the card still chainless, a coordinator is told.]"
)

ESCALATION_KEY = "tasks.chain_break_escalation"
DEFAULT_ESCALATION = (
    "[Chain check escalation: a card still has no next event after its owner was "
    "woken and its owner's turn ended. The JSON below names the card, its owner and "
    "what is missing. As coordinator, restore its chain: get the owner moving, hand "
    "the card to another bot, or set the status that names who acts next. Do not "
    "do the owner's work yourself unless you take the card over explicitly.]"
)

EVENT_KEY = "tasks.chain_event_wake"
DEFAULT_EVENT = (
    "[Chain check: an event your card was WAITING on has fired. The JSON below names "
    "the event and the card. Check whether it is the event you were waiting for. If "
    "it is, resume the card now, or hand it back to its coordinator. If it isn't, "
    "keep the card WAITING and end your turn.]"
)

SEEDS = {OWNER_KEY: DEFAULT_OWNER, ESCALATION_KEY: DEFAULT_ESCALATION, EVENT_KEY: DEFAULT_EVENT}


def resolve(key: str, bot_id: str | None) -> str:
    """The live body of ``key`` for ``bot_id``, or its seed on a blank body or failure."""
    try:
        from ..prompt_registry import get_prompt_resolver

        if bot_id:
            resolved = get_prompt_resolver().resolve(key, scope_type="bot", scope_id=bot_id)
        else:
            resolved = get_prompt_resolver().resolve(key)
        if resolved and (resolved.body or "").strip():
            return resolved.body
    except Exception as error:  # registry/DB failure must not lose the notice
        logger.warning("chain check prompt %s resolve failed, using seed: %s", key, error)
    return SEEDS[key]


__all__ = ["DEFAULT_ESCALATION", "DEFAULT_EVENT", "DEFAULT_OWNER", "ESCALATION_KEY", "EVENT_KEY",
           "OWNER_KEY", "SEEDS", "resolve"]
