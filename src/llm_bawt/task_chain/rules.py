"""Which open cards lack a next event: the pure half of the chain check (TASK-2700).

A card's next event is anything that will act on it without someone having to
remember: a turn or delivery already working on it, a scheduled wake-up, an
ops job started from it, or a WAITING reason tied to an event the system tracks. A bot that is still busy (an open turn, a
delivery queued to it, an ops job of its own running) is not judged yet: its
next turn end checks again.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..turn_task import normalize_task_ref

#: Card statuses the check covers. REVIEW, NEEDS_USER, BLOCKED and QUEUED name
#: their own next actor (the card's coordinator, who is sent a notice, the user,
#: a recorded blocker, a coordinator's sequencing).
CHECKED_STATUSES = ("IN_PROGRESS", "WAITING")
#: WAITING kinds whose event the system fires itself (a succeeded release or
#: restart operation wakes the card).
TRACKED_WAITS = ("RELEASE", "RESTART")
#: WAITING kinds that hold only while their reason names who acts.
NAMED_WAITS = ("DECISION", "EXTERNAL")


@dataclass
class Evidence:
    """What will act next: per busy bot, and per card ref (``TASK-N`` or a cuid)."""

    busy_bots: dict[str, str] = field(default_factory=dict)
    card_events: dict[str, list[str]] = field(default_factory=dict)
    #: Cards a turn is running on right now. Not a next event by itself (a
    #: turn can end without leaving one), so the card is judged when it ends.
    card_running: dict[str, list[str]] = field(default_factory=dict)

    def add_card(self, ref: Any, reason: str) -> None:
        key = normalize_task_ref(ref)
        if key:
            self.card_events.setdefault(key, []).append(reason)

    def add_running(self, ref: Any, reason: str) -> None:
        key = normalize_task_ref(ref)
        if key:
            self.card_running.setdefault(key, []).append(reason)

    def add_busy(self, bot: Any, reason: str) -> None:
        if isinstance(bot, str) and bot:
            self.busy_bots.setdefault(bot.strip().lower(), reason)


def card_refs(card: dict) -> list[str]:
    """Every key a card can be referenced by: its ``TASK-N`` and its cuid."""
    return [ref for ref in (normalize_task_ref(card.get("shortId")), normalize_task_ref(card.get("id")))
            if ref]


def card_key(card: dict) -> str | None:
    refs = card_refs(card)
    return refs[0] if refs else None


def _bot(card: dict, field_name: str) -> str | None:
    bot = card.get(field_name)
    return bot.strip().lower() if isinstance(bot, str) and bot.strip() else None


def owner(card: dict) -> str | None:
    return _bot(card, "agentBotId")


def coordinator_of(card: dict) -> str | None:
    """The bot that checks the card's finished work, when one is set."""
    return _bot(card, "coordinatorBotId")


def waits_on(card: dict, kind: str) -> bool:
    """Whether an open card is WAITING for this kind of event."""
    return (card.get("status") == "WAITING" and not card.get("archivedAt")
            and str(card.get("waitingOn") or "").upper() == kind.upper())


def is_checked(card: dict) -> bool:
    return (card.get("status") in CHECKED_STATUSES and not card.get("archivedAt")
            and owner(card) is not None)


def next_event(card: dict, evidence: Evidence) -> str | None:
    """A short description of the card's next event, or None when it has none."""
    if card.get("status") == "WAITING":
        kind = str(card.get("waitingOn") or "").upper()
        reason = " ".join(str(card.get("waitingReason") or "").split())
        if kind in TRACKED_WAITS:
            return f"waiting on the next {kind.lower()} event"
        if kind in NAMED_WAITS and reason:
            return f"waiting on {kind.lower()}: {reason[:160]}"
    for ref in card_refs(card):
        events = evidence.card_events.get(ref)
        if events:
            return events[0]
    return None


def running(card: dict, evidence: Evidence) -> bool:
    """Whether a turn is working on the card now; it is judged when that turn ends."""
    return any(ref in evidence.card_running for ref in card_refs(card))


def missing(card: dict) -> str:
    """Why the card has no next event, for the owner's notice."""
    if card.get("status") == "WAITING":
        kind = str(card.get("waitingOn") or "").upper()
        if kind in NAMED_WAITS:
            return (f"WAITING {kind} without a reason naming who acts, and nothing scheduled, "
                    "queued or running on the card")
        return "WAITING with no tracked event, and nothing scheduled, queued or running on the card"
    return ("IN_PROGRESS with no turn, delivery, wake-up or ops job working on it, "
            "and its owner is idle")


__all__ = ["CHECKED_STATUSES", "Evidence", "NAMED_WAITS", "TRACKED_WAITS", "card_key", "card_refs",
           "coordinator_of", "is_checked", "missing", "next_event", "owner", "running",
           "waits_on"]
