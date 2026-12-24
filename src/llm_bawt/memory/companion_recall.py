"""Companion memory: recalling significant moments into a turn (TASK-2725 step 5).

Moments are never dumped into the prompt. Each turn offers at most
``MAX_OFFERED`` of them, chosen from the user's own message (never the bot's
words) and from conditions that need no match: a follow-up that is due, or the
anniversary of a significant event. A tender moment rests for
``TENDER_COOLDOWN_DAYS`` after it was last offered unless the user brings it
up. Muted and resolved moments never appear.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from sqlalchemy import text

from .companion_moments import TABLE, person_key
from ..prompt_text import prompt_text

MAX_OFFERED = 2
TENDER_COOLDOWN_DAYS = 14
# Fraction of a moment's content words the user's message must share for the
# user to count as bringing it up (lifts a tender cooldown).
BROUGHT_UP = 0.34
RECENCY_HALF_LIFE_DAYS = 180.0
ANNIVERSARY_MIN_SIGNIFICANCE = 6

_STOP = frozenset("""
about after again also been before being could didn does doing from have having here
into just like more most much only other over really said same should some still such
than that their them then there these they this those through very want were what when
where which while will with would your yours you're i'm it's that's they're them
told going""".split())


@dataclass
class Offer:
    moment: dict[str, Any]
    score: float
    reasons: list[str] = field(default_factory=list)

    @property
    def tender(self) -> bool:
        return self.moment.get("sensitivity") == "tender"


def _words(value: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z']{3,}", (value or "").lower()) if w not in _STOP}


def relevance(message: str, what: str) -> float:
    """Share of the moment's content words that appear in the user's message."""
    moment_words = _words(what)
    if not moment_words:
        return 0.0
    said = _words(message)
    hits = sum(1 for w in moment_words if w in said or any(
        s.startswith(w[:5]) for s in said if len(w) >= 5))
    return hits / len(moment_words)


def _as_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _as_datetime(value: Any) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def is_anniversary(moment: dict[str, Any], today: date) -> bool:
    happened = _as_date(moment.get("when_happened"))
    if happened is None or happened.year >= today.year:
        return False
    if int(moment.get("significance") or 0) < ANNIVERSARY_MIN_SIGNIFICANCE:
        return False
    for delta in (-1, 0, 1):
        day = today + timedelta(days=delta)
        if (day.month, day.day) == (happened.month, happened.day):
            return True
    return False


def follow_up_due(moment: dict[str, Any], today: date) -> bool:
    due = _as_date(moment.get("follow_up_after"))
    if due is None or due > today:
        return False
    last = _as_datetime(moment.get("last_mentioned_at"))
    return last is None or last.date() < due


def select(moments: list[dict[str, Any]], message: str, now: datetime) -> list[Offer]:
    """Pick at most MAX_OFFERED moments for this turn."""
    today = now.date()
    offers: list[Offer] = []
    for m in moments:
        if m.get("status") != "active":
            continue
        rel = relevance(message, m.get("what") or "")
        reasons = []
        if rel > 0:
            reasons.append("relevant")
        if follow_up_due(m, today):
            reasons.append("follow_up")
        last = _as_datetime(m.get("last_mentioned_at"))
        if is_anniversary(m, today) and (last is None or last.date() != today):
            reasons.append("anniversary")
        if not reasons:
            continue
        if (m.get("sensitivity") == "tender" and rel < BROUGHT_UP and last is not None
                and now - last < timedelta(days=TENDER_COOLDOWN_DAYS)):
            continue
        event = _as_date(m.get("when_happened")) or _as_date(m.get("told_at")) or today
        arousal = float(m.get("arousal") or 0.0)
        half_life = RECENCY_HALF_LIFE_DAYS * (1.0 + arousal)
        recency = math.exp(-max(0, (today - event).days) * math.log(2) / half_life)
        score = (0.5 * min(1.0, rel * 2) + 0.3 * int(m.get("significance") or 0) / 10
                 + 0.1 * arousal + 0.1 * recency
                 + (0.5 if "follow_up" in reasons or "anniversary" in reasons else 0.0))
        offers.append(Offer(m, score, reasons))
    offers.sort(key=lambda o: -o.score)
    return offers[:MAX_OFFERED]


def _line(offer: Offer) -> str:
    m = offer.moment
    when = _as_date(m.get("when_happened"))
    told = _as_date(m.get("told_at"))
    stamp = f"{when.day} {when.strftime('%b %Y')}" if when else (
        f"told {told.day} {told.strftime('%b %Y')}" if told else "")
    notes = []
    if offer.tender:
        notes.append("tender, let them lead")
    if "follow_up" in offer.reasons:
        notes.append("worth asking how it went")
    if "anniversary" in offer.reasons:
        notes.append("its anniversary is around now")
    tail = f" ({'; '.join(notes)})" if notes else ""
    head = f"[{stamp}] " if stamp else ""
    return f"- {head}{' '.join(str(m.get('what') or '').split())}{tail}"


def render(offers: list[Offer]) -> str:
    if not offers:
        return ""
    return prompt_text("companion.recall_heading") + "\n" + "\n".join(_line(o) for o in offers)


# --------------------------------------------------------------------------- store

def load_active(conn, bot_id: str, user_id: str) -> list[dict[str, Any]]:
    if conn.execute(text("SELECT to_regclass(:t)"), {"t": TABLE}).scalar() is None:
        return []
    return [dict(r) for r in conn.execute(text(
        f"SELECT id, what, kind, when_happened, told_at, significance, arousal, sensitivity, "
        f"follow_up_after, last_mentioned_at, status FROM {TABLE} "
        "WHERE bot_id=:b AND user_id=:u AND status='active'"),
        {"b": bot_id, "u": person_key(user_id)}).mappings()]


def mark_offered(conn, bot_id: str, ids: list[str], now: datetime) -> None:
    if ids:
        conn.execute(text(
            f"UPDATE {TABLE} SET last_mentioned_at=:now, mention_count=mention_count+1, "
            "updated_at=:now WHERE bot_id=:b AND id = ANY(:ids)"),
            {"now": now, "b": bot_id, "ids": list(ids)})


def recall(engine: Any, bot_id: str, user_id: str, message: str, now: datetime) -> list[Offer]:
    """Select this turn's moments, from what this person told the bot, and record that they were offered."""
    with engine.connect() as conn:
        offers = select(load_active(conn, bot_id, user_id), message, now)
        mark_offered(conn, bot_id, [o.moment["id"] for o in offers], now)
        conn.commit()
    return offers
