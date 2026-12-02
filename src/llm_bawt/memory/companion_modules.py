"""Companion modules: small prompts added only when their condition holds (TASK-2725 step 6).

Each module is a registry prompt (``companion.*``, bot-overridable). The
selector reads the user's message, this turn's recalled moments and whether
the conversation resumes after a long gap (TASK-2722's signal); it adds
nothing on an ordinary turn.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

UPSET = "companion.user_upset"
TENDER = "companion.tender_memory"
FOLLOW_UP = "companion.follow_up"
ANNIVERSARY = "companion.anniversary"
OPEN_THREAD = "companion.open_thread"
RESUMED = "companion.resumed"
ORDER = (UPSET, TENDER, RESUMED, FOLLOW_UP, ANNIVERSARY, OPEN_THREAD)

_DISTRESS = re.compile(
    r"\b(?:upset|sad|depress\w*|anxious|anxiety|panic\w*|crying|cried|awful|terrible|horrible|"
    r"miserable|overwhelm\w*|stressed|scared|afraid|lonely|alone|heartbroken|grie\w*|hurt\w*|"
    r"devastat\w*|furious|angry|hopeless|exhausted|can'?t cope|falling apart|rough (?:day|week)|"
    r"bad (?:day|news|week)|passed away|died|lost my|broke up|fired|laid off)\b",
    re.IGNORECASE,
)
_NEGATED = re.compile(r"\b(?:not|never|no longer|isn'?t|wasn'?t)\s+(?:\w+\s+)?$", re.IGNORECASE)


def sounds_upset(message: str) -> bool:
    """Cheap distress check on the user's own message; ignores 'not sad'-style negation."""
    for match in _DISTRESS.finditer(message or ""):
        if not _NEGATED.search(message[:match.start()][-30:]):
            return True
    return False


def select(message: str, offers: Iterable[Any], *, resumed: bool = False) -> list[str]:
    offers = list(offers)
    chosen = set()
    if sounds_upset(message):
        chosen.add(UPSET)
    if resumed:
        chosen.add(RESUMED)
    for offer in offers:
        if offer.tender:
            chosen.add(TENDER)
        if "follow_up" in offer.reasons:
            chosen.add(FOLLOW_UP)
        if "anniversary" in offer.reasons:
            chosen.add(ANNIVERSARY)
        if offer.moment.get("kind") == "open_thread" and "relevant" in offer.reasons:
            chosen.add(OPEN_THREAD)
    return [key for key in ORDER if key in chosen]
