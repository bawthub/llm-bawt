"""Companion modules: small prompts added only when their condition holds (TASK-2725 step 6).

Each module is a registry prompt (``companion.*``, bot-overridable). The
selector reads the user's message and this turn's recalled moments; it adds
nothing on an ordinary turn. ``companion.resumed`` is not selected here: it
rides TASK-2722's per-turn gap note on the current user message.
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
ORDER = (UPSET, TENDER, FOLLOW_UP, ANNIVERSARY, OPEN_THREAD)

_DISTRESS = re.compile(
    r"\b(?:upset|sad|depress\w*|anxious|anxiety|panic\w*|crying|cried|awful|terrible|horrible|"
    r"miserable|overwhelm\w*|stressed|scared|afraid|lonely|alone|heartbroken|grie\w*|hurt\w*|"
    r"devastat\w*|furious|angry|hopeless|exhausted|can'?t cope|falling apart|rough (?:day|week)|"
    r"bad (?:day|news|week)|passed away|died|lost my|broke up|fired|laid off)\b",
    re.IGNORECASE,
)
# Nerves and strain that also come with good news ("excited and a bit scared").
# Beside a current good feeling they are not distress; every other word above is.
_NERVES = re.compile(r"(?:anxious|anxiety|overwhelm\w*|stressed|scared|afraid|exhausted)$", re.IGNORECASE)
_GOOD = re.compile(
    r"\b(?:excit(?:ed|ing)|thrilled|happy|glad|delighted|proud|stoked|pumped|psyched|hyped|"
    r"over the moon|can'?t wait|looking forward)\b",
    re.IGNORECASE,
)
_GOOD_REACH = 80  # characters either side of the nervous word
_NEGATED = re.compile(r"\b(?:not|never|no longer|isn'?t|wasn'?t)\s+(?:\w+\s+)?$", re.IGNORECASE)
# "I was excited, now I'm scared" is not a good feeling now.
_NOT_NOW = re.compile(
    r"\b(?:not|never|no longer|isn'?t|aren'?t|wasn'?t|don'?t|was|were|used to be)\s+(?:\w+\s+)?$",
    re.IGNORECASE,
)


def _beside_good_feeling(message: str, start: int, end: int) -> bool:
    return any(
        good.start() - end <= _GOOD_REACH and start - good.end() <= _GOOD_REACH
        and not _NOT_NOW.search(message[:good.start()][-30:])
        for good in _GOOD.finditer(message)
    )


def sounds_upset(message: str) -> bool:
    """Cheap distress check on the user's own message.

    Ignores 'not sad'-style negation, and nerves that come with a good feeling.
    """
    message = (message or "").replace("\u2019", "'")
    for match in _DISTRESS.finditer(message):
        if _NEGATED.search(message[:match.start()][-30:]):
            continue
        if _NERVES.match(match.group()) and _beside_good_feeling(message, *match.span()):
            continue
        return True
    return False


def select(message: str, offers: Iterable[Any]) -> list[str]:
    offers = list(offers)
    chosen = set()
    if sounds_upset(message):
        chosen.add(UPSET)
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
