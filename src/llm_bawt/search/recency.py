"""Recent results only: reading a result's date, and keeping what falls in the window asked for.

A provider's own day filter isn't enough: Brave's lets through stories a little over
a day old, and "past 24 hours" left in the words of a search finds pages that say
that instead of the topic (TASK-4677).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import SearchResult

#: The clients' ``time_range`` letters, with the name and length of each window.
WINDOWS = {
    "d": ("day", timedelta(days=1)),
    "w": ("week", timedelta(weeks=1)),
    "m": ("month", timedelta(days=31)),
    "y": ("year", timedelta(days=366)),
}
#: Asked of each provider when a window is set, since the date check drops some.
FETCH = 20

_UNITS = {"minute": 60, "min": 60, "hour": 3600, "hr": 3600, "day": 86400, "week": 604800, "month": 2592000}
# Yahoo runs the words together: "8hoursago ·".
_AGO = re.compile(r"\s*(\d+|an?)\s*(minute|min|hour|hr|day|week|month)s?\s*ago\b", re.IGNORECASE)

_SPAN = re.compile(
    r"\b(?:(?:in|from|within|over|during|for)\s+)?(?:the\s+)?"
    r"(?:(?:past|last)\s+(?:(?:\d+|few|couple\s+of)\s*)?(?:hours?|hrs?|h|days?|weeks?|months?)\b(?!\s+tonight)"
    r"|this\s+(?:morning|week|month)\b)"
    r"|(?<!\busa )\btoday(?:['’]s)?\b(?!\s+show)|\b(?:latest|breaking)\b",
    re.IGNORECASE)

#: Searched for when the question names no topic. News search matches words, so "headlines"
#: finds "Star Headlines Trade Market"; the wire service's name finds its stories wherever they run.
HEADLINES = "Reuters"
_NO_TOPIC = re.compile(
    r"(?:\W|\b(?:what|which|show|give|tell|me|s|is|are|the|a|of|in|on|for|and|any|all|some|top|main|major|big|biggest"
    r"|important|current|recent|new|general|daily|day|now|right|happening|going|news|headlines?|stor(?:y|ies))\b)+",
    re.IGNORECASE)


_ASKED = re.compile(r"\b(?:past|last)\s+(?:(\d+|few|couple\s+of)\s*)?(hour|hr|h|day|week|month)s?\b", re.IGNORECASE)
_THIS = re.compile(r"\b(?:today|this\s+(morning|week|month)|latest|breaking)\b", re.IGNORECASE)
_NEWS = re.compile(r"\b(?:news|headlines?|happen(?:ed|ing|s)?|announce(?:d|ments?)|stories|breaking)\b", re.IGNORECASE)


def asked_for(question: str) -> str | None:
    """The window a question names in its own words, as a letter: "AI news past 24 hours" is ``d``.

    "Today" or "latest" counts only beside a word for news: today's weather isn't in the news.
    """
    if span := _ASKED.search(question):
        count, unit = (span[1] or "1").lower(), span[2].lower()
        many = int(count) if count.isdigit() else 3
        length = many * _UNITS.get(unit, 3600)
        return next((letter for letter in "dwm" if length <= WINDOWS[letter][1].total_seconds()), "y")
    if (said := _THIS.search(question)) and _NEWS.search(question):
        if said[1]:
            return {"morning": "d", "week": "w", "month": "m"}[said[1].lower()]
        return "w" if said[0].lower() == "latest" else "d"
    return None


def time_range(value: str | None) -> str | None:
    """``day`` or ``d`` as a client's letter; None for no window. Raises ValueError for anything else."""
    wanted = str(value or "").strip().lower()
    if not wanted:
        return None
    for letter, (name, _) in WINDOWS.items():
        if wanted in (letter, name):
            return letter
    raise ValueError(f"Unknown time window {wanted[:20]!r}. Use day, week or month.")


def read_date(value: object) -> datetime | None:
    """A provider's or feed's date in UTC: RFC 2822, ISO, or "3 hours ago". None when it has none."""
    if not isinstance(value, str) or not value.strip():
        return None
    if ago := _AGO.match(value):
        count = int(ago[1]) if ago[1].isdigit() else 1
        try:
            return datetime.now(UTC) - timedelta(seconds=count * _UNITS[ago[2].lower()])
        except OverflowError:
            return None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        try:
            parsed = datetime.fromisoformat(value.strip())
        except ValueError:
            return None
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).astimezone(UTC)


def topic_words(query: str, window: str, now: datetime | None = None) -> str:
    """``query`` without the words the window already covers: "past 24 hours", "today", today's date."""
    now = now or datetime.now(UTC)
    # A day more on both ends: the asker's own date can differ from UTC's.
    days = [now + timedelta(days=1 - back) for back in range(WINDOWS[window][1].days + 3)] if window != "y" else []
    dates = {day.strftime("%Y-%m-%d") for day in days}
    for day in days:
        month = rf"(?:{day:%B}|{day:%b}\.?)"
        dates |= {rf"{month}\s+{day.day}(?:st|nd|rd|th)?(?:,?\s+{day.year})?", rf"{day.day}\s+{month}(?:\s+{day.year})?",
                  rf"{month}\s+{day.year}"}
    said = _SPAN.sub(" ", query)
    if dates:
        said = re.sub(rf"\b(?:(?:on|for|from)\s+)?(?:{'|'.join(sorted(dates, key=len, reverse=True))})(?!\w)", " ",
                      said, flags=re.IGNORECASE)
    said = re.sub(r"\s+", " ", re.sub(r"\(\s*\)|\"\s*\"", " ", said)).strip(" ,;:-?")
    return said if re.search(r"\w", said) else query


def news_words(query: str) -> str:
    """``query``, or the search that finds the day's main stories when it asks for headlines on no topic."""
    asks_for_news = re.search(r"\b(?:news|headlines?|stor(?:y|ies))\b", query, re.IGNORECASE)
    return HEADLINES if asks_for_news and _NO_TOPIC.fullmatch(query) else query


def within(results: list[SearchResult], window: str, now: datetime | None = None) -> list[SearchResult]:
    """The results dated inside ``window``, and the undated ones, in the order given."""
    since = (now or datetime.now(UTC)) - WINDOWS[window][1]
    return [result for result in results if result.published is None or result.published >= since]


def newest_first(results: list[SearchResult]) -> list[SearchResult]:
    """Newest first, undated last."""
    oldest = datetime.min.replace(tzinfo=UTC)
    return sorted(results, key=lambda result: result.published or oldest, reverse=True)


def nothing_recent(window: str) -> str:
    """What the bot is told when a window came back empty."""
    return (f"Nothing from the past {WINDOWS[window][0]} was found. Say so, or try other words; "
            "never present older stories as recent.")
