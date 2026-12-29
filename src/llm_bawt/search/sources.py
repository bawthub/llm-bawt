"""What a bot can search, whichever provider answers (TASK-4683).

A bot picks a source, such as the web or Reddit. Which provider serves it is the
installation's business: ``factory.PROVIDERS`` names the sources each one has.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple


class Source(NamedTuple):
    """One source, and the choices a search of it takes. The tool's fields are built from these."""

    within: str  # what ``within`` names here
    #: What ``min_popularity`` counts, or empty where nothing is counted.
    popularity: str = ""
    recency: tuple[str, ...] = ("day", "week", "month")
    #: Whether posts can be counted over time instead of listed.
    counts: bool = False
    #: Anything else a bot must know before choosing it.
    note: str = ""

    @property
    def sorts(self) -> tuple[str, ...]:
        return ("relevance", "newest", *(("popular",) if self.popularity else ()))


#: In the order bots see them.
SOURCES: dict[str, Source] = {
    "web": Source("site"),
    "news": Source("site"),
    "reddit": Source("subreddit", popularity="upvotes"),
    "x": Source("account", popularity="likes", recency=("day", "week"), counts=True,
                note="last 7 days, operators work"),
    "youtube": Source("channel", popularity="views", note="deep reads transcripts"),
}


@dataclass(frozen=True)
class Filters:
    """How one search is narrowed. No ``source`` means all of them."""

    source: str | None = None
    within: str | None = None
    sort: str | None = None
    min_popularity: int | None = None
