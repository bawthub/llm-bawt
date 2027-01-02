"""Publisher feeds and X (TASK-4679, TASK-4683)."""
from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from .base import SearchClient, SearchError, SearchProvider, SearchResult, on_site, site_name
from .recency import WINDOWS, read_date, topic_words
from .sources import Filters

#: X refuses a longer query, and a sentence rarely matches a post word for word.
_X_WORDS = 6
_X_PAGE = 10, 100
#: Seconds a search waits for slow feeds; under a deep search's own limit, so the quick ones count.
PATIENCE_S = 6.0
_X_OPERATOR = re.compile(r"(?:^|[\s(-])[a-z_]+:\S|[\"()]|\bOR\b|(?:^|\s)[-#@$]\w")


class FeedsClient(SearchClient):
    """The publishers' own feeds, read whole and searched here. No key, and every story is dated."""

    PROVIDER = SearchProvider.FEEDS

    def find(self, query: str, *, max_results: int | None = None, time_range: str | None = None,
             filters: Filters = Filters()) -> list[SearchResult]:
        from ..topic_reports import feeds
        from ..topic_reports.match import in_turn, merge, mostly

        fed = feeds.read(patience=PATIENCE_S)
        if not fed:
            raise SearchError(self.PROVIDER, "No news feed answered in time.")
        since = datetime.now(UTC) - WINDOWS[time_range or "w"][1]
        # A question's words rarely all fit in a headline, so most of them are enough.
        events = merge([story for stories in fed.values() for story in stories
                        if story.published and story.published >= since and mostly(story, query)], query)
        found = [SearchResult(title=story.title, url=story.url, snippet=story.summary, author=story.source,
                              source=self.PROVIDER, published=story.published)
                 for story in in_turn(event.stories for event in events)]
        if filters.within:
            found = on_site(found, site_name(filters.within))
        return found[:max_results or self.max_results]


class XSearchClient(SearchClient):
    """One paid page of posts from the last seven days."""

    PROVIDER = SearchProvider.X
    REQUIRES_API_KEY = True

    def __init__(self, config: Any, max_results: int = 5):
        super().__init__(max_results=max_results)
        self._config = config

    def find(self, query: str, *, max_results: int | None = None, time_range: str | None = None,
             filters: Filters = Filters()) -> list[SearchResult]:
        from ..integrations.x_api import XApiError, recent_search

        smallest, largest = _X_PAGE
        try:
            posts = recent_search(
                self._config, x_query(query, filters),
                max_results=min(max(max_results or self.max_results, smallest), largest),
                since=x_since(time_range), sort_order="recency" if filters.sort == "newest" else "relevancy",
                # Names cost extra, so only a search of X itself pays for them.
                include_authors=filters.source == "x")
        except XApiError as error:
            raise SearchError(self.PROVIDER, str(error), rejected=error.code == "unauthorized") from None
        return [SearchResult(title=" ".join(post["text"].split())[:80], url=post["url"], snippet=post["text"],
                             author=_author(post), popularity=post["likes"],
                             source=self.PROVIDER, published=read_date(post["created_at"]),
                             note="has pictures or video; web_fetch the url to get them" if post["media"] else None)
                for post in posts]


def _author(post: dict[str, Any]) -> str | None:
    who = post.get("author") or {}
    if not who.get("username"):
        return None
    followers = who.get("followers")
    return f"@{who['username']}{f' ({followers} followers)' if followers is not None else ''}"


def x_since(time_range: str | None) -> datetime | None:
    """X only has seven days, so only a day is shorter than everything."""
    return datetime.now(UTC) - WINDOWS["d"][1] if time_range == "d" else None


def x_query(question: str, filters: Filters = Filters()) -> str:
    """The query as X wants it. Operators or a few words chosen for X go as they are, a sentence as its topic."""
    said = question.strip()
    if filters.source != "x" or not _X_OPERATOR.search(said) and len(said.split()) > _X_WORDS:
        said = _topic(said)
    if filters.within:
        said += f" from:{account_name(filters.within)}"
    if filters.min_popularity:
        said += f" min_likes:{filters.min_popularity}"
    return said if "is:retweet" in said else f"{said} -is:retweet"


def account_name(said: str) -> str:
    """``@nasa`` or its address as ``nasa``."""
    found = re.fullmatch(r"(?:https?://)?(?:(?:www\.)?(?:x|twitter)\.com/)?@?(\w{1,15})/?", said.strip())
    if not found:
        raise SearchError(SearchProvider.X, f"{said[:40]!r} isn't an X account name.")
    return found[1]


def _topic(question: str) -> str:
    """The question's own topic words: X wants every word of a query in one post."""
    from ..retrieval.query import topic_terms

    said = topic_words(re.sub(r"(?i:\b(?:on\s+)?(?:twitter|tweets?|x\.com)\b|\bposts?\b)|\bon X\b", " ", question), "w")
    short = re.findall(r"\b[A-Z]{2}\b", said)  # AI, EU: too short for topic_terms
    words = list(dict.fromkeys([word.lower() for word in short] + topic_terms(said)))[:_X_WORDS]
    return " ".join(words) or "news"
