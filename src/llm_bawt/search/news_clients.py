"""Sources only the deep search asks: publisher feeds and X (TASK-4679)."""
from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

from .base import SearchClient, SearchError, SearchProvider, SearchResult
from .recency import WINDOWS, read_date, topic_words

#: X refuses a longer query, and a sentence rarely matches a post word for word.
_X_WORDS = 6
_X_PAGE = 10


class FeedsClient(SearchClient):
    """The publishers' own feeds, read whole and searched here. No key, and every story is dated."""

    PROVIDER = SearchProvider.FEEDS

    def search(self, query: str, max_results: int | None = None, region: str | None = None) -> list[SearchResult]:
        return self.search_news(query, max_results=max_results)

    def search_news(self, query: str, max_results: int | None = None,
                    time_range: str | None = None) -> list[SearchResult]:
        from ..topic_reports.news import from_feeds

        since = datetime.now(UTC) - WINDOWS[time_range or "w"][1]
        return [SearchResult(title=story.title, url=story.url, snippet=f"{story.source}: {story.summary}",
                             source=self.PROVIDER, published=story.published)
                for story in from_feeds(query, since)[:max_results or self.max_results]]


class XSearchClient(SearchClient):
    """One paid page of posts from the last seven days."""

    PROVIDER = SearchProvider.X
    REQUIRES_API_KEY = True

    def __init__(self, config: Any, max_results: int = 5):
        super().__init__(max_results=max_results)
        self._config = config

    def search(self, query: str, max_results: int | None = None, region: str | None = None) -> list[SearchResult]:
        return self.search_news(query, max_results=max_results)

    def search_news(self, query: str, max_results: int | None = None,
                    time_range: str | None = None) -> list[SearchResult]:
        from ..integrations.x_api import XApiError, recent_search

        start = None
        if time_range == "d":
            start = (datetime.now(UTC) - timedelta(days=1)).isoformat(timespec="seconds")
        try:
            found = recent_search(self._config, x_query(query), max_results=_X_PAGE, start_time=start,
                                  sort_order="relevancy")
        except XApiError as error:
            raise SearchError(self.PROVIDER, str(error)) from None
        return [SearchResult(title=" ".join(post["text"].split())[:80], url=post["url"],
                             snippet=f"{post['likes'] or 0} likes, {post['reposts'] or 0} reposts\n{post['text']}",
                             source=self.PROVIDER, published=read_date(post["created_at"]))
                for post in found["results"]]


def x_query(question: str) -> str:
    """The question's own topic words: X wants every word of a query in one post."""
    from ..retrieval.query import topic_terms

    said = topic_words(re.sub(r"\b(?:on\s+)?(?:twitter|tweets?|x\.com)\b|\bon X\b|\bposts?\b", " ", question), "w")
    short = re.findall(r"\b[A-Z]{2}\b", said)  # AI, EU: too short for topic_terms
    words = list(dict.fromkeys([word.lower() for word in short] + topic_terms(said)))[:_X_WORDS]
    return f"{' '.join(words) or 'news'} -is:retweet"
