"""The search clients' shared interface: one ``find`` for every provider."""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from urllib.parse import urlsplit

from .sources import SOURCES, Filters


class SearchProvider(str, Enum):
    """Available search providers."""
    DUCKDUCKGO = "duckduckgo"
    TAVILY = "tavily"
    BRAVE = "brave"
    REDDIT = "reddit"
    FEEDS = "feeds"
    X = "x"
    YOUTUBE = "youtube"


class SearchError(Exception):
    """A provider answered with a failure instead of results.

    Raised rather than returning ``[]`` so a caller can tell "the provider
    failed" from "the provider found nothing". The message is user-facing and
    never contains the API key.
    """

    def __init__(self, provider: SearchProvider, message: str, status_code: int | None = None, *,
                 rejected: bool = False):
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        #: The key itself was refused, so nothing works until it is replaced.
        self.rejected = rejected


@dataclass
class SearchResult:
    """A single search result.

    ``source`` is the provider that found it, and ``kind`` the source a bot
    picks (``sources.SOURCES``). ``published``, ``author`` and ``popularity``
    are there when the provider says.
    """
    title: str
    url: str
    snippet: str
    score: float | None = None
    source: SearchProvider | None = None
    raw: dict[str, Any] | None = field(default=None, repr=False)
    published: datetime | None = None
    kind: str | None = None
    author: str | None = None
    popularity: int | None = None
    #: What the reader must know about this result, such as a video without a transcript.
    note: str | None = None

    def to_dict(self, *, dated: bool = False) -> dict[str, Any]:
        """What a bot reads, the same for every source; ``dated`` marks a result without a date "undated"."""
        said = {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "source": self.kind or (self.source.value if self.source else None),
            "author": self.author,
            "published": self.published_text(dated=dated),
            "popularity": self.popularity_text(),
            "note": self.note,
        }
        return {name: value for name, value in said.items() if value is not None}

    def published_text(self, *, dated: bool = False) -> str | None:
        if self.published is None:
            return "undated" if dated else None
        return self.published.isoformat(timespec="minutes")

    def popularity_text(self) -> str | None:
        if self.popularity is None:
            return None
        unit = SOURCES[self.kind].popularity if self.kind in SOURCES else ""
        return f"{self.popularity} {unit}".strip()


class SearchClient(ABC):
    """One provider's searches."""

    PROVIDER: SearchProvider

    #: Whether this provider requires an API key.
    REQUIRES_API_KEY: bool = False

    def __init__(self, max_results: int = 5):
        """``max_results``: the default for one search."""
        self.max_results = max_results

    @abstractmethod
    def find(self, query: str, *, max_results: int | None = None, time_range: str | None = None,
             filters: Filters = Filters()) -> list[SearchResult]:
        """Search as ``filters`` say. ``time_range`` is a ``recency.WINDOWS`` letter.

        The caller drops what falls outside the window or under ``min_popularity``
        and sorts; a client passes on what its provider can do itself.
        """

    def is_available(self) -> bool:
        """Whether this client has what it needs to search."""
        return True


class WebSearchClient(SearchClient):
    """A general search engine: web pages and news."""

    @abstractmethod
    def search(self, query: str, max_results: int | None = None, region: str | None = None,
               time_range: str | None = None) -> list[SearchResult]:
        """Search web pages. ``region``: a code such as 'us-en'."""

    @abstractmethod
    def search_news(self, query: str, max_results: int | None = None,
                    time_range: str | None = None) -> list[SearchResult]:
        """Search news stories."""

    def find(self, query: str, *, max_results: int | None = None, time_range: str | None = None,
             filters: Filters = Filters()) -> list[SearchResult]:
        # With nothing named, a window means news: a web page's date says little.
        news = filters.source == "news" or filters.source is None and time_range is not None
        if not filters.within:
            search = self.search_news if news else self.search
            return search(query, max_results=max_results, time_range=time_range)
        # News searches ignore "site:", so one site's stories come from its dated pages.
        site = site_name(filters.within)
        found = self.search_site(site, query, max_results, time_range or ("m" if news else None))
        return on_site(found, site)

    def search_site(self, site: str, query: str, max_results: int | None,
                    time_range: str | None) -> list[SearchResult]:
        """Search one site's pages."""
        return self.search(f"site:{site} {query}", max_results=max_results, time_range=time_range)


def site_name(said: str) -> str:
    """``https://www.bbc.co.uk/news`` as ``bbc.co.uk``."""
    said = said.strip().lower().removeprefix("site:")
    return re.split(r"[/?#:]", said.split("://", 1)[-1], maxsplit=1)[0].removeprefix("www.")


def on_site(results: list[SearchResult], site: str) -> list[SearchResult]:
    """The results from ``site`` or its subdomains."""
    def host(result: SearchResult) -> str:
        try:
            return (urlsplit(result.url).hostname or "").removeprefix("www.")
        except ValueError:
            return ""

    return [result for result in results if (name := host(result)) == site or name.endswith(f".{site}")]
