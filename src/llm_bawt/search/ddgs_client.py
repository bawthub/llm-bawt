"""DuckDuckGo search client.

Free search using the ddgs library (DuckDuckGo scraping).
No API key required, but subject to rate limiting.

Note: This is an unofficial library - for heavy production use,
consider Tavily or another official API.
"""

import logging
import random
import threading
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from .base import SearchError, SearchResult, SearchProvider, WebSearchClient
from .recency import read_date

if TYPE_CHECKING:
    from ddgs import DDGS

logger = logging.getLogger(__name__)

# ddgs raises its base exception with this exact message when every engine ran
# without error and found nothing; any other exception is a real failure.
_NO_RESULTS = "No results found."

# Left to itself ddgs also asks Bing, whose news rows are old and off topic with made-up dates.
# DuckDuckGo's own news often takes five seconds to say nothing, so it is only asked when Yahoo fails.
_NEWS_BACKENDS = ("yahoo", "duckduckgo")
# Every ddgs client poses as a random browser, and Yahoo gives about half of them a page without
# any news. One that got news keeps getting it, so only then does "nothing" mean nothing (TASK-4588).
_NEWS_BROWSERS = 6

# Brave's result page links through its own "/go/v1/…" redirects, so ddgs gets no page
# addresses from it, and one such engine is enough to fill the requested count (TASK-4582).
_SKIPPED_TEXT_BACKENDS = {"brave"}

# ddgs isn't safe to call concurrently: overlapping text()/news() calls from
# parallel tool calls can deadlock its engine pool and wedge the whole server
# (TASK-3530). Serialize every call process-wide.
_DDGS_CALL_LOCK = threading.Lock()


def _is_no_results(exc: Exception) -> bool:
    return type(exc).__name__ == "DDGSException" and str(exc) == _NO_RESULTS


def _text_backends() -> str:
    """The web engines to ask, shuffled because ddgs only rotates them itself in "auto"."""
    from ddgs.engines import ENGINES

    names = [name for name in ENGINES["text"] if name not in _SKIPPED_TEXT_BACKENDS]
    random.shuffle(names)
    return ",".join(names)


def _is_web_address(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.netloc)


# Suppress noisy ddgs internal logging (backend errors for Wikipedia, etc.)
logging.getLogger("ddgs").setLevel(logging.WARNING)
logging.getLogger("primp").setLevel(logging.WARNING)


def is_ddgs_available() -> bool:
    """Check if ddgs library is installed."""
    try:
        from ddgs import DDGS  # noqa: F401
        return True
    except ImportError:
        return False


class DuckDuckGoClient(WebSearchClient):
    """DuckDuckGo search via ddgs library.
    
    Free, no API key required. Good for development and light use.
    May be rate limited under heavy load.
    
    Note: ddgs uses multiple backends internally. Some may fail due to
    DNS issues or rate limiting. Errors from individual backends are
    logged but don't fail the overall search.
    """
    
    PROVIDER = SearchProvider.DUCKDUCKGO
    REQUIRES_API_KEY = False
    
    def __init__(self, max_results: int = 5, timeout: int = 10):
        super().__init__(max_results=max_results)
        self._client: "DDGS | None" = None
        self._gets_news = False
        self._timeout = timeout
    
    def _get_client(self) -> "DDGS":
        """Lazy-initialize the DDGS client with timeout."""
        if self._client is None:
            from ddgs import DDGS
            # Set timeout to avoid hanging on slow/broken backends
            self._client = DDGS(timeout=self._timeout)
        return self._client
    
    def search(
        self,
        query: str,
        max_results: int | None = None,
        region: str | None = None,
        time_range: str | None = None,
    ) -> list[SearchResult]:
        """Perform a DuckDuckGo web search.
        
        Args:
            query: Search query
            max_results: Max results (default: self.max_results)
            region: Region code like 'us-en', 'uk-en', etc.
            time_range: 'd', 'w', 'm' or 'y'
            
        Returns:
            List of SearchResult objects; empty only when the search found nothing.

        Raises:
            SearchError: The search couldn't run (library missing, rate limit,
                timeout, network), so a failure never reads as "no results".
        """
        # Worldwide by default
        return self._run("text", "search", query, max_results, region=region or "wt-wt", timelimit=time_range)

    def _run(self, method: str, what: str, query: str, max_results: int | None, **options) -> list[SearchResult]:
        """Call ddgs ``method`` and convert its rows; ``what`` names the search in errors."""
        if not is_ddgs_available():
            logger.error("ddgs library not installed. Install with: pip install ddgs")
            raise SearchError(self.PROVIDER, f"DuckDuckGo {what} is unavailable: the ddgs library isn't installed.")

        try:
            client = self._get_client()
            if method == "text":
                options["backend"] = _text_backends()
            with _DDGS_CALL_LOCK:
                raw_results = getattr(client, method)(
                    query, max_results=max_results or self.max_results, **options)

            results = [
                SearchResult(
                    title=raw.get("title", ""),
                    url=url,
                    snippet=raw.get("body", ""),
                    score=None,  # DuckDuckGo doesn't provide relevance scores
                    source=self.PROVIDER,
                    raw=raw,
                    published=read_date(raw.get("date")),
                )
                for raw in raw_results
                # ddgs has used both keys
                if _is_web_address(url := raw.get("href") or raw.get("url") or "")
            ]
        except Exception as e:
            if _is_no_results(e):
                return []
            # TASK-1619: report the failure; [] would read as an empty answer.
            if "ratelimit" in type(e).__name__.lower() or "ratelimit" in str(e).lower():
                logger.warning("DuckDuckGo %s rate limit hit", what)
                raise SearchError(self.PROVIDER, f"DuckDuckGo is rate limiting {what}es. Try again shortly.",
                                  status_code=429) from None
            logger.error("DuckDuckGo %s failed (%s)", what, type(e).__name__)
            raise SearchError(self.PROVIDER, f"DuckDuckGo {what} failed ({type(e).__name__}).") from None

        dropped = len(raw_results) - len(results)
        if dropped:
            logger.warning("DuckDuckGo %s: dropped %d of %d results without a web address",
                           what, dropped, len(raw_results))
            if not results:
                raise SearchError(self.PROVIDER, f"DuckDuckGo {what} failed: "
                                  "the results came back without web addresses. Try again.")
        logger.debug("DuckDuckGo %s '%s' returned %d results", what, query, len(results))
        return results

    def search_news(
        self,
        query: str,
        max_results: int | None = None,
        time_range: str | None = None,
    ) -> list[SearchResult]:
        """Search DuckDuckGo news.
        
        Args:
            query: Search query
            max_results: Max results
            time_range: 'd' (day), 'w' (week), 'm' (month), 'y' (year)
            
        Returns:
            List of SearchResult objects
        """
        def ask(engine: str) -> list[SearchResult]:
            return self._run("news", "news search", query, max_results, timelimit=time_range, backend=engine)

        first, fallback = _NEWS_BACKENDS
        try:
            for _ in range(_NEWS_BROWSERS):
                results = ask(first)
                self._gets_news = self._gets_news or bool(results)
                if self._gets_news:
                    return results
                self._client = None  # the next one poses as another browser
            return []
        except SearchError:
            return ask(fallback)

    def is_available(self) -> bool:
        """Check if DuckDuckGo search is available."""
        return is_ddgs_available()
