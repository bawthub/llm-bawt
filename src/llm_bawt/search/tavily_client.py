"""Tavily search client.

Production-ready search API designed specifically for LLM agents.
Provides relevance scores and optionally LLM-generated answers.

Requires API key: https://tavily.com/
Free tier: 1,000 searches/month
"""

import logging
from typing import TYPE_CHECKING

from .base import SearchError, SearchResult, SearchProvider, WebSearchClient
from .recency import read_date

if TYPE_CHECKING:
    from tavily import TavilyClient as TavilyAPI

logger = logging.getLogger(__name__)


def is_tavily_available() -> bool:
    """Check if tavily-python library is installed."""
    try:
        from tavily import TavilyClient  # noqa: F401
        return True
    except ImportError:
        return False


def _window(time_range: str | None) -> dict[str, str]:
    if time_range is None:
        return {}
    ranges = {"d": "day", "w": "week", "m": "month", "y": "year"}
    if time_range not in ranges:
        raise ValueError("time_range must be one of d, w, m, y")
    return {"time_range": ranges[time_range]}


class TavilyClient(WebSearchClient):
    """Tavily search client - optimized for LLM agents.
    
    Features:
    - Relevance scores for each result
    - Optional AI-generated answer summary
    - Fast response times (~180ms p50)
    - Clean, structured responses
    
    Configure the API key through a stored Tavily connection.
    LLM_BAWT_TAVILY_API_KEY is a deprecated environment fallback.
    """
    
    PROVIDER = SearchProvider.TAVILY
    REQUIRES_API_KEY = True
    
    def __init__(
        self, 
        api_key: str,
        max_results: int = 5,
        include_answer: bool = False,
        search_depth: str = "basic",
    ):
        """Initialize Tavily client.
        
        Args:
            api_key: Tavily API key
            max_results: Default max results per search
            include_answer: Whether to request AI-generated answer summary
            search_depth: 'basic' (1 credit) or 'advanced' (2 credits)
        """
        super().__init__(max_results=max_results)
        self._api_key = api_key
        self._include_answer = include_answer
        self._search_depth = search_depth
        self._client: "TavilyAPI | None" = None
    
    def _get_client(self) -> "TavilyAPI":
        """Lazy-initialize the Tavily client."""
        if self._client is None:
            from tavily import TavilyClient as TavilyAPI
            self._client = TavilyAPI(api_key=self._api_key)
        return self._client
    
    def search(
        self,
        query: str,
        max_results: int | None = None,
        region: str | None = None,
        time_range: str | None = None,
    ) -> list[SearchResult]:
        """Perform a Tavily web search.
        
        Args:
            query: Search query
            max_results: Max results (default: self.max_results)
            region: Not used by Tavily, included for interface compatibility
            time_range: 'd', 'w', 'm' or 'y'
            
        Returns:
            List of SearchResult objects with relevance scores
        """
        return self._run("search", query, max_results, include_answer=self._include_answer, **_window(time_range))

    def search_site(self, site: str, query: str, max_results: int | None,
                    time_range: str | None) -> list[SearchResult]:
        """Tavily takes the site as an option, not as "site:" in the words."""
        return self._run("search", query, max_results, include_domains=[site], **_window(time_range))

    def _run(self, what: str, query: str, max_results: int | None, **options) -> list[SearchResult]:
        """Call Tavily and convert its results; ``what`` names the search in errors."""
        if not is_tavily_available():
            logger.error("tavily-python not installed. Install with: pip install tavily-python")
            raise SearchError(self.PROVIDER, f"Tavily {what} is unavailable: tavily-python isn't installed.")

        if not self._api_key:
            logger.error("Tavily API key not configured")
            raise SearchError(self.PROVIDER, f"Tavily {what} is unavailable: no API key is configured.")

        try:
            response = self._get_client().search(
                query=query,
                max_results=max_results or self.max_results,
                search_depth=self._search_depth,
                **options,
            )
            results = [
                SearchResult(
                    title=raw.get("title", ""),
                    url=raw.get("url", ""),
                    snippet=raw.get("content", ""),
                    score=raw.get("score"),  # Tavily provides relevance scores
                    source=self.PROVIDER,
                    raw=raw,
                    published=read_date(raw.get("published_date")),
                )
                for raw in response.get("results", [])
            ]
            logger.debug("Tavily %s '%s' returned %d results", what, query, len(results))
            return results

        except Exception as e:
            logger.error("Tavily %s failed (%s)", what, type(e).__name__)
            raise SearchError(self.PROVIDER, f"Tavily {what} failed ({type(e).__name__}).",
                              rejected=type(e).__name__ == "InvalidAPIKeyError") from None

    def search_news(
        self,
        query: str,
        max_results: int | None = None,
        time_range: str | None = None,
    ) -> list[SearchResult]:
        """Search for news using Tavily.
        
        Tavily has no dedicated news endpoint; this filters by topic.
        
        Args:
            query: Search query
            max_results: Max results
            time_range: Time filter (Tavily supports 'd', 'w', 'm', 'y')
            
        Returns:
            List of SearchResult objects
        """
        return self._run("news search", query, max_results, topic="news", **_window(time_range))

    def is_available(self) -> bool:
        """Check if Tavily is properly configured."""
        return is_tavily_available() and bool(self._api_key)
