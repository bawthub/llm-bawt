"""NewsAPI client for article search and top headlines.

Uses newsapi.org REST API:
- /v2/everything - Search articles by keyword across 150k+ sources
- /v2/top-headlines - Top headlines by country, category, or source
"""

import logging
from typing import Any

import httpx
from llm_bawt.settings_locations import INTEGRATIONS_SETTINGS

logger = logging.getLogger(__name__)

NEWSAPI_BASE = "https://newsapi.org/v2"
_MAX_PAGES = 5


class NewsAPIError(Exception):
    """NewsAPI could not answer. The message is shown to the bot."""


class NewsAPIClient:
    """NewsAPI (newsapi.org) client."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout: int = 10,
        language: str = "en",
    ):
        # Callers resolve the key (llm_bawt.search.credentials.resolve_key);
        # no env read here, so a disconnected key stays off.
        self._api_key = api_key or ""
        self._timeout = timeout
        self._language = language
        self._client: httpx.Client | None = None

    def _get_client(self) -> httpx.Client:
        """Lazy-initialize the HTTP client."""
        if self._client is None:
            self._client = httpx.Client(
                base_url=NEWSAPI_BASE,
                headers={
                    "Accept": "application/json",
                    "X-Api-Key": self._api_key,
                },
                timeout=self._timeout,
            )
        return self._client

    def _format_articles(self, articles: list[dict[str, Any]]) -> str:
        """Format NewsAPI articles for LLM consumption."""
        if not articles:
            return "No articles found."

        lines = [f"Found {len(articles)} articles:\n"]

        for i, article in enumerate(articles, 1):
            title = article.get("title") or "Untitled"
            url = article.get("url") or ""
            description = article.get("description") or ""
            published = article.get("publishedAt", "")
            source_name = article.get("source", {}).get("name", "")

            lines.append(f"{i}. **{title}**")
            meta_parts = []
            if source_name:
                meta_parts.append(source_name)
            if published:
                meta_parts.append(published[:10])
            if meta_parts:
                lines.append(f"   [{' | '.join(meta_parts)}]")
            if description:
                lines.append(f"   {description}")
            if url:
                lines.append(f"   {url}")
            lines.append("")

        return "\n".join(lines)

    def search(
        self,
        query: str,
        max_results: int = 5,
        sort_by: str = "publishedAt",
        from_date: str | None = None,
        to_date: str | None = None,
    ) -> str:
        """Search articles via /v2/everything.

        Args:
            query: Search keywords
            max_results: Number of results (max 100)
            sort_by: 'relevancy', 'popularity', or 'publishedAt'
            from_date: Oldest article date (ISO 8601, e.g. '2026-01-01')
            to_date: Newest article date (ISO 8601)

        Returns:
            Formatted string of articles
        """
        params: dict[str, Any] = {
            "q": query,
            "sortBy": sort_by,
            "language": self._language,
        }
        if from_date:
            params["from"] = from_date
        if to_date:
            params["to"] = to_date
        return self._fetch("/everything", params, max_results, "search")

    def headlines(
        self,
        query: str | None = None,
        max_results: int = 5,
        country: str = "us",
        category: str | None = None,
    ) -> str:
        """Get top headlines via /v2/top-headlines.

        Args:
            query: Optional keyword filter
            max_results: Number of results (max 100)
            country: 2-letter country code (e.g. 'us', 'gb', 'de')
            category: business, entertainment, general, health, science, sports, technology

        Returns:
            Formatted string of headlines
        """
        params: dict[str, Any] = {}
        if query:
            params["q"] = query
        if country:
            params["country"] = country.lower()
        if category:
            params["category"] = category.lower()
        return self._fetch("/top-headlines", params, max_results, "headlines")

    def _fetch(self, path: str, params: dict[str, Any], max_results: int, context: str) -> str:
        """Page through ``path`` until ``max_results`` distinct articles, and format them."""
        if not self._api_key:
            raise NewsAPIError(f"NewsAPI key not configured. Connect it in {INTEGRATIONS_SETTINGS}.")

        page_size = min(max_results, 100)
        articles: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        total_results = 0
        try:
            client = self._get_client()
            for page in range(1, _MAX_PAGES + 1):
                if len(articles) >= max_results:
                    break
                response = client.get(path, params={**params, "pageSize": page_size, "page": page})
                response.raise_for_status()
                data = response.json()
                if page == 1:
                    total_results = int(data.get("totalResults", 0) or 0)

                page_articles = data.get("articles", []) or []
                for article in page_articles:
                    key = str(article.get("url") or article.get("title") or "")
                    if key and key in seen_keys:
                        continue
                    seen_keys.add(key)
                    articles.append(article)

                if not page_articles or page * page_size >= total_results:
                    break

            return self._format_articles(articles[:max_results])

        except httpx.HTTPStatusError as e:
            raise self._http_error(e, context) from e
        except httpx.RequestError as e:
            logger.error(f"NewsAPI {context} request failed: {e}")
            raise NewsAPIError(f"NewsAPI request failed: {e}") from e

    @staticmethod
    def _http_error(e: httpx.HTTPStatusError, context: str) -> NewsAPIError:
        """What an HTTP error from NewsAPI means for the caller."""
        if e.response.status_code == 401:
            logger.error("NewsAPI key is invalid")
            return NewsAPIError("NewsAPI key is invalid.")
        elif e.response.status_code == 429:
            logger.warning("NewsAPI rate limit exceeded")
            return NewsAPIError("NewsAPI rate limit exceeded. Try again later.")
        else:
            logger.error(f"NewsAPI {context} HTTP error: {e}")
            return NewsAPIError(f"NewsAPI HTTP {e.response.status_code}")

    def is_available(self) -> bool:
        """Check if NewsAPI is configured."""
        return bool(self._api_key)

    def __del__(self) -> None:
        if self._client:
            self._client.close()
