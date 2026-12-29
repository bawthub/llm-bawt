"""Reddit search client implementation using Reddit OAuth API."""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from .base import SearchClient, SearchError, SearchProvider, SearchResult
from .sources import Filters

logger = logging.getLogger(__name__)

REDDIT_AUTH_URL = "https://www.reddit.com/api/v1/access_token"
REDDIT_API_BASE = "https://oauth.reddit.com"


_SORTS = {"newest": "new", "popular": "top"}
_TIMES = {"d": "day", "w": "week", "m": "month", "y": "year"}


def subreddit_name(said: str) -> str:
    """``r/sewing`` or its address as ``sewing``."""
    found = re.search(r"(?:^|/)r/([A-Za-z0-9_]+)", said) or re.fullmatch(r"\s*([A-Za-z0-9_]+)\s*", said)
    if not found:
        raise SearchError(SearchProvider.REDDIT, f"{said[:40]!r} isn't a subreddit name.")
    return found[1]


def is_reddit_available() -> bool:
    """Check if httpx is installed (core dependency)."""
    try:
        import httpx  # noqa: F401
        return True
    except ImportError:
        return False


class RedditSearchClient(SearchClient):
    """Search client backed by Reddit's official OAuth API."""

    PROVIDER = SearchProvider.REDDIT
    REQUIRES_API_KEY = True

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        user_agent: str = "llm-bawt/0.1",
        max_results: int = 5,
        timeout: int = 10,
    ):
        super().__init__(max_results=max_results)
        self._client_id = client_id
        self._client_secret = client_secret
        self._user_agent = user_agent.strip() or "llm-bawt/0.1"
        self._timeout = timeout
        self._client: httpx.Client | None = None
        self._access_token: str | None = None
        self._token_expires_at: datetime | None = None

    def _get_client(self) -> httpx.Client:
        """Lazy-initialize the HTTP client."""
        if self._client is None:
            self._client = httpx.Client(timeout=self._timeout)
        return self._client

    def _token_is_valid(self) -> bool:
        """Return True if cached token exists and is not near expiry."""
        if not self._access_token or not self._token_expires_at:
            return False
        return datetime.now(UTC) < self._token_expires_at

    def _ensure_token(self) -> bool:
        """Fetch OAuth token if needed."""
        if self._token_is_valid():
            return True
        if not self._client_id or not self._client_secret:
            logger.error("Reddit client credentials not configured")
            raise SearchError(self.PROVIDER, "Reddit search is unavailable: client credentials aren't configured.")

        try:
            client = self._get_client()
            response = client.post(
                REDDIT_AUTH_URL,
                auth=(self._client_id, self._client_secret),
                data={"grant_type": "client_credentials"},
                headers={
                    "User-Agent": self._user_agent,
                    "Content-Type": "application/x-www-form-urlencoded",
                },
            )
            response.raise_for_status()
            data = response.json()

            token = data.get("access_token", "")
            expires_in = int(data.get("expires_in", 3600))
            if not token:
                logger.error("Reddit token response missing access_token")
                raise SearchError(self.PROVIDER, "Reddit authentication failed: no access token was returned.")

            # Refresh 60s before expiry.
            self._access_token = token
            self._token_expires_at = datetime.now(UTC) + timedelta(seconds=max(60, expires_in - 60))
            return True

        except SearchError:
            raise
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            logger.error("Reddit authentication failed (HTTP %s)", status)
            raise SearchError(self.PROVIDER, f"Reddit authentication failed (HTTP {status}).", status,
                              rejected=status == 401) from None
        except Exception as e:
            logger.error("Reddit authentication failed (%s)", type(e).__name__)
            raise SearchError(self.PROVIDER, f"Reddit authentication failed ({type(e).__name__}).") from None

    def _build_result(self, raw: dict[str, Any]) -> SearchResult:
        """Convert Reddit listing child.data into SearchResult."""
        subreddit = raw.get("subreddit_name_prefixed") or raw.get("subreddit") or "r/unknown"
        score = raw.get("score")
        comments = raw.get("num_comments")
        created_utc = raw.get("created_utc")

        meta_bits: list[str] = [str(subreddit)]
        if score is not None:
            meta_bits.append(f"score {score}")
        if comments is not None:
            meta_bits.append(f"{comments} comments")
        published = None
        if created_utc:
            try:
                published = datetime.fromtimestamp(float(created_utc), tz=UTC)
            except (TypeError, ValueError, OverflowError, OSError):
                pass

        title = str(raw.get("title") or "").strip()
        body = str(raw.get("selftext") or "").strip()
        snippet = " | ".join(meta_bits)
        if body:
            body_one_line = " ".join(body.split())
            snippet = f"{snippet}\n{body_one_line[:400]}"

        permalink = str(raw.get("permalink") or "")
        url = f"https://www.reddit.com{permalink}" if permalink else str(raw.get("url") or "")

        return SearchResult(
            title=title,
            url=url,
            snippet=snippet,
            score=None,
            source=self.PROVIDER,
            raw=raw,
            published=published,
            author=f"u/{raw['author']}" if raw.get("author") else None,
            popularity=score if isinstance(score, int) else None,
        )

    def find(self, query: str, *, max_results: int | None = None, time_range: str | None = None,
             filters: Filters = Filters()) -> list[SearchResult]:
        """Search Reddit posts, all of them or one subreddit's."""
        if not query.strip():
            return []
        self._ensure_token()
        max_results = max_results or self.max_results
        subreddit = subreddit_name(filters.within) if filters.within else None
        try:
            response = self._get_client().get(
                f"{REDDIT_API_BASE}{f'/r/{subreddit}' if subreddit else ''}/search",
                params={
                    "q": query,
                    "sort": _SORTS.get(filters.sort or "", "relevance"),
                    "t": _TIMES.get(time_range or "", "all"),
                    # The caller drops posts with too few upvotes.
                    "limit": 100 if filters.min_popularity else min(max(max_results, 25), 100),
                    "raw_json": 1,
                    "restrict_sr": "true" if subreddit else "false",
                    "type": "link",
                },
                headers={"Authorization": f"Bearer {self._access_token}", "User-Agent": self._user_agent},
            )
            response.raise_for_status()
            posts = [child.get("data", {}) for child in response.json().get("data", {}).get("children", [])]
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            logger.error("Reddit search failed (HTTP %s)", status)
            if subreddit and status in (301, 302, 403, 404):
                raise SearchError(self.PROVIDER, f"r/{subreddit} doesn't exist or is private.", status) from None
            raise SearchError(self.PROVIDER, f"Reddit search failed (HTTP {status}).", status) from None
        except Exception as e:
            logger.error("Reddit search failed (%s)", type(e).__name__)
            raise SearchError(self.PROVIDER, f"Reddit search failed ({type(e).__name__}).") from None
        if filters.min_popularity:
            posts = [post for post in posts if (post.get("score") or 0) >= filters.min_popularity]
        return [self._build_result(post) for post in posts[:max_results]]

    def is_available(self) -> bool:
        """Check if Reddit search is configured and available."""
        return is_reddit_available() and bool(self._client_id and self._client_secret)

    def __del__(self):
        """Clean up HTTP client on deletion."""
        if self._client:
            self._client.close()
