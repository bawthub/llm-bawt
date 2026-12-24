"""Web fetch client for retrieving web page content via Crawl4AI.

Uses the Crawl4AI Docker service to fetch and extract markdown content
from web pages, including JS-rendered content.
"""

import logging
import os
import threading
import time

import httpx

from agent_bridge import crawl4ai_token

logger = logging.getLogger(__name__)

DEFAULT_CRAWL4AI_URL = "http://localhost:11235"
DEFAULT_MAX_CONTENT_CHARS = 50_000
DEFAULT_TIMEOUT = 30
AVAILABILITY_TTL_SECONDS = 60.0


class WebFetchError(Exception):
    """A page could not be fetched. The message is shown to the bot."""


class WebFetchClient:
    """Fetches web pages via Crawl4AI and returns markdown content."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: int = DEFAULT_TIMEOUT,
        max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
    ):
        self._base_url = (
            base_url
            or os.environ.get("LLM_BAWT_CRAWL4AI_URL", "")
            or DEFAULT_CRAWL4AI_URL
        )
        self._timeout = timeout
        self._max_content_chars = int(
            os.environ.get("LLM_BAWT_WEB_FETCH_MAX_CHARS", "")
            or max_content_chars
        )
        self._client: httpx.Client | None = None
        self._available: bool | None = None
        self._available_at: float | None = None

    def _get_client(self) -> httpx.Client:
        """Lazy-initialize the HTTP client."""
        if self._client is None:
            self._client = httpx.Client(
                base_url=self._base_url,
                headers={"Content-Type": "application/json"},
                timeout=self._timeout,
            )
        return self._client

    def fetch(self, url: str) -> str:
        """Fetch a URL and return its content as markdown.

        Args:
            url: Full URL to fetch (must start with http:// or https://).

        Returns:
            Formatted string with metadata header and markdown content.

        Raises:
            WebFetchError: The page could not be fetched; the message says why.
        """
        if not url or not url.startswith(("http://", "https://")):
            raise WebFetchError(f"Invalid URL: {url}")

        try:
            client = self._get_client()
            # Derived token file first, legacy env second (TASK-1476).
            headers = crawl4ai_token.auth_headers()

            response = client.post(
                "/crawl",
                json={
                    "urls": [url],
                    "browser_config": {
                        "type": "BrowserConfig",
                        "params": {"headless": True},
                    },
                    "crawler_config": {
                        "type": "CrawlerRunConfig",
                        "params": {"cache_mode": "bypass"},
                    },
                },
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()

            result = data["results"][0]
            if not result.get("success"):
                error_msg = result.get("error_message", "Unknown crawl error")
                raise WebFetchError(f"Could not fetch {url}: {error_msg}")

            # Extract markdown - can be a dict (v0.8+) or string (older)
            md_data = result.get("markdown", "")
            if isinstance(md_data, dict):
                markdown = md_data.get("raw_markdown", "")
            else:
                markdown = str(md_data)

            # Extract metadata
            metadata = result.get("metadata") or {}
            title = metadata.get("title", "")
            description = metadata.get("description", "")

            # Build formatted output
            lines = []
            if title:
                lines.append(f"Title: {title}")
            lines.append(f"URL: {result.get('url') or url}")
            if description:
                lines.append(f"Description: {description}")
            lines.append("")
            lines.append("---")
            lines.append("")

            header = "\n".join(lines)
            return _bound_output(header, markdown, self._max_content_chars)

        except httpx.HTTPStatusError as e:
            raise WebFetchError(self._http_problem(e)) from e
        except httpx.ConnectError as e:
            logger.error(f"Cannot connect to Crawl4AI at {self._base_url}")
            raise WebFetchError(
                f"Cannot connect to web fetch service at {self._base_url}. Is the crawl4ai container running?"
            ) from e
        except httpx.RequestError as e:
            logger.error(f"Web fetch request failed: {e}")
            raise WebFetchError(f"Web fetch request failed: {e}") from e

    @staticmethod
    def _http_problem(e: httpx.HTTPStatusError) -> str:
        """What an HTTP error from Crawl4AI means for the caller."""
        status = e.response.status_code
        if status == 401:
            return "Crawl4AI API token is invalid."
        elif status == 429:
            return "Crawl4AI rate limit exceeded. Try again later."
        else:
            logger.error(f"Crawl4AI HTTP error: {e}")
            # Say why (TASK-3471): a site's anti-bot 403 reaches us as a 500
            # whose detail is the only hint that another URL may work.
            detail = ""
            try:
                body = e.response.json()
                detail = str(body.get("detail") or body.get("error") or "") if isinstance(body, dict) else ""
            except Exception:
                detail = ""
            detail = " ".join(detail.split())[:200]
            return f"Crawl4AI HTTP {status}" + (f": {detail}" if detail else "")

    def is_available(self) -> bool:
        """Check if the Crawl4AI service is reachable (cached briefly, TASK-2672)."""
        now = time.monotonic()
        if self._available_at is not None and now - self._available_at < AVAILABILITY_TTL_SECONDS:
            return bool(self._available)
        try:
            client = self._get_client()
            resp = client.get("/health")
            ok = resp.status_code == 200
        except Exception:
            ok = False
        self._available, self._available_at = ok, now
        return ok

    def close(self) -> None:
        if self._client:
            self._client.close()
            self._client = None


# TASK-2672: one client per process. Bot setup used to build a client (and its
# connection pool) per bot instance, and a dropped one closed its sockets in a
# finalizer, which runs wherever GC happens, often on the event loop.
_shared: WebFetchClient | None = None
_shared_lock = threading.Lock()


def shared_client() -> WebFetchClient:
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = WebFetchClient()
        return _shared


_TRUNCATION_MARKER = "\n\n[Content truncated]"


def _bound_output(header: str, markdown: str, budget: int) -> str:
    """Join header and body so the whole result, marker included, fits budget."""
    budget = max(int(budget), 1)
    full = header + markdown
    if len(full) <= budget:
        return full
    if len(_TRUNCATION_MARKER) >= budget:
        return full[:budget]
    return full[: budget - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
