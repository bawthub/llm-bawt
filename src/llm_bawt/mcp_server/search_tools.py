"""Web search and page reading MCP tools (registered via import side-effect from server.py).

Exposes ``web_search`` to every agent bot on the bawthub MCP server. This is the
local replacement for the Claude CLI's Anthropic *server-side* ``WebSearch``
tool, which only works against api.anthropic.com and hangs on the proxy path
(grok / openai bots). With no provider specified it fans the query out to every
configured provider in parallel (Brave + Reddit + Tavily as available) and
returns the merged, source-tagged results.

``web_fetch`` opens one public page. It works while computer access is off, when
the crawl4ai server is gone because its browser can reach the home network.
"""

from __future__ import annotations

import logging
from typing import Literal

from mcp.types import ToolAnnotations

from .registry import mcp
from .tool_access import Access

logger = logging.getLogger(__name__)


def _x_error(query: str, exc: Exception) -> dict:
    from llm_bawt.integrations.x_api import XApiError

    if isinstance(exc, XApiError):
        return {"provider": "x", "query": query, "count": 0, "results": [],
                "error_code": exc.code, "error": str(exc)}
    logger.warning("X request failed unexpectedly")
    return {"provider": "x", "query": query, "count": 0, "results": [],
            "error_code": "internal_error", "error": "X request failed unexpectedly; check service health."}


@mcp.tool(
    name="x_search",
    access=Access.NOT_HISTORY,
    description=(
        "Paid X search, last 7 days, 10–100 posts/page. sort_order=relevancy for summaries; "
        "min_likes:/min_reposts: (not min_faves). include_authors adds handles at extra cost."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def x_search(
    query: str,
    max_results: int = 10,
    start_time: str | None = None,
    end_time: str | None = None,
    next_token: str | None = None,
    sort_order: str = "recency",
    include_authors: bool = False,
) -> dict:
    """Search public X posts from the last seven days (paid, one page per call).

    sort_order: recency (newest first) or relevancy (X-ranked; best for summaries).
    Operators: from:, -is:retweet, -is:reply, lang:en, has:links, is:verified,
    min_likes:N, min_reposts:N (API names; min_faves/min_retweets are rejected).
    Results carry like/repost/reply/quote counts. include_authors adds usernames
    and follower counts (extra billed user reads). Never falls back to web search.
    """
    import asyncio

    from llm_bawt.integrations import x_api
    from llm_bawt.utils.config import config

    try:
        return await asyncio.to_thread(
            x_api.recent_search, config, query, max_results=max_results,
            start_time=start_time, end_time=end_time, next_token=next_token,
            sort_order=sort_order, include_authors=include_authors,
        )
    except Exception as exc:  # noqa: BLE001 - mapped to a structured, token-free error
        return _x_error(query, exc)


@mcp.tool(
    name="x_counts",
    access=Access.NOT_HISTORY,
    description="Paid X post counts per minute|hour|day, last 7 days. Find peaks, then x_search them.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def x_counts(
    query: str,
    granularity: str = "hour",
    start_time: str | None = None,
    end_time: str | None = None,
    next_token: str | None = None,
) -> dict:
    """Count X posts matching a query per minute|hour|day over the last seven days.

    Returns no posts: use it to size a topic and find peaks, then x_search those
    windows with sort_order=relevancy. Same operators and time rules as x_search.
    """
    import asyncio

    from llm_bawt.integrations import x_api
    from llm_bawt.utils.config import config

    try:
        return await asyncio.to_thread(
            x_api.recent_counts, config, query, granularity=granularity,
            start_time=start_time, end_time=end_time, next_token=next_token,
        )
    except Exception as exc:  # noqa: BLE001
        return _x_error(query, exc)


def _caller_bot() -> str | None:
    """The bot the model steps are charged to; None when the call isn't signed."""
    from .bot_access_identity import trusted_caller

    try:
        caller = trusted_caller()
    except Exception:  # noqa: BLE001 - a usage label only
        return None
    return (caller.bot_id or None) if caller else None


# Allow clients to dispatch independent calls together; providers still enforce pacing.
@mcp.tool(
    name="web_search",
    access=Access.NOT_HISTORY,
    description=(
        "Search the web. depth=deep: ask one full question; every source is searched, pages read "
        "and the best exact quotes returned, in several seconds. depth=quick: snippets, for one simple fact; "
        "provider (brave|reddit|tavily|duckduckgo) and max_results are quick only. "
        "Set recency for any news/today/latest/past 24 hours request. None found: say so."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def web_search(
    query: str,
    max_results: int = 5,
    provider: str | None = None,
    recency: Literal["day", "week", "month"] | None = None,
    depth: Literal["deep", "quick"] | None = None,
) -> dict:
    """Search the live web, deeply (``search/deep.py``) or for quick snippets.

    A quick search with no ``provider`` fans the query out to every configured provider in
    parallel and merges the results, each tagged with its source. Use this for
    current events, docs, or anything outside the model's training data. For
    a page's contents, use ``web_fetch``.

    Args:
        query: The search query.
        max_results: Max results to request per provider (default 5).
        provider: Optional single provider to restrict to — one of
            ``brave``, ``reddit``, ``tavily``, ``duckduckgo``. Omit to fan out
            to all configured providers.
        recency: Only news from the past ``day``, ``week`` or ``month``, newest
            first. Each result's ``published`` is its UTC time or "undated".
        depth: Left out, it is the installation's own choice; naming a provider means quick.

    Returns:
        Dict with ``query``, ``providers`` (the providers that answered),
        ``count``, and ``results`` (list of ``{title, url, snippet, score,
        source}``, plus ``published`` when known). A named provider is never stood in for by another.
        ``errors`` maps each provider that couldn't be used or failed
        upstream (rejected key, rate limit, outage) to the reason; when
        nothing came back, ``error`` says why. With no ``provider``, if every
        keyed web provider fails, DuckDuckGo answers under its own name and
        ``fallbacks``/``note`` say what it stood in for.
    """
    import asyncio

    from llm_bawt.search.deep import deep_search
    from llm_bawt.search.multi import search_all_detailed
    from llm_bawt.search.recency import time_range
    from llm_bawt.search.settings import search_settings
    from llm_bawt.utils.config import config

    q = (query or "").strip()
    if not q:
        return {"query": query, "providers": [], "count": 0, "results": [],
                "error": "Missing required parameter: query"}

    try:
        if not provider and (depth or (await asyncio.to_thread(search_settings, config)).default_depth) == "deep":
            found = await deep_search(config, q, window=time_range(recency), bot_id=_caller_bot())
            return found.to_dict(q)
    except Exception as e:  # noqa: BLE001 — the quick search below still answers
        logger.warning("Deep web_search (%d chars) failed (%s)", len(q), type(e).__name__)

    providers = [provider] if provider else None
    try:
        outcome = await search_all_detailed(
            config, q, max_results=max_results, providers=providers, time_range=time_range(recency)
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("web_search (%d chars) failed (%s)", len(q), type(e).__name__)
        return {"query": q, "providers": [], "count": 0, "results": [],
                "error": f"Search failed: {e}"}

    response: dict = {
        "query": q,
        "providers": outcome.providers,
        "count": len(outcome.results),
        "results": [r.to_dict(dated=bool(recency)) for r in outcome.results],
    }
    if outcome.fallbacks:
        response["fallbacks"] = outcome.fallbacks
    if note := outcome.note:
        response["note"] = note
    if outcome.errors:
        response["errors"] = outcome.errors
    if problem := outcome.problem(config):
        response["error"] = problem

    logger.info("web_search (%d chars) → %d results from %s; %d failed",
                len(q), len(outcome.results), outcome.providers, len(outcome.errors))
    return response


@mcp.tool(
    name="web_fetch",
    access=Access.NOT_HISTORY,
    description=(
        "Read a public web page as text and links. No scripts run, no home-network addresses; "
        "crawl4ai, if present, does both."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def web_fetch(url: str) -> dict:
    """Open one http(s) page and return ``{url, content}``, or ``{url, error}`` saying why not."""
    import asyncio

    from llm_bawt.integrations.web_fetch.client import WebFetchError
    from llm_bawt.integrations.web_fetch.public_page import read_public_page

    try:
        return {"url": url, "content": await asyncio.to_thread(read_public_page, url)}
    except WebFetchError as exc:
        return {"url": url, "error": str(exc)}
