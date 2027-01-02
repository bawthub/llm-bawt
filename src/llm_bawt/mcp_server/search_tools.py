"""Web search and page reading MCP tools (registered via import side-effect from server.py).

``web_search`` is the only search tool, for chat bots and agent bots alike
(TASK-4683). It replaces the Claude CLI's Anthropic *server-side* ``WebSearch``,
which only works against api.anthropic.com and hangs on the proxy path.

``web_fetch`` opens one public page. It works while computer access is off, when
the crawl4ai server is gone because its browser can reach the home network.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

from mcp.types import ToolAnnotations

from .registry import mcp
from .tool_access import Access

logger = logging.getLogger(__name__)


def _caller_bot() -> str | None:
    """The bot the model steps are charged to; None when the call isn't signed."""
    from .bot_access_identity import trusted_caller

    try:
        caller = trusted_caller()
    except Exception:  # noqa: BLE001 - a usage label only
        return None
    return (caller.bot_id or None) if caller else None


def _listing():
    from llm_bawt.search.tool import listing
    from llm_bawt.utils.config import config

    return listing(config)


# Allow clients to dispatch independent calls together; providers still enforce pacing.
@mcp.tool(
    name="web_search",
    access=Access.NOT_HISTORY,
    # Bots see ``search.tool.listing`` instead: only the sources connected now, and their options.
    description="Search the web.",
    listing=_listing,
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def web_search(
    query: str,
    source: str | None = None,
    within: str | None = None,
    recency: Literal["day", "week", "month"] | None = None,
    sort: Literal["relevance", "newest", "popular"] | None = None,
    min_popularity: int | None = None,
    depth: Literal["deep", "quick"] | None = None,
    max_results: int | None = None,
    output: Literal["results", "counts"] | None = None,
) -> dict:
    """Search every connected source, or one, deeply (``search/deep.py``) or for plain results.

    Args:
        query: The question, or keywords. X operators work when ``source`` is ``x``.
        source: One of ``search.sources.SOURCES``; left out, all of them are searched.
        within: One site, subreddit, account or channel of that source.
        recency: Only what the past ``day``, ``week`` or ``month`` brought. Each
            result's ``published`` is its UTC time or "undated".
        sort: ``popular`` only where a source counts upvotes, likes or views.
        min_popularity: At least this many of those.
        depth: Left out, it is the installation's own choice.
        max_results: 5 when quick, 10 when deep. Without a source, quick means from each.
        output: ``counts`` gives posts over time instead of posts.

    Returns:
        ``query``, ``providers`` (who answered), ``count`` and ``results``, each with
        ``title``, ``url``, ``snippet``, ``source``, and ``author``, ``published`` and
        ``popularity`` when known. ``errors`` maps each provider that failed to the
        reason; ``error`` says why nothing could be searched. A source that was named
        is never stood in for by another.
    """
    from llm_bawt.search.deep import MAX_FINDINGS, deep_search
    from llm_bawt.search.multi import search_all_detailed
    from llm_bawt.search.recency import time_range
    from llm_bawt.search.settings import search_settings
    from llm_bawt.search.sources import Filters
    from llm_bawt.search.tool import MAX_RESULTS, refusal
    from llm_bawt.utils.config import config

    q = (query or "").strip()
    filters = Filters(source=(source or "").strip().lower() or None, within=(within or "").strip() or None,
                      sort=sort, min_popularity=max(min_popularity or 0, 0) or None)
    counts = output == "counts"
    refused = ("Missing required parameter: query" if not q
               else await asyncio.to_thread(refusal, config, filters, recency=recency, counts=counts))
    if refused:
        return {"query": query, "count": 0, "results": [], "error": refused}
    wanted = min(max(max_results, 1), MAX_RESULTS) if max_results else None
    window = time_range(recency)
    if counts:
        return await asyncio.to_thread(_counts, config, q, window, filters)

    try:
        if (depth or (await asyncio.to_thread(search_settings, config)).default_depth) == "deep":
            found = await deep_search(config, q, window=window, filters=filters, max_results=wanted or MAX_FINDINGS,
                                      bot_id=_caller_bot())
            return found.to_dict(q)
    except Exception as e:  # noqa: BLE001 — the quick search below still answers
        logger.warning("Deep web_search (%d chars) failed (%s)", len(q), type(e).__name__)

    wanted = wanted or 5
    try:
        outcome = await search_all_detailed(config, q, max_results=wanted, time_range=window, filters=filters)
    except Exception as e:  # noqa: BLE001
        logger.warning("web_search (%d chars) failed (%s)", len(q), type(e).__name__)
        return {"query": q, "count": 0, "results": [], "error": f"Search failed: {type(e).__name__}"}

    results = outcome.results[:wanted] if filters.source else outcome.results
    response: dict = {
        "query": q,
        "providers": outcome.providers,
        "count": len(results),
        "results": [r.to_dict(dated=bool(window)) for r in results],
    }
    if note := outcome.note:
        response["note"] = note
    if outcome.errors:
        response["errors"] = outcome.errors
    if problem := outcome.problem(config):
        response["error"] = problem

    logger.info("web_search (%d chars) → %d results from %s; %d failed",
                len(q), len(results), outcome.providers, len(outcome.errors))
    return response


def _counts(config, query: str, window: str | None, filters) -> dict:
    """How many posts match, by hour for a day and by day for longer. Returns no posts."""
    from llm_bawt.integrations.x_api import XApiError, recent_counts
    from llm_bawt.search.base import SearchError
    from llm_bawt.search.news_clients import x_query, x_since
    from llm_bawt.search.settings import note_outcome

    try:
        asked = x_query(query, filters)
        found = recent_counts(config, asked, granularity="hour" if window == "d" else "day", since=x_since(window))
    except SearchError as error:  # a name X can't have
        return {"query": query, "error": str(error)}
    except XApiError as error:
        note_outcome(config, "x", str(error), rejected=error.code == "unauthorized")
        return {"query": query, "error": str(error)}
    note_outcome(config, "x", None)
    return {"query": asked, "source": "x", **found}


@mcp.tool(
    name="web_fetch",
    access=Access.NOT_HISTORY,
    description=(
        "Read a public web page as text and links, a YouTube video's transcript, or an X post with its pictures' addresses "
        "(always use this for X posts). No scripts run, no home-network addresses; crawl4ai, if present, does both."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def web_fetch(url: str) -> dict:
    """Open one http(s) page and return ``{url, content}``, or ``{url, error}`` saying why not."""
    from llm_bawt.integrations.web_fetch.client import WebFetchError
    from llm_bawt.integrations.web_fetch.public_page import read_public_page

    try:
        return {"url": url, "content": await asyncio.to_thread(read_public_page, url)}
    except WebFetchError as exc:
        return {"url": url, "error": str(exc)}
