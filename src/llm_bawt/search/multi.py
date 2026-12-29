"""One search, sent to every provider that can answer it.

A search names a source, such as Reddit, or none for all of them. The providers
run at the same time, and their results are merged, tagged and deduplicated.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

from .base import SearchClient, SearchError, SearchProvider, SearchResult
from . import recency
from .factory import (
    KEYED_WEB,
    PROVIDERS,
    general_providers,
    get_search_client,
    get_search_unavailable_reason,
    is_search_available,
    source_providers,
)
from .settings import note_outcome, search_settings
from .sources import Filters

if TYPE_CHECKING:
    from ..utils.config import Config

logger = logging.getLogger(__name__)

def duckduckgo_on(config: "Config") -> bool:
    """Whether DuckDuckGo may join in beside other web searches, not just stand in for them."""
    return (search_settings(config).on(SearchProvider.DUCKDUCKGO.value)
            and is_search_available(SearchProvider.DUCKDUCKGO))


def dedupe_key(url: str) -> str:
    """Normalize a URL for cross-provider dedup (drop trailing slash / fragment)."""
    u = (url or "").strip()
    try:
        parts = urlsplit(u)
    except ValueError:
        # Keep malformed provider URLs distinct without failing the fan-out.
        return u.split("#", 1)[0].rstrip("/")
    userinfo, separator, hostport = parts.netloc.rpartition("@")
    authority = userinfo + separator + hostport.lower()
    return urlunsplit((parts.scheme.lower(), authority,
                       parts.path.rstrip("/"), parts.query, ""))


@dataclass
class SearchOutcome:
    """What a fan-out returned, and what each provider did (TASK-1562).

    ``providers`` lists only the providers that answered; a provider that
    couldn't be used or failed upstream is in ``errors`` with a user-facing
    reason instead, so a broken provider never looks like "no results".
    """

    results: list[SearchResult] = field(default_factory=list)
    providers: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    # Fallback provider -> the keyed web providers it stood in for (TASK-1619).
    fallbacks: dict[str, list[str]] = field(default_factory=dict)
    #: The window asked for (``recency.WINDOWS``), when nothing in it was found.
    empty_window: str | None = None

    @property
    def note(self) -> str | None:
        """Says which provider stood in for which, and that a time window came back empty."""
        said = [f"{', '.join(failed)} failed (see errors); these results are from {fb} instead."
                for fb, failed in self.fallbacks.items()]
        if self.empty_window:
            said.append(recency.nothing_recent(self.empty_window))
        return " ".join(said) or None

    def problem(self, config: "Config") -> str | None:
        """Why there are no results, when that is a failure rather than an empty answer."""
        if self.errors:
            return None if self.results else " ".join(self.errors.values())
        return None if self.providers else get_search_unavailable_reason(config)


def _open_clients(config: "Config", provider_list: list[SearchProvider], max_results: int,
                  errors: dict[str, str]) -> list[tuple[SearchProvider, SearchClient]]:
    """A client per usable provider; the others go in ``errors``. Reads stored keys."""
    clients = []
    for prov in provider_list:
        client = get_search_client(config, provider=prov, max_results=max_results, fallback=False)
        if client is None:
            errors[prov.value] = get_search_unavailable_reason(config, prov)
        else:
            clients.append((prov, client))
    return clients


async def search_all_detailed(
    config: "Config",
    query: str,
    *,
    max_results: int = 5,
    providers: list[SearchProvider] | None = None,
    time_range: str | None = None,
    filters: Filters = Filters(),
) -> SearchOutcome:
    """Send ``query`` to every provider of ``filters.source``, or of all the general ones, and merge.

    Args:
        max_results: How many are wanted **from each provider**.
        providers: Ask exactly these instead. A named provider is never replaced
            by another: one that can't be used is reported in ``errors``. Without
            a list, DuckDuckGo stands in when every connected web search fails:
            it answers under its own name, the failures stay in ``errors`` and
            ``fallbacks`` records what it stood in for.
        time_range: A ``recency.WINDOWS`` letter. What is dated outside it is dropped.
        filters: Which source, and how it is narrowed and sorted.

    Returns:
        A :class:`SearchOutcome`. Unless a sort is asked for, news comes newest first
        and the rest is interleaved, so every provider is represented.
    """
    outcome = SearchOutcome()
    if providers is not None:
        provider_list = providers
    elif filters.source:
        provider_list = await asyncio.to_thread(source_providers, config, filters.source)
    else:
        provider_list = await asyncio.to_thread(general_providers, config)

    clients = await asyncio.to_thread(_open_clients, config, provider_list, max_results, outcome.errors)

    # No early return when nothing resolved: a search whose connected web
    # providers became unusable must still reach the fallback below.

    async def _run(prov: SearchProvider, client: SearchClient) -> list[SearchResult] | None:
        # X bills each post, so it is never asked for spares.
        spares = (time_range or filters.sort) and prov != SearchProvider.X
        try:
            # find() is blocking, so each provider gets a thread and they run together.
            found = await asyncio.to_thread(
                client.find, _words(prov, query, time_range, filters), time_range=time_range, filters=filters,
                max_results=max(max_results, recency.FETCH) if spares else max_results)
        except Exception as e:  # noqa: BLE001 — one provider failing must not sink the rest
            rejected = isinstance(e, SearchError) and e.rejected
            if isinstance(e, SearchError):
                outcome.errors[prov.value] = str(e)
            else:
                logger.warning("Search provider %s failed (%s)", prov.value, type(e).__name__)
                outcome.errors[prov.value] = f"{prov.value} search failed ({type(e).__name__})."
            await asyncio.to_thread(note_outcome, config, prov.value, outcome.errors[prov.value], rejected=rejected)
            return None
        await asyncio.to_thread(note_outcome, config, prov.value, None)
        for result in found:
            result.source, result.kind = prov, _kind(prov, time_range, filters)
        return _narrowed(found, time_range, filters)[:max_results]

    answers = await asyncio.gather(*[_run(prov, client) for prov, client in clients])
    outcome.providers = [prov.value for (prov, _), got in zip(clients, answers) if got is not None]
    grouped = [got for got in answers if got]

    # A connected web search benches DuckDuckGo, so when all of them fail
    # there'd be no web results at all. Run it as the fallback.
    failed_web = [p.value for p in provider_list if p in KEYED_WEB and p.value in outcome.errors]
    if (providers is None and failed_web
            and not any(p.value in outcome.providers for p in KEYED_WEB)
            and SearchProvider.DUCKDUCKGO not in provider_list
            and is_search_available(SearchProvider.DUCKDUCKGO)):
        for prov, ddg in await asyncio.to_thread(
                _open_clients, config, [SearchProvider.DUCKDUCKGO], max_results, outcome.errors):
            got = await _run(prov, ddg)
            if got is not None:
                outcome.providers.append(SearchProvider.DUCKDUCKGO.value)
                outcome.fallbacks[SearchProvider.DUCKDUCKGO.value] = failed_web
                if got:
                    grouped.append(got)

    merged = _merged(grouped)
    if filters.sort:
        merged = in_order(merged, filters.sort)
    elif time_range and filters.source in (None, "news"):
        merged = recency.newest_first(merged)
    outcome.results = merged
    if time_range and outcome.providers and not merged:
        outcome.empty_window = time_range
    return outcome


def _words(provider: SearchProvider, query: str, time_range: str | None, filters: Filters) -> str:
    """The query without its words for time, which a window already covers.

    A search of X alone goes as written, operators and all.
    """
    if not time_range or filters.source == "x":
        return query
    query = recency.topic_words(query, time_range)
    finds_news = filters.source == "news" or filters.source is None and "news" in PROVIDERS[provider].sources
    return recency.news_words(query) if finds_news else query


def _kind(provider: SearchProvider, time_range: str | None, filters: Filters) -> str:
    """The source a result came from, in the bots' words."""
    sources = PROVIDERS[provider].sources
    if filters.source in sources:
        return filters.source
    return "news" if time_range and "news" in sources and not filters.within else sources[0]


def _narrowed(results: list[SearchResult], time_range: str | None, filters: Filters) -> list[SearchResult]:
    """What the search asked for, checked here too: a provider's own filters let some through."""
    if time_range:
        results = recency.within(results, time_range)
    if filters.min_popularity:
        results = [result for result in results if (result.popularity or 0) >= filters.min_popularity]
    return in_order(results, filters.sort)


def in_order(results: list[SearchResult], sort: str | None) -> list[SearchResult]:
    if sort == "newest":
        return recency.newest_first(results)
    if sort == "popular":
        return sorted(results, key=lambda result: -(result.popularity or 0))
    return results


def _merged(groups: list[list[SearchResult]]) -> list[SearchResult]:
    """Every provider's best, then every provider's second best, each address once."""
    merged: dict[str, SearchResult] = {}
    for rank in range(max((len(group) for group in groups), default=0)):
        for group in groups:
            if rank < len(group) and (key := dedupe_key(group[rank].url)):
                merged.setdefault(key, group[rank])
    return list(merged.values())
