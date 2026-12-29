"""Parallel multi-provider web search fan-out.

The single-provider ``factory.get_search_client`` picks exactly one backend by
priority. This module fans a query out to *every configured* provider at once
(Brave + Reddit + Tavily as available), runs their blocking ``search()`` calls
in parallel threads, and merges the results — tagged by source and deduped by
URL — so a caller with no provider preference gets coverage from all of them in
one shot.

DuckDuckGo is treated as a keyless *fallback*: it only joins the fan-out when no
keyed web provider (Brave/Tavily) is available, so we don't return redundant
web results alongside Brave.
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

from .base import SearchClient, SearchError, SearchProvider, SearchResult
from . import recency
from .factory import PROVIDERS, get_search_client, get_search_unavailable_reason, is_search_available, usable
from .settings import note_outcome, search_settings

if TYPE_CHECKING:
    from ..utils.config import Config

logger = logging.getLogger(__name__)

# Keyed web providers — if any of these is configured, DuckDuckGo stays on the
# bench (it'd just duplicate general web coverage).
_KEYED_WEB = (SearchProvider.BRAVE, SearchProvider.TAVILY)


def available_providers(config: "Config") -> list[SearchProvider]:
    """Resolve the set of providers to fan out to, in a stable order.

    Only the general ones that are switched on, connected and installed.
    DuckDuckGo is appended only when no keyed web provider is available, so it
    acts as a fallback rather than a redundant second web source. Its switch
    doesn't stop that: something has to answer.
    """
    provs = [p for p, about in PROVIDERS.items() if about.credentials and about.general and usable(config, p)]
    if not any(p in _KEYED_WEB for p in provs) and is_search_available(SearchProvider.DUCKDUCKGO):
        provs.append(SearchProvider.DUCKDUCKGO)
    return provs


def news_only(config: "Config") -> list[SearchProvider]:
    """The usable sources only the deep search asks. X isn't one: it is paid, and asked by its own rule."""
    return [p for p, about in PROVIDERS.items()
            if not about.general and p != SearchProvider.X and usable(config, p)]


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
    providers: list[SearchProvider | str] | None = None,
    time_range: str | None = None,
) -> SearchOutcome:
    """Fan ``query`` out to every configured provider in parallel and merge.

    Args:
        config: Application config (source of API keys / provider selection).
        query: The search query.
        max_results: Max results requested **per provider**.
        providers: Optional explicit provider list; defaults to
            ``available_providers(config)``. A named provider is never
            replaced by another: one that can't be used is reported in
            ``errors`` rather than answered by DuckDuckGo under its name.
            Without a list, if every keyed web provider fails (e.g. Brave's
            429), DuckDuckGo runs as a fallback: it answers under its own
            name, the failures stay in ``errors`` and ``fallbacks`` records
            what it stood in for.
        time_range: ``d``, ``w``, ``m`` or ``y`` asks each provider for news from
            that window instead, drops what is dated outside it and sorts newest
            first, undated last.

    Returns:
        A :class:`SearchOutcome`. Results are interleaved round-robin across
        providers (so every provider is represented), deduped by URL, each
        tagged with its ``source``.
    """
    outcome = SearchOutcome()
    if time_range:
        query = recency.news_words(recency.topic_words(query, time_range))
    if providers is None:
        provider_list = await asyncio.to_thread(available_providers, config)
    else:
        provider_list = []
        for p in providers:
            try:
                provider_list.append(p if isinstance(p, SearchProvider) else SearchProvider(str(p).lower()))
            except ValueError:
                logger.warning("Ignoring an unknown search provider (%d chars)", len(str(p)))
                outcome.errors[str(p)] = (
                    f"Unknown search provider {str(p)[:32]!r}. "
                    f"Use one of: {', '.join(s.value for s in SearchProvider)}."
                )

    clients = await asyncio.to_thread(_open_clients, config, provider_list, max_results, outcome.errors)

    # No early return when nothing resolved: a default search whose keyed web
    # providers became unusable must still reach the fallback below.

    async def _run(prov: SearchProvider, client) -> list[SearchResult] | None:
        try:
            # search() is blocking (httpx sync / ddgs) — offload to a thread so
            # all providers run concurrently.
            if time_range:
                found = await asyncio.to_thread(client.search_news, query, time_range=time_range,
                                                max_results=max(max_results, recency.FETCH))
                results = recency.within(found, time_range)[:max_results]
            else:
                results = await asyncio.to_thread(client.search, query, max_results=max_results)
        except SearchError as e:
            outcome.errors[prov.value] = str(e)
            await asyncio.to_thread(note_outcome, config, prov.value, str(e))
            return None
        except Exception as e:  # noqa: BLE001 — one provider failing must not sink the rest
            logger.warning("Search provider %s failed (%s)", prov.value, type(e).__name__)
            outcome.errors[prov.value] = f"{prov.value} search failed ({type(e).__name__})."
            await asyncio.to_thread(note_outcome, config, prov.value, outcome.errors[prov.value])
            return None
        await asyncio.to_thread(note_outcome, config, prov.value, None)
        # Backfill source in case a client left it unset.
        for r in results:
            if r.source is None:
                r.source = prov
        return results

    answers = await asyncio.gather(*[_run(prov, client) for prov, client in clients])
    outcome.providers = [prov.value for (prov, _), got in zip(clients, answers) if got is not None]
    grouped = [got for got in answers if got]

    # Default fan-out only: keyed web providers bench DuckDuckGo, so when all
    # of them fail there'd be no web results at all. Run it as the fallback.
    failed_web = [p.value for p in provider_list if p in _KEYED_WEB and p.value in outcome.errors]
    if (providers is None and failed_web
            and not any(p.value in outcome.providers for p in _KEYED_WEB)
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

    # Round-robin interleave (rank 0 of every provider, then rank 1, …) so every
    # provider is represented even after dedup; drop cross-provider URL
    # duplicates, first occurrence wins.
    merged: list[SearchResult] = []
    seen: set[str] = set()
    max_len = max((len(g) for g in grouped), default=0)
    for i in range(max_len):
        for g in grouped:
            if i >= len(g):
                continue
            r = g[i]
            key = dedupe_key(r.url)
            if key and key not in seen:
                seen.add(key)
                merged.append(r)

    outcome.results = recency.newest_first(merged) if time_range else merged
    if time_range and outcome.providers and not merged:
        outcome.empty_window = time_range
    return outcome


def search_all(config: "Config", query: str, *, max_results: int, time_range: str | None = None) -> SearchOutcome:
    """:func:`search_all_detailed` for a synchronous caller, on its own loop's thread."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, search_all_detailed(
            config, query, max_results=max_results, time_range=time_range)).result()
