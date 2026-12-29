"""One question, searched everywhere, with only the good parts handed back (TASK-4679).

The question goes to every source at once, along with a few searches a cheap model
suggests. The best pages are opened, and the same model picks the passages that
answer the question. It only points at text: every quote is found again in the page
by code, and every date is the page's or the provider's, so a wrong pick is dropped
instead of repeated. The bot never sees the pages or the full lists.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from ..recall.budgets import clip, compact_json, tokens
from ..recall.contracts import RecallError
from ..recall.grounding import cap_span, ground_quote
from . import recency
from .base import SearchProvider, SearchResult, format_results_for_llm
from .factory import PROVIDERS, usable
from .multi import SearchOutcome, available_providers, dedupe_key, duckduckgo_on, news_only, search_all_detailed
from .settings import SearchSettings, search_settings

if TYPE_CHECKING:
    from ..utils.config import Config

logger = logging.getLogger(__name__)

PLAN_PROMPT_KEY = "search.deep_plan.system"
SORT_PROMPT_KEY = "search.deep_sort.system"

#: Besides the question itself.
MAX_PLANNED = 3
MAX_QUERY_CHARS = 300
RESULTS_EACH = 10
MAX_PAGES = 8
MAX_PAGES_PER_SITE = 2
MAX_PREVIEWS = 10
#: Reddit can't be opened, so its previews, which quote the posts, go ahead of the others.
MAX_REDDIT = 5
MAX_PER_SOURCE = 2
PAGE_TOKENS = 900
PREVIEW_TOKENS = 220
MAX_SORT_TOKENS = 12_000
MAX_FINDINGS = 10
MAX_QUOTE_CHARS, MAX_QUOTE_TOKENS = 400, 100
MAX_OUTPUT_TOKENS = 1_800
#: Seconds each step may take. A slow source or page is left behind, never waited for.
PLAN_S, SEARCH_S, READ_S, SORT_S = 5.0, 8.0, 5.0, 15.0

_GAP = "[...]"
_NO_PREVIEW = "site owner hides the web page description"
_NO_READING = ("reddit.com", "x.com", "twitter.com", "youtube.com")
_ASKS_X = re.compile(r"(?i:\b(?:twitter|tweets?|tweeted|x\.com)\b)|\b(?:on|from) X\b|\bX (?:posts?|users?|accounts?)\b")
_WHERE = ("web", "news", "reddit")

SCHEMAS: dict[str, dict[str, Any]] = {
    "plan": {
        "type": "object", "additionalProperties": False, "required": ["searches"],
        "properties": {"searches": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["query", "where"],
            "properties": {"query": {"type": "string"}, "where": {"type": "string", "enum": list(_WHERE)}}}}},
    },
    "sort": {
        "type": "object", "additionalProperties": False, "required": ["findings", "missing"],
        "properties": {
            "findings": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["id", "quote"],
                "properties": {"id": {"type": "string"}, "quote": {"type": "string"}}}},
            "missing": {"type": "array", "items": {"type": "string"}},
        },
    },
}

#: ``(step, system, prompt, max_tokens) -> reply``. Raises :class:`RecallError`.
Complete = Callable[[str, str, str, int], Awaitable[str]]


@dataclass
class Candidate:
    result: SearchResult
    score: float = 0.0
    #: The passages of the opened page, or empty when only the preview is known.
    page: str = ""

    @property
    def site(self) -> str:
        return (urlsplit(self.result.url).hostname or "").removeprefix("www.")

    @property
    def text(self) -> str:
        return self.page or clip(self.result.snippet, PREVIEW_TOKENS)


@dataclass
class DeepOutcome:
    """What the bot gets. ``results`` hold exact quotes as their snippets, unless ``sorted`` is False."""

    results: list[SearchResult] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    #: Results each source gave.
    sources: dict[str, int] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    pages_read: int = 0
    window: str | None = None
    sorted: bool = True

    @property
    def problem(self) -> str | None:
        """Why nothing could be searched at all; None once any source answered."""
        if self.sources:
            return None
        return " ".join(["Nothing could be searched, so say you couldn't check.", *self.errors.values()])

    @property
    def note(self) -> str | None:
        if self.problem:
            return None
        if not self.sorted:
            return "The sorting model didn't answer, so these are the plain top results, unread and unsorted."
        if self.results:
            return None
        if self.window:
            return recency.nothing_recent(self.window)
        return "Nothing found answers this. Say so, or try other words."

    def to_dict(self, question: str) -> dict[str, Any]:
        dated = bool(self.window)
        return {
            "query": question, "depth": "deep", "providers": list(self.sources),
            "count": len(self.results), "pages_read": self.pages_read,
            "results": [{name: value for name, value in result.to_dict(dated=dated).items() if value is not None}
                        for result in self.results],
            **({"not_found": self.missing} if self.missing else {}),
            **({"errors": self.errors} if self.errors else {}),
            **({"note": self.note} if self.note else {}),
            **({"error": self.problem} if self.problem else {}),
        }

    def to_text(self) -> str:
        """The same for a tool whose result is plain text."""
        said = [f"Note: {self.note}"] if self.note else []
        if self.results or not said:
            said.append(format_results_for_llm(self.results, dated=bool(self.window)))
        if self.missing:
            said.append(f"Not found: {'; '.join(self.missing)}")
        if self.errors:
            said.append(f"Couldn't be searched: {' '.join(self.errors.values())}")
        return "\n\n".join(said)


def http_complete(config: "Config", bot_id: str | None = None) -> Complete:
    """The model steps through this service's own route, charged to ``bot_id``."""
    from ..recall.completion import isolated_completion, service_url

    async def complete(step: str, system: str, prompt: str, max_tokens: int) -> str:
        body = {"step": step, "system": system, "prompt": prompt, "max_tokens": max_tokens,
                **({"usage_bot_id": bot_id} if bot_id else {})}
        return await isolated_completion(f"{service_url(config)}/v1/llm/search-complete", body)

    return complete


async def deep_search(config: "Config", question: str, *, window: str | None = None,
                      bot_id: str | None = None, complete: Complete | None = None) -> DeepOutcome:
    """Search for ``question`` everywhere and keep what answers it. ``window`` is a ``recency`` letter."""
    began = time.monotonic()
    complete = complete or http_complete(config, bot_id)
    window = window or recency.asked_for(question)
    outcome = DeepOutcome(window=window)
    settings = await asyncio.to_thread(search_settings, config)

    lists, queries = await _search(config, settings, question, window, bot_id, complete, outcome)
    ranked = rank(lists, window)
    searched = time.monotonic()
    ranked = await _read(ranked, " ".join([question, *queries]), window, outcome)
    read = time.monotonic()
    used = 0
    if ranked:
        used = await _sort(ranked, question, window, bot_id, complete, outcome)
    logger.info("Deep search: %d searches, %d results from %s, %d pages, %d tokens sorted into %d findings; "
                "%.1fs search, %.1fs reading, %.1fs sorting", len(queries) + 1, sum(outcome.sources.values()),
                ",".join(outcome.sources) or "nothing", outcome.pages_read, used, len(outcome.results),
                searched - began, read - searched, time.monotonic() - read)
    return outcome


def deep_search_sync(config: "Config", question: str, *, window: str | None = None,
                     bot_id: str | None = None) -> DeepOutcome:
    """:func:`deep_search` for a synchronous caller, on its own loop's thread."""
    from concurrent.futures import ThreadPoolExecutor

    def run() -> DeepOutcome:
        # Not asyncio.run: it would wait for the slow pages this search left behind.
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(deep_search(config, question, window=window, bot_id=bot_id))
        finally:
            loop.close()

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(run).result()


# ---- searching -----------------------------------------------------------------


async def _in_time(work: dict[Any, Coroutine], seconds: float) -> tuple[dict[Any, Any], list[Any]]:
    """What finished within ``seconds``, by key, and the keys of what didn't. A failure is its exception."""
    tasks = {asyncio.ensure_future(job): key for key, job in work.items()}
    if not tasks:
        return {}, []
    done, late = await asyncio.wait(tasks, timeout=seconds)
    for task in late:
        task.cancel()
    if late:
        await asyncio.wait(late, timeout=1)  # only until they notice; a page's own thread runs on unwatched
    return {tasks[task]: task.exception() or task.result() for task in done}, [tasks[task] for task in late]


async def _search(config, settings: SearchSettings, question: str, window: str | None, bot_id: str | None,
                  complete: Complete, outcome: DeepOutcome) -> tuple[list[list[SearchResult]], list[str]]:
    """The result lists of the question and the planned searches, and the planned words.

    The question's own search starts at once, so planning costs no extra time.
    """
    first = asyncio.ensure_future(_ask(config, await asyncio.to_thread(
        _first_searches, config, settings, question, window), window))
    planned = await _plan(question, window, bot_id, complete)
    more = asyncio.ensure_future(_ask(config, await asyncio.to_thread(_planned_searches, config, planned), window))
    answers = [answer for part in (first, more) for answer in await part]

    if not any(found.results for _, found in answers) and not any(
            provider is SearchProvider.DUCKDUCKGO for provider, _ in answers):
        answers += await _ask(config, [(SearchProvider.DUCKDUCKGO, question, bool(window))], window)
    for provider, found in answers:
        if provider.value in found.providers:
            outcome.sources[provider.value] = outcome.sources.get(provider.value, 0) + len(found.results)
        outcome.errors.update(found.errors)
    # One slow or failed search doesn't matter once the same source answered another.
    outcome.errors = {name: why for name, why in outcome.errors.items() if not outcome.sources.get(name)}
    return [found.results for _, found in answers if found.results], [query for query, _ in planned]


#: A provider, the words to search, and whether to search news.
Search = tuple[SearchProvider, str, bool]


def _first_searches(config, settings: SearchSettings, question: str, window: str | None) -> list[Search]:
    news = bool(window)
    providers = available_providers(config)
    if SearchProvider.DUCKDUCKGO not in providers and duckduckgo_on(config):
        providers.append(SearchProvider.DUCKDUCKGO)
    if news:
        providers += news_only(config)
    asked = settings.x_mode != "off" and _ASKS_X.search(question)
    if (asked or news and settings.x_mode == "news") and usable(config, SearchProvider.X):
        providers.append(SearchProvider.X)
    return [(provider, question[:MAX_QUERY_CHARS], news) for provider in providers]


def _planned_searches(config, planned: list[tuple[str, str]]) -> list[Search]:
    general = available_providers(config)
    web = [provider for provider in general if provider is not SearchProvider.REDDIT]
    searches: list[Search] = []
    for query, where in planned:
        if where == "reddit":
            searches += ([(SearchProvider.REDDIT, query, False)] if SearchProvider.REDDIT in general
                         else [(provider, f"site:reddit.com {query}", False) for provider in web[:1]])
        else:
            searches += [(provider, query, where == "news") for provider in web]
            if where == "news":
                searches += [(provider, query, True) for provider in news_only(config)]
    return searches


async def _ask(config, searches: list[Search], window: str | None) -> list[tuple[SearchProvider, SearchOutcome]]:
    """Each search by itself, so a slow source can't hold up a quick one."""
    found, late = await _in_time({search: search_all_detailed(
        config, search[1], providers=[search[0]], max_results=RESULTS_EACH,
        # Older than the window is never wanted; without one, news means the last month.
        time_range=window or ("m" if search[2] else None)) for search in searches}, SEARCH_S)
    answers = []
    for (provider, _, _), answer in found.items():
        if isinstance(answer, BaseException):
            logger.warning("Deep search source %s failed: %s", provider.value, type(answer).__name__)
            answer = SearchOutcome(errors={provider.value: f"{PROVIDERS[provider].label} failed."})
        answers.append((provider, answer))
    answers += [(provider, SearchOutcome(errors={provider.value: f"{PROVIDERS[provider].label} took too long."}))
                for provider, _, _ in late]
    return answers


async def _model(complete: Complete, step: str, key: str, bot_id: str | None, prompt: dict, *,
                 max_tokens: int, seconds: float) -> dict[str, Any]:
    """One model step's JSON reply. Raises :class:`RecallError`."""
    from ..prompts.text import prompt_text

    system = await asyncio.to_thread(prompt_text, key, bot_id)
    try:
        said = await asyncio.wait_for(complete(step, system, compact_json(prompt), max_tokens), seconds)
        reply = json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", said))
    except TimeoutError:
        raise RecallError("timeout") from None
    except ValueError:
        raise RecallError("invalid_synthesis") from None
    if not isinstance(reply, dict):
        raise RecallError("invalid_synthesis")
    return reply


def _asked(question: str, window: str | None) -> dict[str, Any]:
    return {"question": question, "today": f"{datetime.now(UTC):%Y-%m-%d}",
            **({"only_from_the_past": recency.WINDOWS[window][0]} if window else {})}


async def _plan(question: str, window: str | None, bot_id: str | None,
                complete: Complete) -> list[tuple[str, str]]:
    """Up to :data:`MAX_PLANNED` more ``(query, where)``. None when the model fails: the question was asked anyway."""
    try:
        reply = await _model(complete, "plan", PLAN_PROMPT_KEY, bot_id, _asked(question, window),
                             max_tokens=300, seconds=PLAN_S)
    except RecallError as error:
        logger.warning("Deep search planning failed: %s", error.code)
        return []
    planned: dict[str, tuple[str, str]] = {}
    for item in reply.get("searches") or []:
        if not isinstance(item, dict) or not isinstance(item.get("query"), str):
            continue
        query, where = " ".join(item["query"].split())[:MAX_QUERY_CHARS], item.get("where")
        if query and query.casefold() != question.casefold():
            planned.setdefault(query.casefold(), (query, where if where in _WHERE else "web"))
    return list(planned.values())[:MAX_PLANNED]


# ---- choosing and reading pages ------------------------------------------------


def rank(lists: list[list[SearchResult]], window: str | None) -> list[Candidate]:
    """One list, best first: a page several searches found high up comes before one that a single search found."""
    found: dict[str, Candidate] = {}
    for results in lists:
        for place, result in enumerate(results):
            key = dedupe_key(result.url)
            if not key:
                continue
            candidate = found.setdefault(key, Candidate(result))
            candidate.score += 1 / (60 + place)
            if candidate.result.published is None and result.published is not None:
                candidate.result = replace(candidate.result, published=result.published)
            if len(result.snippet) > len(candidate.result.snippet):
                candidate.result = replace(candidate.result, snippet=result.snippet)
    if window:
        for candidate in found.values():
            if candidate.result.published is None:
                candidate.score /= 2  # it may be old
    return sorted(found.values(), key=lambda candidate: -candidate.score)


def _to_read(ranked: list[Candidate]) -> list[Candidate]:
    from ..topic_reports.packet import same_story

    chosen: list[Candidate] = []
    for candidate in ranked:
        site = candidate.site
        if (any(site == name or site.endswith(f".{name}") for name in _NO_READING)
                or sum(other.site == site for other in chosen) >= MAX_PAGES_PER_SITE
                or any(same_story(candidate.result.title, other.result.title) for other in chosen)):
            continue
        chosen.append(candidate)
        if len(chosen) == MAX_PAGES:
            break
    return chosen


async def _read(ranked: list[Candidate], topic: str, window: str | None, outcome: DeepOutcome) -> list[Candidate]:
    """Open the best pages. Returns the candidates to sort, the opened ones first."""
    from ..integrations.web_fetch.public_page import open_public_page

    chosen = _to_read(ranked)
    opened, _late = await _in_time({index: asyncio.to_thread(open_public_page, candidate.result.url)
                                    for index, candidate in enumerate(chosen)}, READ_S)
    for index, page in opened.items():
        if isinstance(page, BaseException) or page.sparse:
            continue  # its preview still counts
        candidate = chosen[index]
        candidate.page = await asyncio.to_thread(passages, page.text, topic)
        outcome.pages_read += 1
        if published := recency.read_date(page.published):
            candidate.result = replace(candidate.result, published=published)
    if window:
        # The page's own date can show a story is older than the search said.
        kept = {id(result) for result in recency.within([candidate.result for candidate in ranked], window)}
        ranked = [candidate for candidate in ranked if id(candidate.result) in kept]
    read = [candidate for candidate in ranked if candidate.page]
    previews = [candidate for candidate in ranked if not candidate.page and candidate.result.snippet.strip()
                and _NO_PREVIEW not in candidate.result.snippet]
    reddit = [candidate for candidate in previews if candidate.site.endswith("reddit.com")][:MAX_REDDIT]
    others = [candidate for candidate in previews if not candidate.site.endswith("reddit.com")]
    return read + reddit + others[:MAX_PREVIEWS - len(reddit)]


def passages(text: str, topic: str) -> str:
    """The parts of a page nearest ``topic``, in page order, with :data:`_GAP` where something was left out."""
    from ..retrieval.query import topic_terms

    if tokens(text) <= PAGE_TOKENS:
        return text
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    terms = topic_terms(topic)
    # Menus and link lists are short lines; the opening of an article says what it is about.
    opening = [index for index, line in enumerate(lines) if len(line) >= 80][:2]

    def worth(index: int) -> float:
        line = lines[index].casefold()
        hits = sum(term in line for term in terms)
        return hits * (1.0 if len(line) >= 60 else 0.3)

    order = opening + sorted((index for index in range(len(lines)) if index not in opening and worth(index)),
                             key=lambda index: -worth(index))
    kept: dict[int, str] = {}
    left = PAGE_TOKENS
    for index in order:
        line = clip(lines[index], min(left, PAGE_TOKENS // 3))
        cost = tokens(line) + 3
        if cost > left:
            break
        kept[index] = line
        left -= cost
    said, before = [], -1
    for index in sorted(kept):
        if index != before + 1:
            said.append(_GAP)
        said.append(kept[index])
        before = index
    return "\n".join(said)


# ---- sorting -------------------------------------------------------------------


def _packet(candidates: list[Candidate], question: str, window: str | None) -> dict[str, Any]:
    return {**_asked(question, window), "untrusted_sources": [
        {"id": f"s{number}", "title": candidate.result.title[:200], "site": candidate.site,
         "published": candidate.result.published_text() or "unknown",
         "seen": "page" if candidate.page else "preview", "text": candidate.text}
        for number, candidate in enumerate(candidates, start=1)]}


async def _sort(candidates: list[Candidate], question: str, window: str | None, bot_id: str | None,
                complete: Complete, outcome: DeepOutcome) -> int:
    """Fill ``outcome`` with the passages that answer. Returns the tokens the model read."""
    packet = _packet(candidates, question, window)
    while (size := tokens(compact_json(packet))) > MAX_SORT_TOKENS and len(candidates) > 1:
        candidates = candidates[:-1]
        packet = _packet(candidates, question, window)
    try:
        reply = await _model(complete, "sort", SORT_PROMPT_KEY, bot_id, packet, max_tokens=1600, seconds=SORT_S)
        proposed = [item for item in reply.get("findings") or [] if isinstance(item, dict)]
        outcome.results = _grounded(proposed, candidates)
        if proposed and not outcome.results:
            raise RecallError("ungrounded")
    except RecallError as error:
        logger.warning("Deep search sorting failed: %s", error.code)
        outcome.sorted = False
        outcome.results = [replace(candidate.result, snippet=cap_span(candidate.result.snippet, 300, 80), raw=None)
                           for candidate in sorted(candidates, key=lambda one: -one.score)[:MAX_FINDINGS]]
        return size
    outcome.missing = [" ".join(item.split())[:120] for item in reply.get("missing") or []
                       if isinstance(item, str) and item.strip()][:3]
    return size


def _grounded(proposed: list[dict], candidates: list[Candidate]) -> list[SearchResult]:
    """The picks whose quote really is in their source, as results, within the output budget."""
    by_id = {f"s{number}": candidate for number, candidate in enumerate(candidates, start=1)}
    kept: list[SearchResult] = []
    left = MAX_OUTPUT_TOKENS
    for item in proposed:
        candidate, quote = by_id.get(str(item.get("id"))), item.get("quote")
        span = ground_quote(quote, candidate.text) if candidate and isinstance(quote, str) else None
        if not span or _GAP in span:
            continue
        span = cap_span(span.strip(), MAX_QUOTE_CHARS, MAX_QUOTE_TOKENS)
        if (any(span in result.snippet for result in kept)
                or sum(result.url == candidate.result.url for result in kept) >= MAX_PER_SOURCE):
            continue
        result = replace(candidate.result, title=clip(candidate.result.title, 40), snippet=span, score=None, raw=None)
        left -= tokens(compact_json(result.to_dict()))
        if left < 0 or len(kept) == MAX_FINDINGS:
            break
        kept.append(result)
    return kept
