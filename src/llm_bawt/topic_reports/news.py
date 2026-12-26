"""Stories for a topic someone typed: a news search, and the publishers' own feeds.

The feeds are read whole and searched here, so a topic in the main news has good
outlets even when the keyless search has a bad day. The search finds the rest.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

from .packet import story_key, words
from .sources import TOPICS, Source, Story, Topic, _web_link, _when, fetch, plain

logger = logging.getLogger(__name__)

_BBC, _NPR, _GUARDIAN = ("https://feeds.bbci.co.uk/news/{}/rss.xml", "https://feeds.npr.org/{}/rss.xml",
                         "https://www.theguardian.com/{}/rss")
#: Broad feeds with the publishers' own summaries, besides those of the ready-made topics.
FEEDS = (
    *(source for topic in TOPICS.values() for source in topic.sources),
    *(Source("BBC", _BBC.format(part)) for part in ("business", "health", "science_and_environment",
                                                    "entertainment_and_arts")),
    *(Source("NPR", _NPR.format(part)) for part in ("1001", "1006", "1007", "1019", "1128")),
    *(Source("The Guardian", _GUARDIAN.format(part)) for part in ("technology", "business", "science", "environment",
                                                                  "culture", "us-news")),
    Source("CBS News", "https://www.cbsnews.com/latest/rss/main"),
    Source("PBS News", "https://www.pbs.org/newshour/feeds/rss/headlines"),
    Source("ScienceDaily", "https://www.sciencedaily.com/rss/all.xml"),
    Source("Techmeme", "https://www.techmeme.com/feed.xml"),
    Source("Variety", "https://variety.com/feed/"),
    Source("Wired", "https://www.wired.com/feed/rss"),
)
SEARCH_RESULTS = 30
#: How long a feed or a checked topic is reused, so typing a topic and starting it is one look.
KEEP_S = 600.0
_EMPTY_RETRY_S = 2.0

_kept: dict[Any, tuple[float, Any]] = {}
_kept_lock = threading.Lock()


def _keep(key: Any, make) -> Any:
    now = time.monotonic()
    with _kept_lock:
        for old in [k for k, (at, _) in _kept.items() if now - at > KEEP_S]:
            del _kept[old]
        if key in _kept:
            return _kept[key][1]
    value = make()
    with _kept_lock:
        _kept[key] = (now, value)
    return value


@dataclass(frozen=True)
class Found:
    """``stories`` best first. ``searched`` is False when the search failed or came back with nothing."""
    stories: list[Story]
    searched: bool

    @property
    def answered(self) -> bool:
        """The feeds alone can't say there is no news, only that there is some."""
        return self.searched or bool(self.stories)


# ---- what counts as on topic ---------------------------------------------------


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _said(text: str) -> set[str]:
    """The words of ``text``. Two letters only count in capitals: AI, EU, never "us" or "it"."""
    return {_stem(word.casefold()) for word in re.findall(r"[^\W_]+", text)
            if len(word) != 2 or not word.islower()}


def _wanted(label: str) -> tuple[set[str], str]:
    """A topic's words, and the short form its first letters make ("artificial intelligence" is AI)."""
    said = [word for word in re.findall(r"[^\W_]+", label) if word.casefold() in words(label)]
    short = "".join(word if word.isdigit() else word[0] for word in said).upper()
    return {_stem(word.casefold()) for word in said}, short if len(said) > 1 and len(short) <= 4 else ""


def about(story: Story, label: str, *, loosely: bool = False) -> bool:
    """Whether a story is on the topic; ``loosely`` when a search already matched it."""
    wanted, short = _wanted(label)
    told = f"{story.title} {story.summary}"
    said = _said(told)
    if short and re.search(rf"\b{re.escape(short)}\b", told):
        return True
    if loosely:
        return bool({word for word in wanted if not word.isdigit()} & said) or wanted <= said
    return bool(wanted) and wanted <= said


# ---- the search ----------------------------------------------------------------


def _outlet(raw: dict[str, Any], url: str) -> str:
    name = raw.get("source") if isinstance(raw.get("source"), str) else ""
    name = re.sub(r"\s*(?:·\s*via|\bvia|\bon)\s+(?:MSN|Yahoo.*)$", "", plain(name, 60))
    return name or (urlsplit(url).hostname or "").removeprefix("www.")


def _headline(title: str, site: str) -> str:
    """A page's title without the section or site name after it: "… | World News", "… - CBS News"."""
    while tail := re.fullmatch(r"(.*\S)\s+([|–—-])\s+([^|]{1,40})", title):
        name = [word for word in re.findall(r"[^\W_]+", tail[3].casefold()) if word != "the"]
        if tail[2] != "|" and not (name and all(word in site.casefold() for word in name)):
            break
        title = tail[1]
    return title


def _story(result) -> Story | None:
    raw = result.raw or {}
    url = _web_link(result.url)
    title = _headline(plain(result.title, 200), f"{urlsplit(url or '').hostname} {_outlet(raw, url or '')}")
    when = next((parsed for key in ("date", "published_date", "page_age")
                 if (parsed := _when(raw.get(key) if isinstance(raw.get(key), str) else None))), None)
    # Without a date nobody can say it is from the last day.
    if not url or not title or when is None:
        return None
    return Story(_outlet(raw, url), title, plain(raw.get("body") or raw.get("description") or result.snippet, 260),
                 url, when)


def _clients(config):
    """The connected news search, then the keyless one."""
    from ..search.base import SearchProvider
    from ..search.factory import get_search_client

    first = get_search_client(config, max_results=SEARCH_RESULTS)
    if first is not None and first.PROVIDER not in (SearchProvider.REDDIT, SearchProvider.DUCKDUCKGO):
        yield first
    keyless = get_search_client(config, SearchProvider.DUCKDUCKGO, max_results=SEARCH_RESULTS)
    if keyless is not None:
        yield keyless


def search(config, label: str, *, weekly: bool = False) -> list[Story] | None:
    """What a news search has on ``label``, or None when every search failed or came back empty.

    An empty answer isn't "no news": the keyless search gives one now and then for a topic it has stories on.
    """
    from ..search.base import SearchError

    for client in _clients(config):
        stories: list[Story] = []
        # The keyless search sometimes says "nothing" and then answers when asked again.
        for attempt in range(1 if client.REQUIRES_API_KEY else 2):
            if attempt:
                time.sleep(_EMPTY_RETRY_S)
            for query in (label, f"{label} news"):
                try:
                    results = client.search_news(query, max_results=SEARCH_RESULTS, time_range="w" if weekly else "d")
                except SearchError as error:
                    logger.warning("Topic news search failed: %s", error)
                    continue
                stories += [story for result in results if (story := _story(result))]
            if client.REQUIRES_API_KEY:  # may cost money, and nothing else records it
                logger.info("Topic news: 2 searches on %s, %d stories", client.PROVIDER, len(stories))
            if stories:
                return stories
    return None


# ---- together ------------------------------------------------------------------


def _feed_stories() -> list[Story]:
    """The stories of every publisher feed that answered."""
    def attempt(source: Source) -> list[Story]:
        try:
            return _keep(source, lambda: fetch(source))
        except Exception as error:  # noqa: BLE001 - one feed down never stops the report
            logger.warning("Topic report source %s failed: %s", source.name, type(error).__name__)
            return []

    with ThreadPoolExecutor(max_workers=12, thread_name_prefix="topic-feed") as pool:
        return [story for answer in pool.map(attempt, FEEDS) for story in answer]


def ranked(stories: list[Story], label: str) -> list[Story]:
    """The stories several outlets carry first, then known publishers and full matches."""
    known = {source.name for source in FEEDS}
    topic_words = words(label)
    told = [(story, words(story.title) - topic_words) for story in stories]

    def weight(entry: tuple[Story, frozenset[str]]) -> int:
        story, mine = entry
        outlets = {other.source for other, theirs in told
                   if other.source != story.source and len(mine & theirs) >= 2
                   and len(mine & theirs) / max(1, min(len(mine), len(theirs))) >= 0.3}
        return -(len(outlets) + 2 * (story.source in known) + about(story, label))

    return [story for story, _ in sorted(told, key=weight)]


def collect(config, topic: Topic, *, now: datetime, window: timedelta) -> Found:
    """The stories on a typed topic that came out within ``window``, the biggest first."""
    label, weekly = topic.label, window > timedelta(days=2)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="topic-search") as pool:
        searching = pool.submit(search, config, label, weekly=weekly)
        fed = _feed_stories()
        searched = searching.result()
    stories = [story for story in fed if about(story, label)]
    stories += [story for story in searched or () if about(story, label, loosely=True)]
    # The search is asked in two ways, and both may find a story a feed has too: the first one counts.
    once: dict[str, Story] = {}
    for story in stories:
        if story.published and now - window <= story.published <= now + timedelta(hours=1):
            once.setdefault(story_key(story), story)
    return Found(ranked(list(once.values()), label), searched is not None)


def check(config, topic: Topic, *, now: datetime, window: timedelta) -> Found:
    """:func:`collect` for someone still typing: the same look is reused when they start it."""
    key = (topic.id.casefold(), window)
    found = _keep(key, lambda: collect(config, topic, now=now, window=window))
    if not found.searched:
        with _kept_lock:
            _kept.pop(key, None)
    return replace(found, stories=list(found.stories))
