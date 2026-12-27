"""Stories for a topic someone typed: a news search, and the publishers' own feeds.

The feeds are read whole and searched here, so a topic in the main news has good
outlets even when the keyless search has a bad day. The search finds the rest.
A story on "Pennsylvania sports" says "Steelers" and none of the topic's words, so
when those find little, the bot's model names what to look for (TASK-4588).
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from itertools import zip_longest
from typing import Any
from urllib.parse import urlsplit

from .packet import MAX_OFFERED, story_key, words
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
NAMES_PROMPT_KEY = "reports.topic_names"
MAX_NAMES = 10
#: A topic's names hardly change, and a small model takes a while to list them.
KEEP_NAMES_S = 7 * 24 * 3600.0

_kept: dict[Any, tuple[float, Any]] = {}
_kept_lock = threading.Lock()


def _keep(key: Any, make, *, seconds: float = KEEP_S, good: Callable[[Any], bool] = lambda value: True) -> Any:
    """What ``make`` gives, reused for ``seconds`` when it is ``good``."""
    now = time.monotonic()
    with _kept_lock:
        for old in [k for k, (until, _) in _kept.items() if now > until]:
            del _kept[old]
        if key in _kept:
            return _kept[key][1]
    value = make()
    if good(value):
        with _kept_lock:
            _kept[key] = (now + seconds, value)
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


def _telling(label: str, fed: list[Story]) -> str:
    """The topic's words that are rarest in today's feeds: "gardening" of "home gardening"."""
    wanted, _ = _wanted(label)
    told = [_said(f"{story.title} {story.summary}") for story in fed]
    count = {word: sum(word in said for said in told) for word in wanted if not word.isdigit()}
    return " ".join(sorted(word for word in count if count[word] == min(count.values()))) or label


def _mostly(story: Story, label: str) -> bool:
    """Between the two: one word of several ("sports" in a fox hunt) says little about the topic."""
    wanted, _ = _wanted(label)
    return about(story, label) or 2 * len(wanted & _said(f"{story.title} {story.summary}")) > len(wanted)


def _names(name: str, story: Story) -> bool:
    """Whether a story has the whole ``name``. The keyless search glues words: "the PittsburghSteelersadd"."""
    told = f"{story.title} {story.summary}"
    if len(name.split()) == 1:
        return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", told) is not None
    joined = (re.sub(r"[\W_]+", "", text).casefold() for text in (name, told))
    return next(joined) in next(joined)


def _of_name(name: str, stories: list[Story]) -> list[Story]:
    """The stories a search for ``name`` found that are about it.

    Headlines say "Eagles" for "Philadelphia Eagles". The last word is enough once another story has
    the whole name, so a name the model made up finds nothing.
    """
    last = name.split()[-1]
    if not any(_names(name, story) for story in stories):
        return []
    return [story for story in stories if _names(name, story)
            or len(last) >= 5 and last in f"{story.title} {story.summary}"]


def names_for(ask: Callable[[str], str], label: str) -> tuple[str, ...]:
    """The names a topic's stories go by, from the model behind ``ask``. Empty when it gave none."""
    from ..prompts.text import prompt_text

    def listed() -> tuple[str, ...]:
        found: dict[str, str] = {}
        for line in (ask(prompt_text(NAMES_PROMPT_KEY, None, {"topic": label, "max_names": str(MAX_NAMES)})) or "").splitlines():
            name = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*|\s*[(\[].*$|[*`\"“”]", "", line).strip(" .,;:")
            if name == "NONE" or name.startswith("Topic:"):  # the prompt's own words
                continue
            # A sentence around the list, or a general word, isn't a name.
            if 2 <= len(name) <= 50 and len(name.split()) <= 6 and re.search(r"[^\W\d_]", name) and name != name.lower():
                found.setdefault(name.casefold(), name)
        return tuple(found.values())[:MAX_NAMES]

    try:
        return _keep(("names", label.casefold()), listed, seconds=KEEP_NAMES_S, good=bool)
    except Exception as error:  # noqa: BLE001 - the topic's own words still find some
        logger.warning("No names for a report topic: %s", type(error).__name__)
        return ()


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

    An empty answer isn't "no news": the keyless search can miss a topic it has stories on.
    """
    from ..search.base import SearchError

    for client in _clients(config):
        stories: list[Story] = []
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


def _search_names(config, names: tuple[str, ...], *, weekly: bool) -> list[list[Story]]:
    """Each name's stories, from the keyless search only: this many would add up on a paid one."""
    from ..search.base import SearchError

    client = next((client for client in _clients(config) if not client.REQUIRES_API_KEY), None)
    found: dict[str, list[Story]] = {name: [] for name in names}
    failed = 0
    for name in names if client is not None else ():
        try:
            results = client.search_news(name, max_results=SEARCH_RESULTS, time_range="w" if weekly else "d")
        except SearchError as error:
            logger.warning("Topic name search failed: %s", error)
            failed += 1
            if failed == 2:  # it is down or limiting us, and each try can take a while
                break
            continue
        found[name] = _of_name(name, [story for result in results if (story := _story(result))])
    return list(found.values())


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


def _by_words(config, label: str, *, weekly: bool) -> tuple[list[Story], list[Story] | None]:
    """Every feed story, and what a search for the topic as typed gave."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="topic-search") as pool:
        searching = pool.submit(search, config, label, weekly=weekly)
        return _feed_stories(), searching.result()


def collect(config, topic: Topic, *, now: datetime, window: timedelta,
            ask: Callable[[str], str] | None = None) -> Found:
    """The stories on a typed topic that came out within ``window``, the biggest first.

    ``ask`` is the bot's model. It is only asked for names when the topic's own words don't fill a report's list.
    """
    label, weekly = topic.label, window > timedelta(days=2)
    fed, searched = _keep(("words", label.casefold(), weekly), lambda: _by_words(config, label, weekly=weekly),
                          good=lambda looked: looked[1] is not None)

    def once(groups: list[list[Story]]) -> list[dict[str, Story]]:
        """The groups' recent stories. One found again, by a feed or another search, stays where it was first."""
        kept, keys = [], set()
        for group in groups:
            new = {}
            for story in group:
                key = story_key(story)
                if key not in keys and story.published and now - window <= story.published <= now + timedelta(hours=1):
                    keys.add(key)
                    new[key] = story
            kept.append(new)
        return kept

    on_topic = [story for story in fed if about(story, label)]
    (full,) = once([on_topic + [story for story in searched or () if about(story, label)]])
    names = names_for(ask, label) if ask is not None and len(full) < MAX_OFFERED else ()
    telling = _telling(label, fed)
    (loose,) = once([on_topic + [story for story in searched or ()
                                 if about(story, label) or about(story, telling, loosely=True)]])
    by_words = Found(ranked(list(loose.values()), label), searched is not None)
    if not names:
        return by_words

    def named(story: Story) -> bool:
        return any(_names(name, story) for name in names)

    by_name = _search_names(config, names, weekly=weekly)
    groups = once([[story for story in fed if about(story, label) or named(story)]
                   + [story for story in searched or () if _mostly(story, label) or named(story)], *by_name])
    order = ranked([story for group in groups for story in group.values()], label)
    # One from each name in turn, so the team with the most stories doesn't take every place.
    rows = zip_longest(*([story for story in order if story_key(story) in group] for group in groups))
    stories = [story for row in rows for story in row if story is not None]
    return Found(stories, searched is not None or any(by_name)) if stories else by_words


def check(config, topic: Topic, *, now: datetime, window: timedelta, ask: Callable[[str], str] | None = None) -> Found:
    """:func:`collect`, reused for a while. Someone still typing has no model to ask yet."""
    found = _keep((topic.id.casefold(), window, ask is not None),
                  lambda: collect(config, topic, now=now, window=window, ask=ask), good=lambda found: found.searched)
    return replace(found, stories=list(found.stories))
