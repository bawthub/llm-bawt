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
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from itertools import zip_longest
from typing import Any
from urllib.parse import urlsplit

from .packet import MAX_OFFERED, story_key, words
from .sources import TOPICS, Source, Story, Topic, _web_link, fetch, plain
from .titles import headline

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
#: Names searched for one report. A small model makes some up, and those find nothing.
MAX_NAMES = 15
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


def _nickname(name: str) -> str:
    """What headlines call a long formal name: "Pennsylvania State University Nittany Lions" is "Nittany Lions"."""
    said = name.split()
    return " ".join(said[-2:]) if len(said) > 3 and all(word[0].isupper() for word in said[-2:]) else ""


def _whose(story: Story, names: list[str]) -> str:
    """The one of ``names`` a story is about, by its headline before its summary. Empty when it has none."""
    title = replace(story, summary="")
    return next((name for name in names if _names(name, title)), None) or next(
        (name for name in names if len(name.split()[-1]) >= 5 and _names(name.split()[-1], title)), None) or next(
        (name for name in names if _names(name, story)), "")


def _in_turn(groups: Iterable[list[Any]]) -> list[Any]:
    """The first of each group, then the second of each."""
    return [one for row in zip_longest(*groups) for one in row if one is not None]


def _typed_parts(label: str) -> list[str]:
    """The topic once for each part its own words list: "Ohio pro and college sports" is Ohio pro sports
    and Ohio college sports. Two capitalized words can be one name, as in "Dungeons and Dragons"."""
    listed = re.search(r"([\w-]+(?:, [\w-]+)*),? (?:and|or|&) ([\w-]+)", label)
    parts = [*listed[1].split(", "), listed[2]] if listed else []
    if all(part[0].isupper() for part in parts):
        return []
    return [" ".join(f"{label[:listed.start()]}{part}{label[listed.end():]}".split()) for part in parts]


def names_for(ask: Callable[[str], str], label: str) -> tuple[tuple[str, ...], ...]:
    """The names a topic's stories go by, for each part of the topic, from the model behind ``ask``.

    A small model can miss a part the reader typed, so each of those is asked about on its own too, and
    the names only that gave come first. Empty when the topic as a whole has no names.
    """
    whole = _names_of(ask, label)
    found = {name.casefold() for part in whole for name in part}
    typed = []
    for part in _typed_parts(label) if whole else ():
        new = tuple(name for names in _names_of(ask, part) for name in names if name.casefold() not in found)
        found.update(name.casefold() for name in new)
        typed += [new] if new else []
    return (*typed, *whole)


def _names_of(ask: Callable[[str], str], label: str) -> tuple[tuple[str, ...], ...]:
    """The model's names for each part it splits ``label`` into.

    Asked for one plain list, a small model names a few teams of the biggest sport and makes up the rest.
    """
    from ..prompts.text import prompt_text

    def listed() -> tuple[tuple[str, ...], ...]:
        found: set[str] = set()
        parts = []
        for line in (ask(prompt_text(NAMES_PROMPT_KEY, None, {"topic": label})) or "").splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*|\([^()]*\)|\[[^\[\]]*\]|[*`\"“”]", "", line)
            if line.startswith("Topic:"):  # the prompt's own words
                continue
            part = []
            before, _, given = line.rpartition(": ")
            # A small model can turn the line around: "Temple Owls: basketball".
            if len(before.split()) > 1 and given == given.lower() and given.strip(" .") != "none":
                given = before
            for name in re.split(r",(?:\s*and\s)?", given):
                name = re.sub(r"(?:^|\s+)(?:Inc|Corp|Corporation|LLC|Ltd)$", "", name.strip(" .;:"))
                # A sentence around the list, or a general word, isn't a name.
                if (2 <= len(name) <= 50 and len(name.split()) <= 6 and re.search(r"[^\W\d_]", name)
                        and name != name.lower() and name.casefold() not in found | {"none"}):
                    found.add(name.casefold())
                    part.append(name)
            if part:
                parts.append(tuple(part))
        return tuple(parts)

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


def _story(result) -> Story | None:
    raw = result.raw or {}
    url = _web_link(result.url)
    title = headline(plain(result.title, 200), f"{urlsplit(url or '').hostname} {_outlet(raw, url or '')}")
    # Without a date nobody can say it is from the last day.
    if not url or not title or result.published is None:
        return None
    return Story(_outlet(raw, url), title, plain(raw.get("body") or raw.get("description") or result.snippet, 260),
                 url, result.published)


def _clients(config):
    """The connected news search, then the keyless one."""
    from ..search.base import SearchProvider
    from ..search.factory import get_search_client

    first = get_search_client(config, max_results=SEARCH_RESULTS)
    if first is not None and first.PROVIDER != SearchProvider.DUCKDUCKGO:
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


def _search_names(config, names: list[str], *, weekly: bool) -> dict[str, list[Story]]:
    """Each name's stories, from the keyless search only: this many would add up on a paid one."""
    from ..search.base import SearchError

    client = next((client for client in _clients(config) if not client.REQUIRES_API_KEY), None)
    found: dict[str, list[Story]] = {name: [] for name in names}
    failed = 0
    for name in names if client is not None else ():
        for query in (name, _nickname(name)):
            if not query or found[name]:
                continue
            try:
                results = client.search_news(query, max_results=SEARCH_RESULTS, time_range="w" if weekly else "d")
            except SearchError as error:
                logger.warning("Topic name search failed: %s", error)
                failed += 1
                if failed == 2:  # it is down or limiting us, and each try can take a while
                    return found
                break
            stories = [story for result in results if (story := _story(result))]
            found[name] = (_of_name(name, stories) if query == name
                           else [story for story in stories if _names(query, story)])
    return found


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


def from_feeds(query: str, since: datetime) -> list[Story]:
    """What the publishers' feeds have on ``query`` since then, the biggest first.

    A question's words rarely all fit in a headline, so most of them are enough.
    """
    fed = {story_key(story): story for story in _feed_stories()
           if story.published and story.published >= since and _mostly(story, query)}
    return ranked(list(fed.values()), query)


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
    parts = names_for(ask, label) if ask is not None and len(full) < MAX_OFFERED else ()
    telling = _telling(label, fed)
    (loose,) = once([on_topic + [story for story in searched or ()
                                 if about(story, label) or about(story, telling, loosely=True)]])
    by_words = Found(ranked(list(loose.values()), label), searched is not None)
    if not parts:
        return by_words
    names = _in_turn(parts)[:MAX_NAMES]

    def named(story: Story) -> bool:
        return any(_names(name, story) for name in names)

    by_name = _search_names(config, names, weekly=weekly)
    groups = once([[story for story in fed if about(story, label) or named(story)]
                   + [story for story in searched or () if _mostly(story, label) or named(story)], *by_name.values()])
    order = ranked([replace(story, name=_whose(story, names) or name)
                    for name, group in zip(("", *by_name), groups, strict=True) for story in group.values()], label)
    # One from each part in turn, and in a part one from each name: the team or the sport with the
    # most stories doesn't take every place.
    stories = _in_turn(_in_turn([story for story in order if story.name == name] for name in part)
                       for part in (("",), *parts))
    return Found(stories, searched is not None or any(by_name.values())) if stories else by_words


def check(config, topic: Topic, *, now: datetime, window: timedelta, ask: Callable[[str], str] | None = None) -> Found:
    """:func:`collect`, reused for a while. Someone still typing has no model to ask yet."""
    found = _keep((topic.id.casefold(), window, ask is not None),
                  lambda: collect(config, topic, now=now, window=window, ask=ask), good=lambda found: found.searched)
    return replace(found, stories=list(found.stories))
