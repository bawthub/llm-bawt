"""Finding the stories for a report: every source this install has, by event (TASK-4786).

Each source is asked on its own, more than once, in the few plain ways headlines are written. What it
finds is merged with the rest, so a story comes once however many outlets carry it, and the ones most
outlets carry come first. A story on "Texas sports" says "Cowboys" and none of the topic's words, so
the bot says what else to look for, or its model is asked when those find little (TASK-4588). A search
wants every word it is given, so a topic of several parts is also searched part by part (TASK-4908).
"""
from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

from ..search.base import SearchProvider, SearchResult
from ..search.deep import everywhere
from ..search.factory import KEYED_WEB, PROVIDERS, is_search_available, provider_credentials
from ..search.multi import search_all_detailed
from ..search.settings import rejected, search_settings
from ..search.sources import Filters
from . import feeds
from .match import Event, about, in_turn, merge, mostly, names, of_name, pointer, short_name, telling
from .packet import same_story, story_key
from .sources import Story, Topic, _web_link, plain, typed
from .titles import headline, whole_first

logger = logging.getLogger(__name__)

#: How old a story may be: since the last report, and a little for a run that starts late.
WINDOW = {"daily": timedelta(hours=26), "weekly": timedelta(days=7, hours=2)}
#: A ready-made topic's own feeds are quieter, so a story missed on one day still comes later.
FEED_WINDOW = {"daily": timedelta(days=3), "weekly": timedelta(days=8)}
#: Seconds a report may look, and a check while someone waits.
REPORT_S, CHECK_S = 120.0, 20.0
#: How long slow feeds are waited for.
FEEDS_S = 40.0
RETRY_S = 2.0
RESULTS = 20
#: X bills every post it gives.
X_RESULTS = 10
#: Stories a bot is offered. Fewer than this, and the topic's names are searched too.
MAX_OFFERED = 15
ENOUGH = 24
#: Fewer than this without any names, and each part of the topic is searched by itself.
FEW = 6
#: Every news search has stories on this at any time, so one without any isn't working.
CONTROL = "news"
NAMES_PROMPT_KEY = "reports.topic_names"
#: Names searched for one report. A small model makes some up, and those find nothing.
MAX_NAMES, MAX_PAID_NAMES = 15, 5
#: Of the first stories, how many can be about one team, company or person while others have news.
MAX_PER_NAME = 2
#: This many publishers with a story make it one of the day's main ones.
MANY = 3
#: A topic's names hardly change, and a small model takes a while to list them.
KEEP_NAMES_S = 7 * 24 * 3600.0

Ask = Callable[[str], str]
_kept_names: dict[str, tuple[float, tuple[tuple[str, ...], ...]]] = {}
_names_lock = threading.Lock()


# ---- the sources ---------------------------------------------------------------


@dataclass
class SourceUse:
    """One source of Settings > Search, and what a report did or would do with it."""
    id: str
    label: str
    #: ``used``, ``off``, ``asked`` (only when a question names it), ``not_connected`` or ``refused``.
    state: str
    paid: bool = False
    searches: int = 0
    found: int = 0
    #: Why it gave nothing, in words for the user.
    error: str | None = None


def report_sources(config) -> list[SourceUse]:
    """Every source, with whether a report made now would use it."""
    settings = search_settings(config)
    using = everywhere(config, news=True, with_x=settings.x_mode == "news")
    refused = rejected(config)

    def state(provider: SearchProvider) -> str:
        if provider in using:
            return "used"
        if not settings.on(provider.value):
            return "off"
        if PROVIDERS[provider].credentials and not provider_credentials(config, provider):
            return "not_connected"
        if provider.value in refused:
            return "refused"
        return "asked" if provider is SearchProvider.X else "off"

    return [SourceUse(provider.value, known.label, state(provider), known.paid) for provider, known in PROVIDERS.items()]


def _filters(provider: SearchProvider) -> Filters:
    offered = PROVIDERS[provider].sources
    # A search of X alone would pay for the posters' names too.
    return Filters() if provider is SearchProvider.X else Filters(source="news" if "news" in offered else offered[0])


def _queries(provider: SearchProvider, topic: Topic) -> list[str]:
    said = topic.noun.removesuffix(" news") if topic.sources else topic.label
    if "news" not in PROVIDERS[provider].sources:
        return [f"{said} news"]  # slow, or billed by the post
    return [said, f"{said} news", f"top {said} news stories"]


# ---- one source's answers ------------------------------------------------------


def _outlet(result: SearchResult, url: str) -> str:
    raw = result.raw or {}
    profile = raw.get("profile")
    name = (profile.get("name") if isinstance(profile, dict) else None) or raw.get("source") or result.author
    name = re.sub(r"\s*(?:·\s*via|\bvia|\bon)\s+(?:MSN|Yahoo.*)$", "", plain(name, 60)) if isinstance(name, str) else ""
    return name or (urlsplit(url).hostname or "").removeprefix("www.")


def _story(result: SearchResult) -> Story | None:
    url = _web_link(result.url)
    # Without a date nobody can say it is from the last day.
    if not url or result.published is None:
        return None
    outlet, raw = _outlet(result, url), result.raw or {}
    title = headline(plain(result.title, 200), f"{urlsplit(url).hostname} {outlet}")
    if not title:
        return None
    return Story(outlet, title, plain(raw.get("body") or raw.get("description") or result.snippet, 260),
                 url, result.published, kind=result.kind or "news")


class _Look:
    """One gathering under way. What has arrived stays when the time is up."""

    def __init__(self, config, topic: Topic, window: str, uses: list[SourceUse], seconds: float) -> None:
        self.config, self.topic, self.window = config, topic, window
        self.uses = {SearchProvider(use.id): use for use in uses if use.state == "used"}
        self.until = time.monotonic() + seconds
        self.found: list[Story] = []
        self.named: dict[str, list[Story]] = {}
        #: The searches known to work although they found nothing on the topic.
        self.working: set[SearchProvider] = set()
        self.fed: dict[Any, list[Story]] = {}

    @property
    def left(self) -> float:
        return max(0.0, self.until - time.monotonic())

    async def in_time(self, work: dict[SearchProvider, Awaitable[None]], seconds: float | None = None) -> None:
        """Do ``work`` side by side until the time is up, and note which sources were cut short."""
        tasks = {asyncio.ensure_future(job): provider for provider, job in work.items()}
        if not tasks:
            return
        done, late = await asyncio.wait(tasks, timeout=self.left if seconds is None else min(seconds, self.left))
        for task in late:
            task.cancel()
            use = self.uses[tasks[task]]
            use.error = use.error or f"{use.label} took too long."
        for task in done:
            if error := task.exception():
                logger.warning("Report source %s failed: %s", tasks[task].value, type(error).__name__)
                self.uses[tasks[task]].error = f"{self.uses[tasks[task]].label} failed."

    async def search(self, provider: SearchProvider, query: str) -> list[Story] | None:
        """One search, tried twice. None when it failed both times."""
        use = self.uses[provider]
        for again in (False, True):
            if again:
                await asyncio.sleep(RETRY_S)
            use.searches += 1
            answer = await search_all_detailed(
                self.config, query, providers=[provider], time_range=self.window, filters=_filters(provider),
                max_results=X_RESULTS if provider is SearchProvider.X else RESULTS)
            if provider.value in answer.providers:
                use.found += len(answer.results)
                return [story for result in answer.results if (story := _story(result))]
            use.error = answer.errors.get(provider.value) or f"{use.label} failed."
        return None

    async def topic_searches(self, provider: SearchProvider) -> None:
        for query in _queries(provider, self.topic):
            stories = await self.search(provider, query)
            if stories is None:
                return
            self.found += stories
        self.uses[provider].error = None

    async def name_searches(self, provider: SearchProvider, wanted: list[str]) -> None:
        for name in wanted:
            for query in (name, _nickname(name)):
                if not query or self.named.get(name):
                    continue
                stories = await self.search(provider, query)
                if stories is None:
                    return
                self.named[name] = of_name(name, stories) if query == name else [
                    replace(story, name=name) for story in stories if names(query, story)]

    async def part_searches(self, provider: SearchProvider, parts: list[str]) -> None:
        for part in parts:
            stories = await self.search(provider, part)
            if stories is None:
                return
            self.named[part] = [story for story in stories if about(story, part)]

    async def try_out(self, provider: SearchProvider) -> None:
        """Whether a search that found nothing works at all."""
        use = self.uses[provider]
        found = use.found
        if await self.search(provider, CONTROL):
            self.working.add(provider)
            use.found = found  # these aren't on the topic
        else:
            use.error = use.error or f"{use.label} isn't giving any news right now."

    async def read_feeds(self) -> None:
        use = self.uses[SearchProvider.FEEDS]
        use.searches = 1
        for patience in (FEEDS_S, FEEDS_S / 4):  # the second round only reads what failed or was slow
            self.fed = await asyncio.to_thread(feeds.read, patience=min(patience, max(1.0, self.left - 1)))
            if len(self.fed) == len(set(feeds.FEEDS)):
                break
        use.found = sum(map(len, self.fed.values()))
        silent = {source.name for source in feeds.FEEDS if source not in self.fed}
        use.error = f"No answer from {', '.join(sorted(silent))}." if silent else None


# ---- the names a topic goes by -------------------------------------------------


def _nickname(name: str) -> str:
    """What headlines call a long formal name: "Texas Christian University Horned Frogs" is "Horned Frogs"."""
    said = name.split()
    return " ".join(said[-2:]) if len(said) > 3 and all(word[0].isupper() for word in said[-2:]) else ""


def typed_parts(label: str) -> list[str]:
    """The topic once for each part its own words list: "Ohio pro and college sports" is Ohio pro sports
    and Ohio college sports. Two capitalized words can be one name, as in "Dungeons and Dragons"."""
    listed = re.search(r"([\w-]+(?:, [\w-]+)*),? (?:and|or|&) ([\w-]+)", label)
    parts = [*listed[1].split(", "), listed[2]] if listed else []
    if all(part[0].isupper() for part in parts):
        return []
    return [" ".join(f"{label[:listed.start()]}{part}{label[listed.end():]}".split()) for part in parts]


def subjects(label: str) -> list[str]:
    """What a topic of several subjects is about: "AI news and agentic coding" is AI, and agentic coding.
    Empty for one subject, and for "and" inside a name."""
    said, cut = [], 0
    for joint in re.finditer(r"\s*[,;/]\s*(?:(?:and|or)\s+)?|\s+(?:and|or|plus|&)\s+", label):
        around = label[:joint.start()].split()[-1:] + label[joint.end():].split()[:1]
        if len(around) < 2 or all(word.istitle() for word in around):
            continue
        said.append(label[cut:joint.start()])
        cut = joint.end()
    if not said:
        return []
    # "General AI news" is news on AI, but General Motors is a name.
    found = (re.sub(r"^[Gg]eneral\s+(?=[A-Z]{2}|[a-z])", "", typed(part).label) for part in (*said, label[cut:]))
    return list(dict.fromkeys(filter(None, found)))


def names_for(ask: Ask, label: str) -> tuple[tuple[str, ...], ...]:
    """The names a topic's stories go by, for each part of the topic, from the model behind ``ask``.

    A small model can miss a part the reader typed, so each of those is asked about on its own too, and
    the names only that gave come first. Empty when the topic as a whole has no names.
    """
    whole = _names_of(ask, label)
    found = {name.casefold() for part in whole for name in part}
    typed = []
    for part in typed_parts(label) if whole else ():
        new = tuple(name for some in _names_of(ask, part) for name in some if name.casefold() not in found)
        found.update(name.casefold() for name in new)
        typed += [new] if new else []
    return (*typed, *whole)


def _names_of(ask: Ask, label: str) -> tuple[tuple[str, ...], ...]:
    """The model's names for each part it splits ``label`` into, kept for a while.

    Asked for one plain list, a small model names a few teams of the biggest sport and makes up the rest.
    """
    from ..prompts.text import prompt_text

    key, now = label.casefold(), time.monotonic()
    with _names_lock:
        until, kept = _kept_names.get(key, (0.0, ()))
    if until > now:
        return kept
    try:
        parts = _listed(ask(prompt_text(NAMES_PROMPT_KEY, None, {"topic": label})) or "")
    except Exception as error:  # noqa: BLE001 - the topic's own words still find some
        logger.warning("No names for a report topic: %s", type(error).__name__)
        return ()
    if parts:
        with _names_lock:
            _kept_names[key] = now + KEEP_NAMES_S, parts
    return parts


def _listed(answer: str) -> tuple[tuple[str, ...], ...]:
    found: set[str] = set()
    parts = []
    for line in answer.splitlines():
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


# ---- together ------------------------------------------------------------------


@dataclass
class Gathered:
    """``events`` the best first. ``told`` are news on something an earlier report had."""
    events: list[Event] = field(default_factory=list)
    told: list[Event] = field(default_factory=list)
    sources: list[SourceUse] = field(default_factory=list)
    #: False when the sources may have missed today's news, so an empty list doesn't mean there is none.
    answered: bool = False

    def used(self) -> list[dict[str, Any]]:
        """What each source did, for the report's record. The ones it never asks are left out."""
        return [asdict(use) for use in self.sources if use.state == "used"]


def _publishers(event: Event) -> int:
    return len({story.source.casefold() for story in event.stories if not pointer(story.url)})


async def gather(config, topic: Topic, *, now: datetime, cadence: str = "daily", ask: Ask | None = None,
                 look_for: Iterable[str] = (), seconds: float = REPORT_S, free_only: bool = False,
                 seen_keys: Iterable[str] = (),
                 seen_titles: Iterable[str] = ()) -> Gathered:
    """The events on ``topic`` since the last report.

    ``look_for`` are the names the bot itself gave. Without them ``ask``, a model, is asked for some when the
    topic's own words don't find enough.
    ``free_only`` leaves the sources that cost money alone.
    """
    uses = await asyncio.to_thread(report_sources, config)
    if free_only:
        uses = [replace(use, state="off") if use.paid and use.state == "used" else use for use in uses]
    look = _Look(config, topic, "w" if cadence == "weekly" else "d", uses, seconds)
    searches = [provider for provider in look.uses if provider is not SearchProvider.FEEDS]
    # Names still need time after the first round.
    first = seconds * 0.6
    await look.in_time({**{provider: look.topic_searches(provider) for provider in searches},
                        **({SearchProvider.FEEDS: look.read_feeds()} if SearchProvider.FEEDS in look.uses else {})}, first)
    keyed = [provider for provider in searches if provider in KEYED_WEB]
    stand_in = SearchProvider.DUCKDUCKGO
    if (stand_in not in look.uses and not any(look.uses[provider].found for provider in keyed)
            and is_search_available(stand_in)):
        use = next(use for use in uses if use.id == stand_in.value)
        use.state = "used"
        look.uses[stand_in] = use
        await look.in_time({stand_in: look.topic_searches(stand_in)}, first)
    parts = tuple((name,) for name in dict.fromkeys(" ".join(name.split()) for name in look_for) if name)
    if not parts and ask is not None and look.left > 0 and len(_events(look, (), now, cadence)) < ENOUGH:
        try:
            parts = await asyncio.wait_for(asyncio.to_thread(names_for, ask, topic.label), look.left)
        except TimeoutError:
            logger.warning("The names of a report topic took too long")
    free = [provider for provider in look.uses if "web" in PROVIDERS[provider].sources and not look.uses[provider].paid]
    if parts:
        listed = in_turn(parts)
        paid = [provider for provider in keyed if look.uses[provider].found]
        await look.in_time({provider: look.name_searches(provider, listed[:MAX_NAMES]) for provider in free[:1]}
                           or {provider: look.name_searches(provider, listed[:MAX_PAID_NAMES]) for provider in paid[:1]})
    for some in _splits(topic) if free else ():
        if look.left > 0 and len(_events(look, parts, now, cadence)) < FEW:
            await look.in_time({free[0]: look.part_searches(free[0], some)})
    await look.in_time({provider: look.try_out(provider) for provider in free[:1] if not look.uses[provider].found})
    events = await asyncio.to_thread(_events, look, parts, now, cadence)
    fresh, told = _unseen(events, frozenset(seen_keys), list(seen_titles))
    fresh[:MAX_OFFERED] = await asyncio.to_thread(_whole_titles, fresh[:MAX_OFFERED])
    own = any(look.fed.get(source) for source in topic.sources)
    logger.info("Report stories: %d events from %s", len(events),
                ", ".join(f"{use.id} ({use.searches} searches, {use.found} found)" for use in look.uses.values()))
    return Gathered(fresh, told, uses, own or any(
        provider in look.working or _answered(provider, use) for provider, use in look.uses.items()))


def _splits(topic: Topic) -> list[list[str]]:
    """The ways to search a topic part by part, the likelier first."""
    if topic.sources:
        return []
    shared, apart = typed_parts(topic.label), subjects(topic.label)
    # With "news" inside, or nothing to share, the parts are subjects of their own.
    if any(part.casefold() not in topic.label.casefold() for part in shared) and not re.search(
            r"\b(?:news|headlines|stories|updates)(?:\s*[,;/]|\s+(?:and|or|plus|&)\s)", topic.label, re.IGNORECASE):
        return [shared, apart] if apart else [shared]
    return [apart] if apart else []


def _answered(provider: SearchProvider, use: SourceUse) -> bool:
    """Whether an empty search means there is no news. One without a key also comes back empty when it is
    turned away (:meth:`_Look.try_out` tells), and the feeds aren't about the topic."""
    if provider is SearchProvider.FEEDS:
        return False
    return use.found > 0 or provider in KEYED_WEB and use.searches > 0 and use.error is None


def _events(look: _Look, parts: tuple[tuple[str, ...], ...], now: datetime, cadence: str) -> list[Event]:
    """What was found on the topic, by event, in the order to offer it."""
    topic, label = look.topic, look.topic.label
    listed = in_turn(parts)

    def recent(story: Story, window: timedelta) -> bool:
        return story.published is not None and now - window <= story.published <= now + timedelta(hours=1)

    fed = [story for stories in look.fed.values() for story in stories]
    rare = telling(label, fed)
    ours: list[Story] = [story for source in topic.sources for story in look.fed.get(source, ())
                         if recent(story, FEED_WINDOW[cadence])]
    on_topic = {story_key(story) for story in ours}
    searched = [story for story in look.found if recent(story, WINDOW[cadence])]

    def named(story: Story) -> str:
        return next((name for name in listed if names(name, replace(story, summary=""))), None) or next(
            (name for name in listed if short_name(name)
             and names(name.split()[-1], replace(story, summary=""))), None) or next(
            (name for name in listed if names(name, story)), "")

    today = [*(story for story in fed if recent(story, WINDOW[cadence])), *searched]
    by_name = [story for stories in look.named.values() for story in stories if recent(story, WINDOW[cadence])]
    on_topic |= {story_key(story) for story in by_name}
    on_topic |= {story_key(story) for story in today if about(story, label) or any(names(name, story) for name in listed)}
    # With names, one word of several isn't enough: the names find the rest. Unless they found nothing.
    if listed:
        on_topic |= {story_key(story) for story in searched if mostly(story, label)}
    if not listed or not on_topic:
        on_topic |= {story_key(story) for story in searched if about(story, rare, loosely=True)}
    pool = [*ours, *today, *by_name]
    # A main story may use none of the topic's words, but then a search on the topic has to have found it.
    from_search = {story_key(story) for story in searched}
    events = [event for event in merge([replace(story, name=named(story) or story.name) for story in pool], label)
              if any(story_key(story) in on_topic for story in event.stories)
              or _publishers(event) >= MANY and any(story_key(story) in from_search for story in event.stories)]
    return _ordered(events, parts, label)


def _ordered(events: list[Event], parts: tuple[tuple[str, ...], ...], label: str) -> list[Event]:
    """The day's main stories, then one from each part of the topic in turn, so none takes every place."""
    def weight(event: Event) -> tuple:
        return (-_publishers(event), pointer(event.story.url), event.story.source not in feeds.KNOWN,
                not about(event.story, label))

    events = sorted(events, key=weight)
    main: list[Event] = []
    for event in events:
        if _publishers(event) >= MANY and (
                not event.story.name or sum(one.story.name == event.story.name for one in main) < MAX_PER_NAME):
            main.append(event)
    rest = [event for event in events if not any(event is one for one in main)]
    known = {name for part in parts for name in part}
    return main + in_turn(
        in_turn([event for event in rest if (event.story.name if event.story.name in known else "") == name]
                for name in part) for part in (("",), *parts))


def _unseen(events: list[Event], keys: frozenset[str], titles: list[str]) -> tuple[list[Event], list[Event]]:
    """The events no report had, and those with something new since one did. The rest were told in full."""
    fresh, told = [], []
    for event in events:
        new = [story for story in event.stories
               if story_key(story) not in keys and not any(same_story(story.title, title) for title in titles)]
        if len(new) == len(event.stories):
            fresh.append(event)
        elif 2 * len(new) > len(event.stories):
            told.append(Event(new[0], new[1:]))
    return fresh, told


def _whole_titles(events: list[Event]) -> list[Event]:
    """The events with cut headlines made whole from their pages, in the same order."""
    whole = {story_key(story): story for story in whole_first([event.story for event in events])}
    return [replace(event, story=whole.get(story_key(event.story), event.story)) for event in events]
