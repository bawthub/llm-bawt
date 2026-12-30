"""Which stories are on a topic, and which of them are about one event."""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from typing import Any
from urllib.parse import urlsplit

from .feeds import KNOWN
from .packet import same_story, story_key, words
from .sources import Story
from .titles import is_cut

#: How alike two groups of stories must be to be one event. Tuned on a day of three topics (TASK-4786).
ALIKE = 0.2
#: Pages that point at someone else's story, so another outlet's link is the better one to give.
_POINTERS = ("techmeme.com", "reddit.com", "youtube.com", "youtu.be", "x.com", "twitter.com", "msn.com", "news.google.com")
_COMMON = frozenset(
    "a an and are as at be by for from has have had in into is it its of on or that the this to was were will with"
    " after over says new say said he she his her their they who what how why when not but more than about your you we"
    " our can could would may just out up amid against been all one two first year day today top best story stories"
    " news latest here some most million billion percent monday tuesday wednesday thursday friday saturday sunday"
    " january february march april june july august september october november december".split())


@dataclass(frozen=True)
class Event:
    """One thing that happened, by the best story about it. ``others`` are the rest, best first."""
    story: Story
    others: list[Story] = field(default_factory=list)

    @property
    def stories(self) -> list[Story]:
        return [self.story, *self.others]

    @property
    def outlets(self) -> list[str]:
        """Who carries it, the linked one first."""
        return list({story.source.casefold(): story.source for story in self.stories}.values())


def in_turn(groups: Iterable[list[Any]]) -> list[Any]:
    """The first of each group, then the second of each."""
    return [one for row in zip_longest(*groups) for one in row if one is not None]


# ---- on the topic --------------------------------------------------------------


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _told(story: Story) -> str:
    return f"{story.title} {story.summary}"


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
    told = _told(story)
    said = _said(told)
    if short and re.search(rf"\b{re.escape(short)}\b", told):
        return True
    if loosely:
        return bool({word for word in wanted if not word.isdigit()} & said) or wanted <= said
    return bool(wanted) and wanted <= said


def mostly(story: Story, label: str) -> bool:
    """Between the two: one word of several ("sports" in a fox hunt) says little about the topic."""
    wanted, _ = _wanted(label)
    return about(story, label) or 2 * len(wanted & _said(_told(story))) > len(wanted)


def telling(label: str, stories: Iterable[Story]) -> str:
    """The topic's words that are rarest in today's news: "gardening" of "home gardening"."""
    wanted, _ = _wanted(label)
    told = [_said(_told(story)) for story in stories]
    count = {word: sum(word in said for said in told) for word in wanted if not word.isdigit()}
    return " ".join(sorted(word for word in count if count[word] == min(count.values()))) or label


def names(name: str, story: Story) -> bool:
    """Whether a story has the whole ``name``. The keyless search glues words: "the PittsburghSteelersadd"."""
    told = _told(story)
    if len(name.split()) == 1:
        return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", told) is not None
    joined = (re.sub(r"[\W_]+", "", text).casefold() for text in (name, told))
    return next(joined) in next(joined)


def short_name(name: str) -> str:
    """The last word of a name when headlines may say only that: "Eagles", but not the "agents" of "AI agents"."""
    last = name.split()[-1]
    return last if len(last) >= 5 and last[0].isupper() else ""


def of_name(name: str, stories: list[Story]) -> list[Story]:
    """The stories a search for ``name`` found that are about it.

    Headlines say "Eagles" for "Philadelphia Eagles". The last word is enough once another story has
    the whole name, so a name the model made up finds nothing.
    """
    last = short_name(name)
    if not any(names(name, story) for story in stories):
        return []
    return [replace(story, name=story.name or name) for story in stories
            if names(name, story) or last and last in _told(story)]


# ---- one event -----------------------------------------------------------------


def _telling_words(text: str, topic: frozenset[str]) -> frozenset[str]:
    said = {_stem(word) for word in re.findall(r"[^\W_]+", text.casefold())
            if len(word) > 1 and not re.fullmatch(r"\d{4}", word)}
    return frozenset(said - _COMMON - topic)


def merge(stories: list[Story], label: str) -> list[Event]:
    """The stories by event, the one most outlets carry first.

    Outlets put one event in different words, so a rare word they share counts for more than a common
    one, and a story joins a group by how alike it is to all of it, not to one member.
    """
    kept: dict[str, Story] = {}
    for story in stories:
        key = story_key(story)
        if key not in kept:
            kept[key] = story
        elif len(story.summary) > len(kept[key].summary):
            kept[key] = replace(kept[key], summary=story.summary, name=kept[key].name or story.name)
    pool = list(kept.values())
    if not pool:
        return []
    topic = frozenset(_stem(word) for word in re.findall(r"[^\W_]+", label.casefold()))
    titles = [_telling_words(story.title, topic) for story in pool]
    full = [title | _telling_words(story.summary, topic) for title, story in zip(titles, pool, strict=True)]
    count = Counter(word for said in full for word in said)
    weight = {word: math.log(1 + len(pool) / many) for word, many in count.items()}

    def covered(part: frozenset[str], whole: frozenset[str]) -> float:
        shared = part & whole
        return sum(map(weight.__getitem__, shared)) / sum(map(weight.__getitem__, part)) if len(shared) >= 3 else 0.0

    def alike(a: int, b: int) -> float:
        if same_story(pool[a].title, pool[b].title):
            return 1.0
        return (covered(titles[a], full[b]) + covered(titles[b], full[a])
                + (covered(full[a], full[b]) + covered(full[b], full[a])) / 2) / 3

    groups = {number: [number] for number in range(len(pool))}
    # The summed likeness of every two groups; joining two adds theirs up.
    total = {number: {} for number in groups}
    for a in groups:
        for b in range(a):
            if score := alike(a, b):
                total[a][b] = total[b][a] = score
    while True:
        best, pair = 0.0, None
        for a, near in total.items():
            for b, score in near.items():
                if b < a and (mean := score / len(groups[a]) / len(groups[b])) > best:
                    best, pair = mean, (b, a)
        if pair is None or best < ALIKE:
            break
        one, other = pair
        groups[one] += groups.pop(other)
        for number, score in total.pop(other).items():
            del total[number][other]
            if number != one:
                total[one][number] = total[number][one] = total[one].get(number, 0.0) + score
    events = [_event([pool[number] for number in group]) for group in groups.values()]
    return sorted(events, key=lambda event: -len(event.outlets))


def pointer(url: str) -> bool:
    host = (urlsplit(url).hostname or "").removeprefix("www.")
    return any(host == site or host.endswith(f".{site}") for site in _POINTERS)


def _event(stories: list[Story]) -> Event:
    first, *others = sorted(stories, key=lambda story: (
        pointer(story.url), is_cut(story.title), story.source not in KNOWN, -len(story.summary)))
    return Event(replace(first, name=next((story.name for story in (first, *others) if story.name), "")), others)
