"""Which collected stories are new to this user, and the text the model sees."""
from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from datetime import datetime, timedelta
from itertools import zip_longest
from urllib.parse import urlsplit

from .sources import Story

#: Stories offered to the model. With their summaries this is about 2,200 tokens.
MAX_OFFERED = 24
_COMMON = frozenset("a an and are as at be by for from has have in into is it its of on or that the this to"
                    " was were will with after over says new".split())


def story_key(story: Story) -> str:
    """The same story tomorrow, whatever tracking its link carries."""
    parts = urlsplit(story.url)
    query = f"?{parts.query}" if re.search(r"(?:^|&)(?:id|p|story)=", parts.query) else ""
    return hashlib.sha256(f"{(parts.hostname or '').removeprefix('www.')}{parts.path.rstrip('/')}{query}"
                          .encode()).hexdigest()


def words(title: str) -> frozenset[str]:
    return frozenset(re.findall(r"[^\W_]+", title.casefold())) - _COMMON


def same_story(one: str, other: str, *, shared: float = 0.75) -> bool:
    """Two outlets' titles for one event, by the part of the shorter one's words they share."""
    a, b = words(one), words(other)
    return bool(a and b) and len(a & b) / min(len(a), len(b)) >= shared and len(a & b) >= 3


def fresh(found: dict[str, list[Story]], *, seen_keys: set[str], seen_titles: Iterable[str],
          now: datetime, window: timedelta) -> list[Story]:
    """New stories, taking one from each source in turn, in the order feeds rank them."""
    known, keys, picked = list(seen_titles), set(seen_keys), []
    for row in zip_longest(*found.values()):
        for story in row:
            if story is None or story_key(story) in keys:
                continue
            if story.published is not None and not now - window <= story.published <= now + timedelta(hours=1):
                continue
            keys.add(story_key(story))
            if any(same_story(story.title, title) for title in known):
                continue
            known.append(story.title)
            picked.append(story)
    return picked


def render(stories: list[Story]) -> str:
    return "\n".join(
        f"[{number}] {story.source}"
        f"{f', {story.published:%b} {story.published.day}' if story.published else ''}: {story.title}"
        f"{f' | {story.summary}' if story.summary else ''}"
        for number, story in enumerate(stories, start=1))
