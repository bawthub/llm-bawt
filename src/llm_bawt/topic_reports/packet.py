"""Whether two stories are the same one, by link or by headline."""
from __future__ import annotations

import hashlib
import re
from urllib.parse import urlsplit

from .sources import Story

_COMMON = frozenset("a an and are as at be by for from has have in into is it its of on or that the this to"
                    " was were will with after over says new".split())


def story_key(story: Story) -> str:
    return link_key(story.url)


def link_key(url: str) -> str:
    """The same for a story tomorrow, whatever tracking its link carries."""
    parts = urlsplit(url)
    query = f"?{parts.query}" if re.search(r"(?:^|&)(?:id|p|story|v)=", parts.query) else ""
    return hashlib.sha256(f"{(parts.hostname or '').removeprefix('www.')}{parts.path.rstrip('/')}{query}"
                          .encode()).hexdigest()


def words(title: str) -> frozenset[str]:
    return frozenset(re.findall(r"[^\W_]+", title.casefold())) - _COMMON


def same_story(one: str, other: str, *, shared: float = 0.75) -> bool:
    """Two outlets' titles for one event, by the part of the shorter one's words they share."""
    a, b = words(one), words(other)
    return bool(a and b) and len(a & b) / min(len(a), len(b)) >= shared and len(a & b) >= 3
