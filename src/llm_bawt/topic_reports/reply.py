"""What a bot's report told, read from its own words (TASK-4786)."""
from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

from .packet import link_key, same_story
from .sources import plain

#: A link in Markdown or on its own. One pair of brackets inside it is its own.
_LINK = re.compile(r"(?:\[([^\[\]]*)\]\(<?)?(https?://[^\s<>()\[\]\"`]+(?:\([^\s()]*\)[^\s<>()\[\]\"`]*)*)")
MAX_TEXT = 260


def _site(url: str) -> str | None:
    """The site a link leads to, or None when it leads nowhere: a model can write any link."""
    try:
        return (urlsplit(url).hostname or "").removeprefix("www.") or None
    except ValueError:
        return None


def told(reply: str, stories: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], set[int]]:
    """The stories in ``reply`` in its order, and the numbers of the ones it was given.

    A story is known by any of its links, or by its headline when a small model leaves the links out. A
    link the bot found by itself counts as a story too.
    """
    by_link = {link_key(url): story for story in stories for url in (story["url"], *story["also"])}
    items: list[dict[str, Any]] = []
    used: set[int] = set()
    links: set[str] = set()

    def add(story: dict[str, Any]) -> None:
        if story["n"] not in used:
            used.add(story["n"])
            items.append(item(story))

    for line in reply.splitlines():
        found = [(name, link) for name, url in _LINK.findall(line) if _site(link := url.rstrip(".,;:!?*'"))]
        known = [story for _, url in found if (story := by_link.get(link_key(url)))]
        for story in known:
            add(story)
        if known:
            continue
        if found and link_key(found[0][1]) not in links:
            name, url = found[0]
            links |= {link_key(url) for _, url in found}
            said = plain(re.sub(r"[*_`#>|]", " ", _LINK.sub(" ", line)).strip(" -–—:()[]\t"), MAX_TEXT)
            items.append({"text": said or plain(name, MAX_TEXT) or url, "update": False,
                          "source": _site(url), "url": url})
        elif not found:
            for story in stories:
                if same_story(line, story["title"]):
                    add(story)
    return items, used


def item(story: dict[str, Any]) -> dict[str, Any]:
    """A story as a report keeps it."""
    return {"text": story["title"], "source": story["source"], "url": story["url"],
            "published": story["published"], "update": story["update"],
            **({"earlier": True} if story["earlier"] else {})}
