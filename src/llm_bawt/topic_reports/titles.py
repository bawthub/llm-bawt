"""Whole headlines. A news search gives many cut off at about 80 characters (TASK-4649)."""
from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from urllib.parse import urlsplit

import httpx

from .sources import USER_AGENT, Story, plain

logger = logging.getLogger(__name__)

#: A page names itself near its top, so a slow or long one isn't worth waiting for.
PAGE_S = 4.0
PAGE_BYTES = 400_000
_CUT = r"(?:\.{3,}|…)"
#: A quote that closes before any opened. "Steelers’ Howard" and a 65" TV have none.
_CLOSES = re.compile(r"(?:[^'‘\"“’”]|(?<=\w)['’](?=\w))*(?:(?<=[,!?])(['’\"])|(?<=[^\d\s])([\"”]))(?=\s)")
_OPENING = {"’": "‘", "”": "“"}


def is_cut(title: str) -> bool:
    """Whether a headline is missing its end or its start."""
    return re.search(rf"^{_CUT}|{_CUT}$", title) is not None


def _without_site(title: str, site: str) -> str:
    """A page's title without the section or site name after it: "… | World News", "… - CBS News"."""
    title = re.sub(rf"\s+[|–—-]\s*{_CUT}$", "", title)  # only the site's name was cut
    while tail := re.fullmatch(r"(.*\S)\s+([|–—-])\s+([^|]{1,40})", title):
        name = [word for word in re.findall(r"[^\W_]+", tail[3].casefold()) if word != "the"]
        if tail[2] != "|" and not (name and all(word in site.casefold() for word in name)):
            break
        title = tail[1]
    return title


def headline(title: str, site: str) -> str:
    """A search result's title as a headline. One that is cut ends after a whole word, with "…"."""
    title = re.sub(rf"^{_CUT}\s*", "… ", _without_site(title, site))
    title = re.sub(rf"[\s,;:–—-]+\S*{_CUT}$", "…", title)
    if closes := _CLOSES.match(title):  # the search dropped the first character
        mark = closes[1] or closes[2]
        title = _OPENING.get(mark, mark) + title
    return title


def _letters(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).casefold()


def _page_titles(url: str) -> list[str]:
    """What a page calls itself, for sharing first. Redirects aren't followed: a result links to the story itself."""
    until, head = time.monotonic() + PAGE_S, ""
    with httpx.stream("GET", url, timeout=PAGE_S, headers={"User-Agent": USER_AGENT}) as response:
        if response.status_code != 200:
            return []
        for chunk in response.iter_text():
            head += chunk
            if "</head" in chunk or len(head) > PAGE_BYTES or time.monotonic() > until:
                break
    shared = [content[2] for tag in re.findall(r"<meta\s[^<>]*>", head) if re.search(r"[\"']og:title[\"']", tag)
              if (content := re.search(r"\bcontent=([\"'])(.*?)\1", tag, re.DOTALL))]
    return shared + re.findall(r"<title\b[^<>]*>([^<]*)", head)[:1]


def _whole(story: Story) -> Story:
    """The story with its page's title, if that has all of the cut one: a sign-in page's title doesn't."""
    try:
        titles = _page_titles(story.url)
    except Exception as error:  # noqa: BLE001 - the cut headline still tells most of it
        logger.info("No page title for a cut headline: %s", type(error).__name__)
        return story
    for title in titles:
        title = _without_site(plain(title, 200), f"{urlsplit(story.url).hostname} {story.source}")
        if not is_cut(title) and _letters(story.title) in _letters(title):
            return replace(story, title=title)
    return story


def whole_first(stories: list[Story]) -> list[Story]:
    """The stories with cut headlines made whole from their pages. Ones that stay cut go last."""
    cut = [number for number, story in enumerate(stories) if is_cut(story.title)]
    if not cut:
        return stories
    stories = list(stories)
    with ThreadPoolExecutor(max_workers=len(cut), thread_name_prefix="topic-title") as pool:
        for number, story in zip(cut, pool.map(_whole, [stories[number] for number in cut]), strict=True):
            stories[number] = story
    return sorted(stories, key=lambda story: is_cut(story.title))
