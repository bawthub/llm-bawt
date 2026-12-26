"""What a report can be about, and the public feeds the ready-made topics use. No key, account or sign-in."""
from __future__ import annotations

import html
import logging
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit
from xml.etree import ElementTree
from xml.parsers import expat

import httpx

logger = logging.getLogger(__name__)

TIMEOUT_S = 15.0
MAX_BYTES = 4_000_000
MAX_STORIES = 40
USER_AGENT = "BawtHub/1.0 (+https://bawthub.com; topic report)"
_ATOM = "{http://www.w3.org/2005/Atom}"


@dataclass(frozen=True)
class Source:
    name: str
    url: str


@dataclass(frozen=True)
class Topic:
    id: str
    label: str
    #: The topic in a sentence: "your first space report", "nothing new in world news".
    noun: str
    #: Empty for a topic someone typed: ``news.collect`` finds its stories.
    sources: tuple[Source, ...] = ()

    @property
    def news(self) -> str:
        return self.noun if self.noun.casefold().endswith("news") else f"{self.noun} news"


@dataclass(frozen=True)
class Story:
    source: str
    title: str
    summary: str
    url: str
    published: datetime | None


TOPICS: dict[str, Topic] = {topic.id: topic for topic in (
    Topic("space", "Space", "space", (
        Source("NASA", "https://www.nasa.gov/news-release/feed/"),
        Source("NASASpaceFlight", "https://www.nasaspaceflight.com/feed/"),
        Source("SpacePolicyOnline", "https://spacepolicyonline.com/feed/"),
        Source("European Spaceflight", "https://europeanspaceflight.com/feed/"),
    )),
    Topic("tech", "Tech", "tech", (
        Source("Ars Technica", "https://feeds.arstechnica.com/arstechnica/index"),
        Source("The Verge", "https://www.theverge.com/rss/index.xml"),
        Source("TechCrunch", "https://techcrunch.com/feed/"),
        Source("BBC", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
    )),
    Topic("sports", "Sports", "sports", (
        Source("ESPN", "https://www.espn.com/espn/rss/news"),
        Source("BBC Sport", "https://feeds.bbci.co.uk/sport/rss.xml"),
        Source("The Guardian", "https://www.theguardian.com/sport/rss"),
        Source("Sky Sports", "https://www.skysports.com/rss/12040"),
    )),
    Topic("world", "World news", "world news", (
        Source("BBC", "https://feeds.bbci.co.uk/news/world/rss.xml"),
        Source("NPR", "https://feeds.npr.org/1004/rss.xml"),
        Source("Deutsche Welle", "https://rss.dw.com/xml/rss-en-world"),
        Source("The Guardian", "https://www.theguardian.com/world/rss"),
    )),
)}


MAX_TOPIC = 60
_KIND = r"(?:news|headlines|stories|updates)"
#: Names that only look like a topic with an aside.
_NAMES = {"usa today", "good news", "hacker news", *(f"{name} news" for name in ("abc", "bbc", "cbs", "fox", "nbc", "sky"))}
#: "Psychology Today" is a name; "AI news Today" isn't.
_TODAY = r"(?:(?-i:today)|(?:(?<=news )|(?<=headlines )|(?<=stories )|(?<=updates ))today)"
_ASIDES = (
    re.compile(rf"[\s,]*\b(?:{_TODAY}|(?:in|from|over|during|within|for)\s+(?:the\s+)?(?:past|last)\s+(?:\w+\s+)?"
               r"(?:hours?|days?|weeks?))[.!?]*$", re.IGNORECASE),
    re.compile(rf"^(?:(?:all|any|the|latest|recent|breaking|today['’]s)\s+)*{_KIND}\s+(?:about|on|in|from|for)\s+(?=\w)",
               re.IGNORECASE),
    re.compile(rf"^(?:(?:the|latest|recent|breaking|today['’]s)\s+)+(?=.*\b{_KIND}$)", re.IGNORECASE),
    re.compile(rf"(?<=\w)\s+{_KIND}$", re.IGNORECASE),
)


def resolve(value: str) -> Topic:
    """The topic a stored or typed ``value`` means: a ready-made one, or itself."""
    label = " ".join(value.split())
    for topic in TOPICS.values():
        if label.casefold() in (topic.id, topic.label.casefold()):
            return topic
    return Topic(label, label, label)


def typed(text: str) -> Topic:
    """What someone wants a report on. "AI news in the past 24 hours" is about AI.

    The id is empty when the text names nothing. A kept topic comes out as it went in.
    """
    label, before = _one_line(re.sub(r"[<>]", " ", text)), None
    while label != before:
        before = label
        for aside in _ASIDES:
            if resolve(label).sources or label.casefold() in _NAMES:
                break
            label = aside.sub("", label).strip(" .,;:!?\"“”")
    return resolve(label if re.search(r"[^\W_]", label) else "")


def _one_line(text: str) -> str:
    return " ".join(re.sub(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2066-\u2069]", " ", text).split())


def plain(value: str | None, limit: int) -> str:
    """Feed text as one line of words: no tags, entities or control characters."""
    text = _one_line(html.unescape(re.sub(r"<[^>]*>", " ", html.unescape(value or ""))))
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:.") + "…"


def _when(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        try:
            parsed = datetime.fromisoformat(value.strip())
        except ValueError:
            return None
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).astimezone(UTC)


def _web_link(value: str | None) -> str | None:
    link = (value or "").strip()
    try:
        parts = urlsplit(link)
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
        return None
    if re.search(r"\s|[\x00-\x1f<>\"\\]", link):
        return None
    return link.replace("(", "%28").replace(")", "%29")


def parse(source: Source, body: bytes) -> list[Story]:
    """The stories of one RSS or Atom feed, in the feed's own order.

    A document type declaration is refused: feeds don't need one, and it is
    how XML smuggles in entity bombs.
    """
    def refuse(*_: object) -> None:
        raise ValueError("the feed carries a document type declaration")

    guard = expat.ParserCreate()
    guard.StartDoctypeDeclHandler = refuse
    guard.Parse(body, True)
    root = ElementTree.fromstring(body)
    stories: list[Story] = []
    for item in [*root.iter("item"), *root.iter(f"{_ATOM}entry")][:MAX_STORIES]:
        if item.tag == "item":
            link, when = item.findtext("link"), item.findtext("pubDate")
            title, summary = item.findtext("title"), item.findtext("description")
        else:
            link = next((node.get("href") for node in item.findall(f"{_ATOM}link")
                         if node.get("rel", "alternate") == "alternate"), None)
            when = item.findtext(f"{_ATOM}published") or item.findtext(f"{_ATOM}updated")
            title, summary = item.findtext(f"{_ATOM}title"), item.findtext(f"{_ATOM}summary")
        url, title = _web_link(link), plain(title, 200)
        if url and title:
            stories.append(Story(source.name, title, plain(summary, 260), url, _when(when)))
    return stories


def fetch(source: Source) -> list[Story]:
    """One feed's stories. Raises when it doesn't answer with a readable feed."""
    with httpx.stream("GET", source.url, timeout=TIMEOUT_S, follow_redirects=True,
                      headers={"User-Agent": USER_AGENT}) as response:
        response.raise_for_status()
        body = bytearray()
        for chunk in response.iter_bytes():
            body += chunk
            if len(body) > MAX_BYTES:
                raise ValueError("the feed is too large")
    stories = parse(source, bytes(body))
    if not stories:
        raise ValueError("the feed has no stories")
    return stories


def collect(topic: Topic, fetch_one: Callable[[Source], list[Story]] = fetch,
            ) -> tuple[dict[str, list[Story]], list[str]]:
    """``(stories by source, names of the sources that didn't answer)``."""
    def attempt(source: Source) -> list[Story] | None:
        try:
            return fetch_one(source)
        except Exception as error:  # noqa: BLE001 - one feed down never stops the report
            logger.warning("Topic report source %s failed: %s", source.name, type(error).__name__)
            return None

    with ThreadPoolExecutor(max_workers=len(topic.sources), thread_name_prefix="topic-feed") as pool:
        answers = list(pool.map(attempt, topic.sources))
    found = {source.name: stories for source, stories in zip(topic.sources, answers, strict=True)
             if stories is not None}
    return found, [source.name for source in topic.sources if source.name not in found]
