"""The publishers' own feeds, kept for a while and shared by every search and report.

A slow feed never holds a caller past its own patience: it goes on being read, and the next
caller has it.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor, wait

from .sources import TOPICS, Source, Story, fetch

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
KNOWN = frozenset(source.name for source in FEEDS)
#: How long a feed is reused.
KEEP_S = 600.0

_pool = ThreadPoolExecutor(max_workers=12, thread_name_prefix="topic-feed")
_asked: dict[Source, tuple[float, Future[list[Story]]]] = {}
_lock = threading.Lock()


def _reading(source: Source) -> Future[list[Story]]:
    """The read of ``source`` that is under way or still fresh, or a new one."""
    with _lock:
        at, job = _asked.get(source, (0.0, None))
        if job is None or job.done() and (job.exception() is not None or time.monotonic() - at > KEEP_S):
            job = _pool.submit(fetch, source)
            _asked[source] = time.monotonic(), job
        return job


def read(sources: Iterable[Source] = FEEDS, *, patience: float) -> dict[Source, list[Story]]:
    """The stories of every feed that answered within ``patience`` seconds. The others are read on."""
    jobs = {source: _reading(source) for source in sources}
    wait(jobs.values(), timeout=patience)
    found = {}
    for source, job in jobs.items():
        if not job.done():
            logger.info("Feed %s is slow", source.url)
        elif error := job.exception():
            logger.warning("Feed %s failed: %s", source.url, type(error).__name__)
        else:
            found[source] = job.result()
    return found


def forget() -> None:
    """Read every feed again next time."""
    with _lock:
        _asked.clear()
