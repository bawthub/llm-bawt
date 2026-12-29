"""YouTube without a key: finding videos, and reading what is said in one (TASK-4683).

yt-dlp reads the same pages a browser would. Nothing is downloaded but text.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, quote, urlsplit

from .base import SearchClient, SearchError, SearchProvider, SearchResult
from .recency import WINDOWS
from .sources import Filters

if TYPE_CHECKING:
    from ..integrations.web_fetch.public_page import PublicPage

logger = logging.getLogger(__name__)

_HOSTS = frozenset({"youtube.com", "youtu.be", "youtube-nocookie.com"})
_VIDEO_ID = re.compile(r"[\w-]{11}")
#: YouTube's own search filters: videos only, by window letter, plain and most viewed first.
#: It has no working "newest" order, so the caller sorts by date.
_FILTERS = {None: "EgIQAQ%3D%3D", "d": "EgQIAhAB", "w": "EgQIAxAB", "m": "EgQIBBAB", "y": "EgQIBRAB"}
_MOST_VIEWED = {None: "CAMSAhAB", "d": "CAMSBAgCEAE%3D", "w": "CAMSBAgDEAE%3D", "m": "CAMSBAgEEAE%3D",
                "y": "CAMSBAgFEAE%3D"}
PARAGRAPH_CHARS = 300


def is_youtube_available() -> bool:
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        return False
    return True


def video_id(url: str) -> str | None:
    """The video a YouTube address shows, or None for any other address."""
    try:
        parts = urlsplit(url.strip())
        host = re.sub(r"^(?:www|m|music)\.", "", (parts.hostname or "").lower())
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or host not in _HOSTS:
        return None
    path = parts.path.strip("/").split("/")
    if host == "youtu.be":
        found = path[0]
    elif path[0] == "watch":
        found = (parse_qs(parts.query).get("v") or [""])[0]
    elif path[0] in ("shorts", "live", "embed") and len(path) > 1:
        found = path[1]
    else:
        return None
    return found if _VIDEO_ID.fullmatch(found) else None


class YouTubeSearchClient(SearchClient):
    PROVIDER = SearchProvider.YOUTUBE

    def find(self, query: str, *, max_results: int | None = None, time_range: str | None = None,
             filters: Filters = Filters()) -> list[SearchResult]:
        wanted = max_results or self.max_results
        # What the caller sorts or drops by views needs more to choose from.
        fetch = 50 if filters.min_popularity else max(wanted, 20) if filters.sort in ("newest", "popular") else wanted
        words = quote(query, safe="")
        if filters.within:
            url = f"{channel_url(filters.within)}/search?query={words}"
        else:
            by_window = _MOST_VIEWED if filters.sort == "popular" else _FILTERS
            url = f"https://www.youtube.com/results?search_query={words}&sp={by_window[time_range]}"
        try:
            with _reader(extract_flat="in_playlist", playlistend=fetch,
                         extractor_args={"youtubetab": {"approximate_date": ["1"]}}) as youtube:
                listed = youtube.extract_info(url, download=False) or {}
        except Exception as error:  # noqa: BLE001 - yt-dlp raises many kinds, with addresses in them
            logger.warning("YouTube search failed (%s)", type(error).__name__)
            if filters.within and "404" in str(error):
                raise SearchError(self.PROVIDER, f"There is no YouTube channel {filters.within[:60]!r}. "
                                                 "Use its @handle.", 404) from None
            raise SearchError(self.PROVIDER, f"YouTube search failed ({type(error).__name__}).") from None
        results = [self._result(video, None if filters.within else time_range)
                   for video in listed.get("entries") or [] if video and video.get("ie_key") == "Youtube"]
        if filters.min_popularity:
            results = [result for result in results if (result.popularity or 0) >= filters.min_popularity]
        return results

    def _result(self, video: dict[str, Any], checked: str | None) -> SearchResult:
        """``checked``: the window YouTube itself already kept to."""
        published = datetime.fromtimestamp(video["timestamp"], UTC) if video.get("timestamp") else None
        if checked and published and published < datetime.now(UTC) - WINDOWS[checked][1] + timedelta(minutes=5):
            published = None  # "1 week ago" is a rounded guess; YouTube knows the video is newer
        name, handle = video.get("channel") or video.get("uploader"), video.get("uploader_id")
        return SearchResult(
            title=video.get("title") or "", url=f"https://www.youtube.com/watch?v={video['id']}",
            snippet=" ".join((video.get("description") or "").split()), source=self.PROVIDER,
            published=published, popularity=video.get("view_count"),
            author=f"{name} ({handle})" if name and handle else name or handle)


def channel_url(said: str) -> str:
    """``@veritasium``, ``Veritasium`` or a channel's address as its address."""
    said = said.strip()
    if found := re.search(r"youtube\.com/(@[\w.-]+|channel/UC[\w-]+|c/[\w.-]+|user/[\w.-]+)", said):
        return f"https://www.youtube.com/{found[1]}"
    if re.fullmatch(r"UC[\w-]{22}", said):
        return f"https://www.youtube.com/channel/{said}"
    return f"https://www.youtube.com/@{quote(re.sub(r'\s+', '', said).removeprefix('@'), safe='')}"


def read_video(video: str) -> PublicPage:
    """What is said in a video. Without captions, its description, and a note that says so.

    Raises :class:`WebFetchError`, whose message is for the bot.
    """
    from ..integrations.web_fetch.client import WebFetchError
    from ..integrations.web_fetch.public_page import PublicPage

    url = f"https://www.youtube.com/watch?v={video}"
    try:
        with _reader(noplaylist=True, ignore_no_formats_error=True) as youtube:
            # yt-dlp addresses every translation of every dub in seven formats, a second of work for one video.
            # Only json3 is read; without this, eight videos at once outlast deep search's limit.
            youtube.get_info_extractor("Youtube")._SUBTITLE_FORMATS = ("json3",)
            about = youtube.extract_info(url, download=False) or {}
            said = _transcript(youtube, about)
    except Exception as error:  # noqa: BLE001 - as above
        logger.warning("YouTube video not read (%s)", type(error).__name__)
        raise WebFetchError("YouTube didn't open that video: it may be private, removed, or blocked for now.") from None
    # The exact time when YouTube gives it: a bare day would make this morning's video look a day old.
    day = about.get("upload_date") or ""
    published = f"{day[:4]}-{day[4:6]}-{day[6:]}" if len(day) == 8 else ""
    if about.get("timestamp"):
        published = datetime.fromtimestamp(about["timestamp"], UTC).isoformat(timespec="minutes")
    notes = [f"Channel: {about['channel']}"] if about.get("channel") else []
    if not said:
        notes.append("Note: this video has no transcript, so this is only its description.")
    return PublicPage(url, said or about.get("description") or "", about.get("title") or "",
                      published, tuple(notes), transcript=bool(said))


def _transcript(youtube: Any, about: dict[str, Any]) -> str:
    """The captions as paragraphs, or empty when there are none that can be read."""
    for formats in _captions(about):
        address = next((one.get("url") for one in formats if one.get("ext") == "json3"), None)
        if not address:
            continue
        try:
            events = json.loads(youtube.urlopen(address).read()).get("events") or []
        except Exception as error:  # noqa: BLE001 - the next captions, or the description, still answer
            logger.info("YouTube captions not read (%s)", type(error).__name__)
            continue
        if text := _paragraphs("".join(part.get("utf8", "") for event in events for part in
                                       [*(event.get("segs") or []), {"utf8": " "}])):
            return text
    return ""


def _captions(about: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """Up to two sets worth trying: written ones before automatic ones, English or the spoken language."""
    written = {name: found for name, found in (about.get("subtitles") or {}).items() if name != "live_chat"}
    automatic = about.get("automatic_captions") or {}
    # A dubbed video has an "-orig" for every dub, so its own language picks the one really spoken.
    spoken = (about.get("language") or "").split("-")[0]
    dubbed = sum(name.endswith("-orig") for name in automatic) > 1
    names = [(written, lambda name: name.split("-")[0] == "en"),
             (automatic, lambda name: name.endswith("-orig") and (not dubbed or name.split("-")[0] == spoken)),
             (automatic, lambda name: name == "en"), (written, lambda name: True)]
    return [found for group, fits in names for name, found in group.items() if fits(name)][:2]


def _paragraphs(text: str) -> str:
    lines: list[str] = [""]
    for word in text.split():
        if len(lines[-1]) >= PARAGRAPH_CHARS and (lines[-1][-1] in ".?!" or len(lines[-1]) >= PARAGRAPH_CHARS * 1.5):
            lines.append("")
        lines[-1] = f"{lines[-1]} {word}".strip()
    return "\n".join(lines).strip()


class _Quiet:
    """yt-dlp prints addresses and advice; failures are raised anyway."""

    def debug(self, _message: str) -> None: ...

    info = warning = error = debug


def _reader(**options: Any) -> Any:
    from yt_dlp import YoutubeDL

    return YoutubeDL({"quiet": True, "no_warnings": True, "logger": _Quiet(), "cachedir": False,
                      "skip_download": True, "socket_timeout": 8, "retries": 0, "extractor_retries": 0, **options})
