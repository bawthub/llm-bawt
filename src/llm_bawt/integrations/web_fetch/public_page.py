"""Read a public web page without a browser, from public addresses only (TASK-4505).

The page reader a bot keeps while computer access is off. Crawl4AI drives a
browser inside the home network, where a page's own scripts could reach other
devices. This makes plain requests, runs nothing, and connects only to an
address that passed the check (``utils.public_http``), on every redirect. The
home's own public address is refused too: routers often answer on it from inside.
"""
from __future__ import annotations

import ipaddress
import re
import zlib
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urljoin

import httpx

from ...search.recency import read_date
from ...search.youtube_client import is_youtube_available, read_video, video_id
from ...utils.public_http import Deadline, PrivateDestination, PublicIPv4Backend, final_response, public_transport
from ..x_api import XApiError, post_id, read_post
from .client import DEFAULT_MAX_CONTENT_CHARS, WebFetchError, _bound_output

MAX_PAGE_BYTES = 5 * 1024 * 1024
#: For everything from the first name lookup; one connect or read may wait READ_SECONDS of it.
TOTAL_SECONDS = 30.0
READ_SECONDS = 10.0
#: An HTML page with less text than this was probably meant to be filled in by scripts.
SPARSE_CHARS = 200

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; BawtHub)",
    "Accept": "text/html,application/xhtml+xml,text/*;q=0.9,application/json;q=0.8",
    "Accept-Language": "en,*;q=0.5",
    "Accept-Encoding": "gzip",
}
_TEXT_TYPE = re.compile(r"text/|application/(?:[\w.-]+\+)?(?:json|xml)$")
_META_CHARSET = re.compile(rb"<meta[^>]{0,200}charset=[\"']?([\w-]{1,40})", re.IGNORECASE)


#: Each answers with the address a request came from; the second is asked only if the first fails.
_ADDRESS_SERVICES = ("https://1.1.1.1/cdn-cgi/trace", "https://checkip.amazonaws.com/")
_ADDRESS_LINE = re.compile(r"^(?:ip=)?(\d{1,3}(?:\.\d{1,3}){3})\s*$", re.MULTILINE)


def _client(deadline: Deadline, refused: frozenset[str] = frozenset()) -> httpx.Client:
    # trust_env off: a proxy would make the connection for us, unchecked.
    return httpx.Client(transport=public_transport(PublicIPv4Backend(deadline, refused)), headers=_HEADERS,
                        timeout=READ_SECONDS, trust_env=False)


def own_public_address(deadline: Deadline) -> str:
    """The public address this network's requests come from. Without it nothing is opened.

    Asked for every page, never remembered: a home's address changes when its
    line reconnects. A home with several lines gets only the one asked over.
    """
    for service in _ADDRESS_SERVICES:
        try:
            with _client(deadline) as http, final_response(http, service, max_redirects=0) as response:
                found = _ADDRESS_LINE.search(_body(response)[0].decode("ascii", "replace"))
            address = str(ipaddress.IPv4Address(found.group(1))) if found and response.status_code == 200 else None
        except (httpx.HTTPError, ValueError, WebFetchError):
            continue
        if address:
            return address
    raise WebFetchError("Not opened: this network's own public address couldn't be checked, so the page "
                        "might have been on the home network. Try again in a minute.")


@dataclass(frozen=True)
class PublicPage:
    url: str
    text: str
    title: str = ""
    #: The page's own publish date as it wrote it, or empty.
    published: str = ""
    notes: tuple[str, ...] = ()
    #: Whether ``text`` is what was said in a video.
    transcript: bool = False

    @property
    def sparse(self) -> bool:
        return len(self.text) < SPARSE_CHARS


#: Where pages say when they came out, most trusted first.
_DATE_NAMES = ("article:published_time", "og:published_time", "datepublished", "parsely-pub-date", "pubdate",
               "publishdate", "publish-date", "publish_date", "dc.date.issued", "date")
_LD_DATE = re.compile(r"\"datePublished\"\s*:\s*\"([^\"\\]{8,40})\"")


def read_public_page(url: str) -> str:
    """The page at ``url`` as text. Raises :class:`WebFetchError`, whose message is for the bot."""
    page = open_public_page(url)
    header = "\n".join([*([f"Title: {page.title}"] if page.title else []), f"URL: {page.url}",
                        *([f"Published: {page.published}"] if page.published else []), *page.notes])
    return _bound_output(f"{header}\n\n---\n\n", page.text, DEFAULT_MAX_CONTENT_CHARS)


def open_public_page(url: str) -> PublicPage:
    """The page at ``url`` in its parts, a YouTube video's transcript, or an X post from X's paid API.

    Raises :class:`WebFetchError`, whose message is for the bot.
    """
    url = (url or "").strip()
    if (video := video_id(url)) and is_youtube_available():
        return read_video(video)
    if post := post_id(url):  # X refuses to show the page itself to a reader
        from ...utils.config import config

        try:
            return read_post(config, post)
        except XApiError as exc:
            raise WebFetchError(str(exc)) from None
    if not url.lower().startswith(("http://", "https://")):
        raise WebFetchError(f"Invalid URL: {url}")
    deadline = Deadline(TOTAL_SECONDS)
    refused = frozenset({own_public_address(deadline)})
    try:
        with _client(deadline, refused) as http, final_response(http, url) as response:
            if response.status_code != 200:
                raise WebFetchError(f"{response.url.host} answered HTTP {response.status_code}, "
                                    "so the page could not be read.")
            kind = response.headers.get("content-type", "text/html").partition(";")[0].strip().lower()
            if not _TEXT_TYPE.match(kind) and kind != "application/xhtml+xml":
                raise WebFetchError(f"That address is a file ({kind}), not a page that can be read as text.")
            data, whole = _body(response)
            final_url, charset = str(response.url), response.charset_encoding
    except PrivateDestination as exc:
        raise WebFetchError(f"Not opened: {exc}. Only pages on the public internet can be read.") from exc
    except httpx.TooManyRedirects as exc:
        raise WebFetchError("The page redirects too many times.") from exc
    except httpx.TimeoutException as exc:
        raise WebFetchError("The site took too long to answer.") from exc
    except (httpx.HTTPError, httpx.InvalidURL, UnicodeError) as exc:
        raise WebFetchError(f"The page could not be opened ({type(exc).__name__}).") from exc

    text = _decode(data, charset)
    if "html" not in kind:
        return PublicPage(final_url, text)
    page = _PageText(final_url)
    page.feed(text)
    page.close()
    body = page.text()
    notes = [] if whole else ["Note: the page was too large to read to the end."]
    if len(body) < SPARSE_CHARS:
        notes.append("Note: almost no text was found. The site probably builds this page with "
                     "scripts, which this reader doesn't run.")
    return PublicPage(final_url, body, " ".join("".join(page.title).split()), _published(page.meta, text),
                      tuple(notes))


def _published(meta: dict[str, str], html: str) -> str:
    """The page's publish date, only when it reads as one: it goes in the header, above the page's text."""
    found = _LD_DATE.search(html)
    for value in (*(meta.get(name, "") for name in _DATE_NAMES), found.group(1) if found else ""):
        if len(value) <= 40 and read_date(value):
            return " ".join(value.split())
    return ""


def _body(response: httpx.Response) -> tuple[bytes, bool]:
    """Up to MAX_PAGE_BYTES, and whether that was all of it.

    Unpacked here, a bounded piece at a time: httpx would unpack a whole chunk
    first, and a few bytes can become enough to fill memory.
    """
    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if encoding not in ("", "identity", "gzip", "x-gzip"):
        raise WebFetchError(f"The site sent the page in a format that can't be unpacked ({encoding[:20]}).")
    unpack = zlib.decompressobj(wbits=31) if "gzip" in encoding else None
    data = bytearray()
    for chunk in response.iter_raw():
        try:
            data += unpack.decompress(chunk, MAX_PAGE_BYTES + 1 - len(data)) if unpack else chunk
        except zlib.error as exc:
            raise WebFetchError("The page arrived damaged and could not be unpacked.") from exc
        if len(data) > MAX_PAGE_BYTES:
            return bytes(data[:MAX_PAGE_BYTES]), False
    return bytes(data), True


def _decode(data: bytes, charset: str | None) -> str:
    if not charset and (found := _META_CHARSET.search(data[:4096])):
        charset = found.group(1).decode("ascii")
    try:
        return data.decode(charset or "utf-8", errors="replace")
    except LookupError:
        return data.decode("utf-8", errors="replace")


class _PageText(HTMLParser):
    """Visible text as light Markdown: headings, list items and links."""

    SKIP = frozenset({"script", "style", "noscript", "template", "svg", "iframe", "object", "select"})
    BLOCK = frozenset({
        "address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt", "figcaption", "figure",
        "footer", "form", "header", "hr", "li", "main", "nav", "ol", "p", "pre", "section", "table", "tr", "ul",
    })

    def __init__(self, base: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base = base
        self.title: list[str] = []
        self.meta: dict[str, str] = {}
        self._out: list[str] = []
        self._skipping: str | None = None
        self._depth = 0
        self._in_title = False
        self._link: tuple[str, int] | None = None

    def handle_starttag(self, tag, attrs):
        if self._skipping:
            self._depth += tag == self._skipping
        elif tag in self.SKIP:
            self._skipping, self._depth = tag, 1
        elif tag == "title":
            self._in_title = not self.title
        elif tag == "meta":
            said = dict(attrs)
            name = said.get("property") or said.get("name") or said.get("itemprop") or ""
            self.meta.setdefault(name.lower(), said.get("content") or "")
        elif tag == "a":
            self._end_link()
            self._link = (dict(attrs).get("href") or "", len(self._out))
        elif tag in ("td", "th"):
            self._out.append(" | ")
        elif re.fullmatch(r"h[1-6]", tag):
            self._out.append(f"\n\n{'#' * int(tag[1])} ")
        elif tag in self.BLOCK:
            self._out.append("\n- " if tag == "li" else "\n")

    def handle_startendtag(self, tag, attrs):
        if tag not in self.SKIP:  # <svg/> has no end tag to wait for
            self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if self._skipping:
            self._depth -= tag == self._skipping
            if not self._depth:
                self._skipping = None
        elif tag == "title":
            self._in_title = False
        elif tag == "a":
            self._end_link()
        elif tag in self.BLOCK or re.fullmatch(r"h[1-6]", tag):
            self._out.append("\n")

    def handle_data(self, data):
        if self._skipping:
            return
        (self.title if self._in_title else self._out).append(re.sub(r"\s+", " ", data))

    def _end_link(self) -> None:
        if self._link is None:
            return
        (href, start), self._link = self._link, None
        label = " ".join("".join(self._out[start:]).split())
        if not label or not href or href.startswith("#"):
            return
        try:
            target = urljoin(self.base, href)
        except ValueError:
            return
        if target.startswith(("http://", "https://")):
            self._out[start:] = [f"[{label}]({target})"]

    def text(self) -> str:
        self._end_link()
        lines = (" ".join(line.split()) for line in "".join(self._out).split("\n"))
        return re.sub(r"\n{3,}", "\n\n", "\n".join("" if line in ("-", "|") else line for line in lines)).strip()


__all__ = ["PublicPage", "open_public_page", "read_public_page"]
