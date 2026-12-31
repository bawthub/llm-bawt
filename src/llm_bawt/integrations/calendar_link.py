"""Read-only calendar through one private iCal link (TASK-4980).

The link is the secret: whoever has it can read the calendar. It comes only
from the encrypted ``integration_connection:calendar`` record and never appears
in an error, a log line or a tool result. The calendar is fetched when somebody
asks and no events are kept.

Event text is written by whoever sent the invitation, so results are untrusted
content (see agent_bridge.content_provenance).
"""
from __future__ import annotations

import html
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from urllib.parse import unquote, urlsplit
from zoneinfo import ZoneInfo

import httpx

from llm_bawt.integrations.connections import IntegrationStore
from llm_bawt.integrations.web_fetch.client import WebFetchError
from llm_bawt.integrations.web_fetch.public_page import own_public_address
from llm_bawt.providers.base import STATUS_CONNECTED, ConnectionRecord
from llm_bawt.user_time_zone import installation_time_zone, known_zone
from llm_bawt.utils.public_http import (
    UNCOMPRESSED, Deadline, PrivateDestination, PublicIPv4Backend, public_transport, refuse_compressed,
)

logger = logging.getLogger(__name__)

INTEGRATION_ID = "calendar"
MAX_BYTES = 20 * 1024 * 1024
TOTAL_SECONDS = 25.0
READ_SECONDS = 15.0
MAX_REDIRECTS = 5
MAX_DAYS = 31
MAX_EVENTS = 100
NOTES_CHARS = 500
#: Saved on the record, so its page says "Link not working" until a read succeeds.
LINK_ERROR = "link_error"


class CalendarError(Exception):
    """A bounded public code; never the link or what its server answered."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


#: Codes that mean the link itself is wrong, not that its server is having a bad day.
LINK_IS_BAD = frozenset({"calendar_link_refused", "not_a_calendar"})

_ERROR_WORDS = {
    "not_connected": "No calendar is connected yet.",
    "invalid_calendar_link": "That isn't a calendar link. It should start with https:// and usually ends in .ics.",
    "calendar_link_refused": "That link didn't open a calendar. Copy the whole link again and paste it here.",
    "not_a_calendar": ("That link opens a page, not a calendar. In Google Calendar, copy the one under "
                       "\"Secret address in iCal format\"."),
    "calendar_private_address": "That link isn't on the public internet, so BawtHub won't open it.",
    "network_unchecked": ("BawtHub couldn't check this network's own address, so it didn't open the calendar. "
                          "Try again in a minute."),
    "calendar_unreachable": "The calendar's server didn't answer. Try again in a few minutes.",
    "calendar_too_large": "That calendar is too big to read.",
    "unavailable": "The saved calendar link can't be read right now.",
}
_STOPPED_WORKING = ("This link doesn't work any more. If it was reset in Google Calendar, copy the new secret "
                    "address and paste it above.")


def describe_error(code: str, *, saved: bool = False) -> str:
    """``saved``: about the link already in use, rather than one just pasted."""
    if saved and code in LINK_IS_BAD:
        return _STOPPED_WORKING
    return _ERROR_WORDS.get(code, "The calendar couldn't be read.")


# ── Fetching ────────────────────────────────────────────────────────────

def _https(link: str) -> str:
    """The link as an https address. Calendar apps also write it ``webcal://``."""
    link = link.strip()
    if link[:9].lower() == "webcal://":
        link = "https://" + link[9:]
    try:
        parts = urlsplit(link)
        valid = parts.scheme.lower() == "https" and bool(parts.hostname) and not parts.username and not parts.password
        httpx.URL(link)
    except (ValueError, httpx.InvalidURL):
        valid = False
    if not valid:
        raise CalendarError("invalid_calendar_link")
    return link


def _transport() -> httpx.BaseTransport:
    """Public addresses only, and not the home's own: routers often answer on it from inside."""
    deadline = Deadline(TOTAL_SECONDS)
    try:
        own = own_public_address(deadline)
    except WebFetchError:
        raise CalendarError("network_unchecked") from None
    return public_transport(PublicIPv4Backend(deadline, frozenset({own})))


def fetch(link: str) -> str:
    """The iCal text behind ``link``.

    Sent through the transport, not an ``httpx.Client``: a client logs every
    address it opens, and this address is the secret.
    """
    url = httpx.URL(_https(link))
    timeout = httpx.Timeout(READ_SECONDS).as_dict()
    try:
        with _transport() as transport:
            for _hop in range(MAX_REDIRECTS + 1):
                request = httpx.Request("GET", url, headers={**UNCOMPRESSED, "User-Agent": "BawtHub"},
                                        extensions={"timeout": timeout})
                response = transport.handle_request(request)
                response.request = request
                try:
                    if not response.has_redirect_location:
                        return _calendar_text(response)
                    url = httpx.URL(_https(str(url.join(response.headers["location"]))))
                finally:
                    response.close()
    except PrivateDestination:
        raise CalendarError("calendar_private_address") from None
    except httpx.InvalidURL:
        raise CalendarError("invalid_calendar_link") from None
    except (httpx.HTTPError, ValueError, OSError):
        raise CalendarError("calendar_unreachable") from None
    raise CalendarError("calendar_link_refused")  # redirects without end


def _calendar_text(response: httpx.Response) -> str:
    if response.status_code in (400, 401, 403, 404, 410):
        raise CalendarError("calendar_link_refused")
    if response.status_code != 200:
        raise CalendarError("calendar_unreachable")
    refuse_compressed(response)
    data = bytearray()
    for chunk in response.iter_raw():
        data += chunk
        if len(data) > MAX_BYTES:
            raise CalendarError("calendar_too_large")
    text = data.decode("utf-8-sig", errors="replace")
    if not text.lstrip()[:15].upper().startswith("BEGIN:VCALENDAR"):
        raise CalendarError("not_a_calendar")
    return text


# ── Keeping the link out of what is read ────────────────────────────────

_REMOVED = "[calendar link removed]"
_SECRET_CHARS = 16


def _plain(text: str) -> str:
    """``text`` without web escapes. A link inside another link is escaped twice."""
    for _ in range(3):
        text = unquote(html.unescape(text))
    return text.casefold()


def without_link(link: str) -> Callable[[str], str]:
    """Removes every word holding ``link``, or a long part of it on its own, from a text.

    A calendar can name its own address, and what is read goes to bots and to
    the connection's name. Use it before shortening: a cut link no longer matches.
    """
    pasted = _https(link).partition("#")[0]  # what follows a # is never sent
    sent = str(httpx.URL(pasted))  # e.g. without :443
    after_host = sent.partition("://")[2].partition("/")[2]
    pieces = [after_host, *(piece.removesuffix(".ics") for piece in re.split(r"[/?&=]", after_host))]
    # The address of the calendar's owner is part of Google's link, and belongs in events.
    secrets = {_plain(piece) for piece in pieces if len(piece) >= _SECRET_CHARS and "@" not in _plain(piece)}
    secrets |= {_plain(url.partition("://")[2]) for url in (pasted, sent)}

    def clean(text: str) -> str:
        return re.sub(r"\S{8,}", lambda word: _REMOVED if any(s in _plain(word.group()) for s in secrets)
                      else word.group(), text)

    return clean


# ── Reading events ──────────────────────────────────────────────────────

_FOLD = re.compile(r"\r?\n[ \t]")
_EVENT = re.compile(r"^BEGIN:VEVENT\s*?\n.*?^END:VEVENT[^\n]*(?:\n|\Z)", re.MULTILINE | re.DOTALL)
_REPEATS = re.compile(r"^(?:RRULE|RDATE|RECURRENCE-ID)[;:]", re.MULTILINE)
_START = re.compile(r"^DTSTART[^:\n]*:(\d{8})", re.MULTILINE)
_END = re.compile(r"^DTEND[^:\n]*:(\d{8})", re.MULTILINE)
_DURATION = re.compile(r"^DURATION[;:]", re.MULTILINE)
#: Repeats many times a day. No real appointment does, and expanding one could take minutes.
_FLOOD = re.compile(r"^(?:RRULE)[^\n]*(?:FREQ=(?:SECONDLY|MINUTELY|HOURLY)|BY(?:SECOND|MINUTE|HOUR)=\d+,)",
                    re.MULTILINE | re.IGNORECASE)
_NAME = re.compile(r"^X-WR-CALNAME[^:\n]*:([^\r\n]*)", re.MULTILINE)
_ZONE = re.compile(r"^X-WR-TIMEZONE[^:\n]*:([^\r\n]*)", re.MULTILINE)


@dataclass(frozen=True)
class Agenda:
    calendar: str
    zone: str
    first: date
    days: int
    events: list[dict]
    #: Events left out because they repeat many times a day.
    skipped: int = 0


def _worth_parsing(event: str, low: str, high: str) -> bool:
    """False only for a one-time event that is clearly outside ``low``..``high`` (YYYYMMDD).

    Parsing costs most of the time, and a calendar keeps years of old events.
    """
    if _REPEATS.search(event) or _DURATION.search(event) or not (start := _START.search(event)):
        return True
    end = _END.search(event)
    return start.group(1) <= high and (end or start).group(1) >= low


def _name(text: str, clean: Callable[[str], str]) -> str:
    found = _NAME.search(text)
    return clean(re.sub(r"\\(.)", r"\1", found.group(1))).strip()[:100] if found else ""


def _clock(when: datetime) -> str:
    return f"{when.hour % 12 or 12}:{when:%M %p}"


def _day(when: date) -> str:
    return f"{when:%A, %B} {when.day}"


def _event(component, zone: ZoneInfo, clean: Callable[[str], str]) -> dict:
    start, end = component.start, component.end
    out: dict = {"title": clean(str(component.get("SUMMARY") or "")).strip()[:300] or "(no title)"}
    if isinstance(start, datetime):
        # A time without a zone means "on the wall clock wherever you are".
        start, end = (t.astimezone(zone) if t.tzinfo else t.replace(tzinfo=zone) for t in (start, end))
        until = _clock(end) if end.date() == start.date() else f"{_day(end)}, {_clock(end)}"
        out |= {"when": f"{_day(start)}, {_clock(start)}" + (f" to {until}" if end > start else ""),
                "start": start.isoformat(), "end": end.isoformat(), "all_day": False}
    else:
        last = max(start, end - timedelta(days=1))  # an all-day event ends on the day after it
        out |= {"when": "All day " + _day(start) + (f" to {_day(last)}" if last > start else ""),
                "start": start.isoformat(), "end": last.isoformat(), "all_day": True}
    for key, name, limit in (("location", "LOCATION", 300), ("notes", "DESCRIPTION", NOTES_CHARS)):
        if value := clean(str(component.get(name) or "")).strip():
            out[key] = value if len(value) <= limit else value[:limit].rstrip() + "…"
    if str(component.get("STATUS") or "").upper() == "TENTATIVE":
        out["tentative"] = True
    return out


def agenda(text: str, first: date | None, days: int, zone_name: str | None, *, link: str) -> Agenda:
    """The events on ``days`` days from ``first`` (today when None), in ``zone_name`` or the calendar's own zone.

    ``link`` is where ``text`` came from; it is removed from everything returned.
    """
    import icalendar
    import recurring_ical_events

    clean = without_link(link)
    text = _FOLD.sub("", text)
    own = _ZONE.search(text)
    zone_name = known_zone(zone_name) or known_zone(own.group(1) if own else None) or installation_time_zone() or "UTC"
    zone = ZoneInfo(zone_name)
    first = first or datetime.now(zone).date()
    after = first + timedelta(days=days)
    # Two days of slack: the text's dates may be in any time zone.
    low, high = (f"{d:%Y%m%d}" for d in (first - timedelta(days=2), after + timedelta(days=2)))
    skipped = 0

    def keep(match: re.Match) -> str:
        nonlocal skipped
        if _FLOOD.search(match.group()):
            skipped += 1
            return ""
        return match.group() if _worth_parsing(match.group(), low, high) else ""

    name = _name(text, clean)
    try:
        calendar = icalendar.Calendar.from_ical(_EVENT.sub(keep, text))
        found = recurring_ical_events.of(calendar, skip_bad_series=True).between(
            datetime.combine(first, time(), zone), datetime.combine(after, time(), zone))
        events = [_event(c, zone, clean) for c in found if str(c.get("STATUS") or "").upper() != "CANCELLED"]
    except Exception as exc:  # noqa: BLE001 - the parsers raise many types; none may carry event text out
        logger.warning("The connected calendar could not be parsed (%s)", type(exc).__name__)
        raise CalendarError("not_a_calendar") from None
    events.sort(key=lambda e: (e["start"][:10], not e["all_day"], e["start"], e["title"]))
    return Agenda(name, zone_name, first, days, events, skipped)


# ── The saved link ──────────────────────────────────────────────────────

def _remember(store: IntegrationStore, link: str, code: str | None) -> None:
    """Note whether the saved ``link`` still works. Never raises: the answer matters more."""
    try:
        snapshot = store.snapshot(INTEGRATION_ID)
        record = snapshot.record
        if record is None or record.secret.get("link") != link or record.meta.get(LINK_ERROR) == code:
            return  # removed or replaced meanwhile, or nothing new
        record.meta = {k: v for k, v in record.meta.items() if k != LINK_ERROR} | ({LINK_ERROR: code} if code else {})
        store.replace(INTEGRATION_ID, snapshot, record)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not save the calendar link's state (%s)", type(exc).__name__)


def read(config, *, first: date | None = None, days: int = 1, zone: str | None = None,
         store: IntegrationStore | None = None) -> Agenda:
    """Events from the connected calendar, or :class:`CalendarError`."""
    store = store if store is not None else IntegrationStore(config)
    if not store.available:
        raise CalendarError("unavailable")
    record = store.snapshot(INTEGRATION_ID).record
    if record is None or record.status != STATUS_CONNECTED:
        raise CalendarError("not_connected")
    link = record.secret.get("link")
    if not link:
        raise CalendarError("unavailable")
    try:
        found = agenda(fetch(link), first, days, zone, link=link)
    except CalendarError as exc:
        if exc.code in LINK_IS_BAD:
            _remember(store, link, exc.code)
        raise
    _remember(store, link, None)
    return found


def check_record(record: ConnectionRecord) -> None:
    """Open the calendar before its link is saved, and name the connection after it."""
    found = agenda(fetch(record.secret["link"]), None, 1, None, link=record.secret["link"])
    record.account = found.calendar or None


def check(config, *, store: IntegrationStore | None = None) -> dict:
    """The Test button's answer."""
    found = read(config, store=store)
    timed = [datetime.fromisoformat(e["start"]) for e in found.events if not e["all_day"]]
    coming = min((t for t in timed if t > datetime.now(t.tzinfo)), default=None)
    count = len(found.events)
    message = f"Working: {count or 'no'} event{'' if count == 1 else 's'} today."
    return {"ok": True, "message": message + (f" The next one is at {_clock(coming)}." if coming else "")}
