"""TASK-4980: a read-only calendar through one private iCal link."""
from __future__ import annotations

import asyncio
import logging
from datetime import date
from urllib.parse import quote

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.integrations import calendar_link
from llm_bawt.integrations.calendar_link import CalendarError, agenda, fetch
from llm_bawt.integrations.connections import IntegrationStore
from llm_bawt.mcp_server import calendar_tools
from llm_bawt.providers import crypto
from llm_bawt.service.routes import integrations as routes
from llm_bawt.service.routes.service_auth import require_service_token
from llm_bawt.utils import public_http
from tests.support.stores import settings_store

TOKEN = "private-fixture-token"
LINK = f"https://calendar.example/ical/{TOKEN}/basic.ics"
NEW_YORK = "America/New_York"
DAY = date(2026, 3, 10)  # a Tuesday, two days after US clocks changed

CALENDAR = r"""BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//Example//EN
X-WR-CALNAME:Alex\, home
X-WR-TIMEZONE:America/New_York
BEGIN:VEVENT
UID:standup
DTSTART;TZID=America/New_York:20260105T093000
DTEND;TZID=America/New_York:20260105T094500
RRULE:FREQ=DAILY
EXDATE;TZID=America/New_York:20260311T093000
SUMMARY:Standup
END:VEVENT
BEGIN:VEVENT
UID:standup
RECURRENCE-ID;TZID=America/New_York:20260312T093000
DTSTART;TZID=America/New_York:20260312T140000
DTEND;TZID=America/New_York:20260312T141500
SUMMARY:Standup (moved)
END:VEVENT
BEGIN:VEVENT
UID:dentist
DTSTART:20260310T190000Z
DTEND:20260310T200000Z
SUMMARY:Dentist with a very long name that the calendar folds onto the ne
 xt line
LOCATION:12 Main St\, Suite 4
DESCRIPTION:Bring the card
END:VEVENT
BEGIN:VEVENT
UID:trip
DTSTART;VALUE=DATE:20260309
DTEND;VALUE=DATE:20260312
SUMMARY:Trip
END:VEVENT
BEGIN:VEVENT
UID:floating
DTSTART:20260310T080000
DTEND:20260310T083000
SUMMARY:Pills
END:VEVENT
BEGIN:VEVENT
UID:called-off
DTSTART:20260310T150000Z
DTEND:20260310T160000Z
STATUS:CANCELLED
SUMMARY:Called off
END:VEVENT
BEGIN:VEVENT
UID:late
DTSTART:20260311T030000Z
DTEND:20260311T050000Z
SUMMARY:Late film
END:VEVENT
BEGIN:VEVENT
UID:old
DTSTART:20190310T150000Z
DTEND:20190310T160000Z
SUMMARY:Years ago
END:VEVENT
BEGIN:VEVENT
UID:flood
DTSTART:20200101T000000Z
RRULE:FREQ=SECONDLY
SUMMARY:Flood
END:VEVENT
END:VCALENDAR
"""


def _titles(first: date, days: int = 1, zone: str | None = NEW_YORK) -> list[str]:
    return [e["title"] for e in agenda(CALENDAR, first, days, zone, link=LINK).events]


# --- reading events --------------------------------------------------------------

def test_a_day_lists_all_day_events_first_then_by_time_in_the_users_zone():
    found = agenda(CALENDAR, DAY, 1, NEW_YORK, link=LINK)
    assert [(e["title"], e["when"]) for e in found.events] == [
        ("Trip", "All day Monday, March 9 to Wednesday, March 11"),
        ("Pills", "Tuesday, March 10, 8:00 AM to 8:30 AM"),
        ("Standup", "Tuesday, March 10, 9:30 AM to 9:45 AM"),
        ("Dentist with a very long name that the calendar folds onto the next line",
         "Tuesday, March 10, 3:00 PM to 4:00 PM"),
        ("Late film", "Tuesday, March 10, 11:00 PM to Wednesday, March 11, 1:00 AM"),
    ]
    assert found.events[3]["location"] == "12 Main St, Suite 4" and found.events[3]["notes"] == "Bring the card"
    assert (found.calendar, found.zone, found.skipped) == ("Alex, home", NEW_YORK, 1)


def test_a_cancelled_and_a_moved_repeat_are_followed():
    assert "Standup" not in _titles(date(2026, 3, 11))
    moved = agenda(CALENDAR, date(2026, 3, 12), 1, NEW_YORK, link=LINK).events
    assert [e["when"] for e in moved] == ["Thursday, March 12, 2:00 PM to 2:15 PM"]


def test_the_all_day_end_is_the_last_day_not_the_day_after():
    assert "Trip" in _titles(date(2026, 3, 11)) and "Trip" not in _titles(date(2026, 3, 12))


def test_another_zone_moves_an_event_to_its_own_day():
    assert "Late film" not in _titles(DAY, zone="Asia/Tokyo")
    assert "Late film" in _titles(date(2026, 3, 11), zone="Asia/Tokyo")


def test_without_a_user_zone_the_calendars_own_is_used():
    assert agenda(CALENDAR, DAY, 1, None, link=LINK).zone == NEW_YORK


def test_windows_line_endings_read_the_same():
    windows = agenda(CALENDAR.replace("\n", "\r\n"), DAY, 1, NEW_YORK, link=LINK)
    assert windows == agenda(CALENDAR, DAY, 1, NEW_YORK, link=LINK)


def test_a_broken_calendar_is_an_error_not_an_empty_day():
    with pytest.raises(CalendarError) as error:
        agenda("BEGIN:VCALENDAR\nBEGIN:VEVENT\nDTSTART:2026\n", DAY, 1, NEW_YORK, link=LINK)
    assert error.value.code == "not_a_calendar"


# --- fetching ---------------------------------------------------------------------

@pytest.fixture
def server(monkeypatch):
    """What the link answers; set ``status``, ``headers`` or ``body``."""
    class Server:
        status, headers, body, asked = 200, {}, CALENDAR.encode(), []

    state = Server()
    state.asked = []

    def answer(request: httpx.Request) -> httpx.Response:
        state.asked.append(str(request.url))
        return httpx.Response(state.status, headers=state.headers, stream=httpx.ByteStream(state.body))

    monkeypatch.setattr(calendar_link, "_transport", lambda: httpx.MockTransport(answer))
    return state


def test_webcal_opens_as_https(server):
    assert fetch(LINK.replace("https", "webcal")).startswith("BEGIN:VCALENDAR")
    assert server.asked == [LINK]


@pytest.mark.parametrize("link", ["http://calendar.example/a.ics", "calendar", "file:///etc/passwd",
                                  "https://user:pass@calendar.example/a.ics", "https://"])
def test_only_an_https_link_is_opened(server, link):
    with pytest.raises(CalendarError) as error:
        fetch(link)
    assert error.value.code == "invalid_calendar_link" and server.asked == []


@pytest.mark.parametrize(("status", "body", "code"), [
    (404, b"", "calendar_link_refused"),
    (403, b"", "calendar_link_refused"),
    (503, b"", "calendar_unreachable"),
    (200, b"<!doctype html><p>Sign in</p>", "not_a_calendar"),
])
def test_what_a_failed_link_means(server, status, body, code):
    server.status, server.body = status, body
    with pytest.raises(CalendarError) as error:
        fetch(LINK)
    assert error.value.code == code


def test_a_redirect_to_plain_http_or_in_circles_is_refused(server):
    server.status, server.headers = 302, {"Location": "http://calendar.example/a.ics"}
    with pytest.raises(CalendarError, match="invalid_calendar_link"):
        fetch(LINK)
    server.headers = {"Location": LINK}
    with pytest.raises(CalendarError, match="calendar_link_refused"):
        fetch(LINK)


def test_too_big_or_compressed_is_refused(server, monkeypatch):
    server.headers = {"Content-Encoding": "gzip"}
    with pytest.raises(CalendarError, match="calendar_unreachable"):
        fetch(LINK)
    server.headers = {}
    monkeypatch.setattr(calendar_link, "MAX_BYTES", 100)
    with pytest.raises(CalendarError, match="calendar_too_large"):
        fetch(LINK)


@pytest.mark.parametrize("address", ["192.168.1.1", "8.8.4.4"])
def test_a_link_into_the_home_network_is_not_opened(monkeypatch, address):
    """Its private addresses, and its own public one."""
    monkeypatch.setattr(calendar_link, "own_public_address", lambda _deadline: "8.8.4.4")
    monkeypatch.setattr(public_http, "_addresses", lambda _host: [address])
    with pytest.raises(CalendarError, match="calendar_private_address"):
        fetch(LINK)


def test_nothing_is_opened_while_the_networks_own_address_is_unknown(monkeypatch):
    def unknown(_deadline):
        raise calendar_link.WebFetchError("no answer")

    monkeypatch.setattr(calendar_link, "own_public_address", unknown)
    with pytest.raises(CalendarError, match="network_unchecked"):
        fetch(LINK)


# --- the link in the calendar's own text ------------------------------------------

@pytest.mark.parametrize("written", [
    LINK, LINK.replace("https", "webcal"), LINK.upper(), f"<{LINK}>,", TOKEN,
    "https://www.example.org/url?q=" + quote(LINK, safe=""),
    "https://www.example.org/url?q=" + quote(quote(LINK, safe=""), safe=""),
])
def test_the_link_is_removed_however_it_is_written(written):
    assert calendar_link.without_link(LINK)(f"See {written} today") == "See [calendar link removed] today"


@pytest.mark.parametrize("pasted", [
    "https://calendar.example/feed.ics?k=s3cret#agenda", "webcal://calendar.example/feed.ics?k=s3cret#agenda",
    "https://calendar.example:443/feed.ics?k=s3cret", "https://Calendar.Example/feed.ics?k=s3cret",
])
def test_a_short_secret_is_removed_as_the_address_that_was_asked_for(server, pasted):
    fetch(pasted)
    clean = calendar_link.without_link(pasted)
    for written in (server.asked[0].partition("#")[0], server.asked[0], pasted):
        assert "s3cret" not in clean(f"See {written} today")


def test_the_owners_address_and_other_links_stay():
    clean = calendar_link.without_link(f"https://calendar.example/ical/alex.example%40mail.example/{TOKEN}/basic.ics")
    text = "alex.example@mail.example https://meet.example/abc-defg-hij\nbasic.ics"
    assert clean(text) == text


# --- saving, testing and the tool ----------------------------------------------------

@pytest.fixture
def store(monkeypatch):
    fernet = Fernet(Fernet.generate_key())
    monkeypatch.setattr(crypto, "_get_fernet", lambda: fernet)
    made = object.__new__(IntegrationStore)
    made._store = settings_store()
    monkeypatch.setattr(calendar_link, "IntegrationStore", lambda _config: made)
    monkeypatch.setattr("llm_bawt.integrations.credential_integrations.IntegrationStore", lambda _config: made)
    return made


@pytest.fixture
def client(store, monkeypatch):
    class Service:
        config = None

    monkeypatch.setattr(routes, "get_service", lambda: Service)
    monkeypatch.setattr(routes, "sources_changed", lambda *_args: None)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[require_service_token] = lambda: None
    return TestClient(app)


def _save(client, link=LINK):
    return client.put("/v1/integrations/calendar/credentials", json={"values": {"link": link}})


def _meta(client) -> dict:
    return calendar_link.IntegrationStore(None).load("calendar").meta


def test_saving_opens_the_calendar_and_keeps_the_link_encrypted(client, store, server):
    response = _save(client)
    assert response.status_code == 200 and response.json()["connection"]["account"] == "Alex, home"
    assert TOKEN not in response.text
    assert TOKEN not in str(store.snapshot("calendar").raw)
    assert store.load("calendar").secret == {"link": LINK}


def test_a_link_that_does_not_open_leaves_the_working_one_alone(client, store, server):
    _save(client)
    before = store.snapshot("calendar").raw
    server.status = 404
    response = _save(client, LINK.replace("basic", "other"))
    assert response.status_code == 400 and response.json() == {
        "code": "calendar_link_refused",
        "error": "That link didn't open a calendar. Copy the whole link again and paste it here."}
    assert store.snapshot("calendar").raw == before


def test_the_test_button_reports_today(client, server):
    _save(client)
    message = client.post("/v1/integrations/calendar/test").json()["message"]
    assert message.startswith("Working: ") and "today." in message


def test_a_reset_link_is_remembered_until_it_works_again(client, server):
    _save(client)
    server.status = 404
    answer = client.post("/v1/integrations/calendar/test").json()
    assert answer["ok"] is False and answer["message"].startswith("This link doesn't work any more.")
    assert _meta(client) == {"link_error": "calendar_link_refused"}
    server.status = 503  # its server having a bad day says nothing about the link
    client.post("/v1/integrations/calendar/test")
    assert _meta(client) == {"link_error": "calendar_link_refused"}
    server.status = 200
    assert client.post("/v1/integrations/calendar/test").json()["ok"] is True
    assert _meta(client) == {}


def test_pasting_a_new_link_clears_the_warning(client, server):
    _save(client)
    server.status = 404
    client.post("/v1/integrations/calendar/test")
    server.status = 200
    assert _save(client, LINK.replace("basic", "new")).status_code == 200
    assert _meta(client) == {}


def _tool(monkeypatch, **args) -> dict:
    monkeypatch.setattr("llm_bawt.user_time_zone.user_time_zone", lambda *_args: NEW_YORK)
    return asyncio.run(calendar_tools.calendar_events(**args))


def test_the_tool_answers_with_events_marked_untrusted(client, server, monkeypatch):
    _save(client)
    out = _tool(monkeypatch, day="2026-03-10")
    assert out["ok"] and out["untrusted_content"] and out["total"] == 5
    assert out["from"] == "Tuesday 2026-03-10" and out["timezone"] == NEW_YORK and "skipped" in out
    assert TOKEN not in str(out)


def test_a_calendar_that_names_its_own_link_does_not_give_it_away(client, server, monkeypatch):
    long = "x" * (calendar_link.NOTES_CHARS - 50)  # the cut falls inside the link
    server.body = (CALENDAR.replace(r"Alex\, home", f"Alex {LINK}").replace("SUMMARY:Pills", f"SUMMARY:Pills {LINK}")
                   .replace(r"12 Main St\, Suite 4", LINK).replace("Bring the card", f"{long} {LINK}")).encode()
    saved = _save(client)
    assert saved.json()["connection"]["account"] == "Alex [calendar link removed]"
    out = _tool(monkeypatch, day="2026-03-10")
    assert out["total"] == 5 and str(out).count("[calendar link removed]") == 4
    assert "private-" not in saved.text + str(out)


def test_the_tool_never_calls_a_failure_an_empty_day(client, server, monkeypatch):
    assert _tool(monkeypatch)["code"] == "not_connected"
    assert _tool(monkeypatch, day="tomorrow-ish")["code"] == "invalid_day"
    _save(client)
    server.status = 404
    out = _tool(monkeypatch)
    assert out["ok"] is False and "events" not in out and "/settings/integrations/calendar" in out["error"]


def test_the_link_is_never_logged(client, server, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    _save(client)
    _tool(monkeypatch)
    for status in (404, 503):
        server.status = status
        _tool(monkeypatch)
        _save(client)
    server.status, server.body = 200, b"BEGIN:VCALENDAR\nBEGIN:VEVENT\nDTSTART:x\n"
    _tool(monkeypatch)
    assert caplog.records and TOKEN not in caplog.text
