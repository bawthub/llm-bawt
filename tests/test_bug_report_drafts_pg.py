"""TASK-4919: a bot drafts a bug report, and only the person's own Send lets it out."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from llm_bawt.bug_reports import drafts, service
from llm_bawt.bug_reports.clean import LIMITS, Cleaner
from llm_bawt.mcp_server import bug_report_tools as tool
from llm_bawt.service.jobs import bug_report_drafts as job
from llm_bawt.service.routes import bug_report_drafts as route
from llm_bawt.service.routes.service_auth import require_service_token
from llm_bawt.utils.db import get_shared_engine
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)

CLEAN = Cleaner(["sam", "Sam Rivers", "Will Stone", "Name"], ["test-helper", "Juno", "BawtHub"], "https://app.example.com")


@pytest.mark.parametrize("said, kept", [
    ("sam.r@example.org wrote", "[email] wrote"),
    ("Sam Rivers and Rivers asked Juno, then juno", "[name] and [name] asked [bot], then [bot]"),
    ("Will it break? Yes, it will", "[name] it break? Yes, it will"),
    ("open https://app.example.com/chat/x or git.example.com", "open https://[address]/chat/x or [address]"),
    ("notexample.com and example.com.au stay", "notexample.com and example.com.au stay"),
    ("at 10.0.0.12:8080, fe80::1c2b:3dff and 00:1a:2B:3c:4d:5e", "at [address]:8080, [address] and [address]"),
    ("nas.lan and printer.local. Done", "[address] and [address]. Done"),
    ("/home/sam/x and C:\\Users\\sam\\y", "/home/[name]/x and C:\\Users\\[name]\\y"),
    ("call +1 614 555 0100 or (614) 555-0100", "call [phone] or [phone]"),
    ("OPENAI_API_KEY=sk-abcdefgh12345678", "OPENAI_API_KEY=[redacted]"),
    ("Bearer abc.def", "[redacted]"),
    ("<script>x</script> and <img src=a> 3 < 4", "‹script>x‹/script> and ‹img src=a> 3 < 4"),
    ("0.1.229 at 12:30:45 on 2026-12-30, std::vector :: a.b BawtHub", "0.1.229 at 12:30:45 on 2026-12-30, std::vector :: a.b BawtHub"),
    ("hid\u200bden\u202e \r\nnext\x00", "hidden \nnext"),
])
def test_private_things_are_taken_out(said, kept):
    assert CLEAN.text(said) == kept
    assert CLEAN.text(kept) == kept  # or a cleaned report could never be sent


def test_a_text_is_cut_to_what_the_service_takes():
    cut = CLEAN.field("title", "😀" * 100)
    assert cut == "😀" * 60


# ---- on PostgreSQL ---------------------------------------------------------------


class Service:
    """The public service, by status and answer."""

    def __init__(self) -> None:
        self.answer: tuple | Exception = (201, {"ok": True})
        self.calls: list[tuple] = []

    def __call__(self, engine, method, path, body=None):
        self.calls.append((method, path, body))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def engine(private_app_pg, monkeypatch):  # noqa: F811
    engine = get_shared_engine(private_app_pg)
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE bug_report_drafts"))
    monkeypatch.setattr("llm_bawt.utils.config.Config", lambda: private_app_pg)
    monkeypatch.setattr(route, "get_service", lambda: SimpleNamespace(config=private_app_pg))
    return engine


@pytest.fixture
def out(monkeypatch):
    fake = Service()
    monkeypatch.setattr(service, "public", fake)
    return fake


@pytest.fixture
def heard(monkeypatch):
    """What sam's open windows are told: (state, new, the text that went)."""
    events = []

    def publish(bot_id, user_id, event):
        assert (bot_id, event["_type"], event["user_id"]) == (None, "bug_report_changed", user_id)
        if user_id == "sam":
            events.append((event["state"], event["new"], event["sent_body"]))

    monkeypatch.setattr("llm_bawt.redis_clients.publish_ui_event", publish)
    return events


@pytest.fixture
def client(engine):
    app = FastAPI()
    app.include_router(route.router)
    app.dependency_overrides[require_service_token] = lambda: None
    with TestClient(app, headers={"X-BawtHub-User": "sam"}) as client:
        yield client


def as_bot(monkeypatch, user="sam", bot="juno"):
    monkeypatch.setattr(tool, "signed_caller", lambda: SimpleNamespace(user_id=user, bot_id=bot))


def report(**said):
    return asyncio.run(tool.bug_report(**said))


BUG = {"title": "Replies are read twice", "happened": "On a call every reply was spoken two times in a row."}


def shown(row: dict, **edits) -> str:
    """The text the popup shows and sends."""
    return json.dumps({"format": 1, "receipt": row["receipt"], **{name: row[name] for name in LIMITS},
                       "version": "0.1.231", "platform": "linux-x64", "install": "docker", **edits}, indent=2, ensure_ascii=False)


@pytest.fixture
def draft(engine, out, client, heard, monkeypatch):
    as_bot(monkeypatch)
    made = report(**BUG)
    assert made["status"] == "drafted" and out.calls == []
    return client.get(f"/v1/bug-reports/{made['receipt']}").json()


def url(draft: dict, action: str = "") -> str:
    return f"/v1/bug-reports/{draft['receipt']}{action}"


def test_what_is_sent_is_exactly_what_was_shown(client, draft, out):
    body = shown(draft, happened="Só twice — ✓")
    assert client.post(url(draft, "/send"), json={"body": body}).json() == {"state": "sent"}
    assert out.calls == [("POST", "/v1/reports", body)]
    now = client.get(url(draft)).json()
    assert (now["state"], now["sent_body"], now["known_state"]) == ("sent", body, "received")
    assert client.post(url(draft, "/send"), json={"body": body}).json()["detail"]["code"] == "already_sent"
    assert client.post(url(draft, "/decline")).json()["detail"]["code"] == "already_sent"
    assert len(out.calls) == 1


def test_open_windows_follow_a_report(client, engine, draft, out, heard):
    assert heard == [("draft", True, None)]
    client.post(url(draft, "/decline"))
    out.answer = service.ServiceError("unreachable")
    body = shown(draft, title="Edited in one window")
    client.post(url(draft, "/send"), json={"body": body})
    assert heard[1:] == [("declined", False, None), ("unsure", False, body)]
    out.answer = (200, {"ok": True, "state": "received"})
    job.run_once(engine)
    job.run_once(engine)
    assert heard[3:] == [("sent", False, body)]


def test_something_private_typed_into_the_popup_never_leaves(client, draft, out):
    refused = client.post(url(draft, "/send"), json={"body": shown(draft, happened="Mail sam@example.org, password=hunter22")})
    assert refused.status_code == 409
    fields = refused.json()["detail"]["fields"]
    assert fields["happened"] == "Mail [email], password=[redacted]"
    assert out.calls == []
    assert client.post(url(draft, "/send"), json={"body": shown(draft, **fields)}).json() == {"state": "sent"}


def test_only_the_report_itself_can_be_sent(client, draft, out):
    good = shown(draft)
    for body in ("", "[]", "[" * 5000, good + " ", json.dumps(json.loads(good)), good.replace('"title"', '"title": "x",\n  "title"', 1),
                 shown(draft, note="x"), shown(draft, receipt="r_" + "0" * 22), shown(draft, format=True), shown(draft, format=2),
                 shown(draft, title=" "), shown(draft, title="x" * 121), shown(draft, platform="My Laptop"), shown(draft, asked=None)):
        assert client.post(url(draft, "/send"), json={"body": body}).status_code == 400, body[:80]
    assert out.calls == []


def test_only_its_own_person_reaches_a_report(client, draft, out):
    other = {"X-BawtHub-User": "alex"}
    assert client.get(url(draft), headers=other).status_code == 404
    assert client.post(url(draft, "/send"), json={"body": shown(draft)}, headers=other).status_code == 404
    assert client.post(url(draft, "/decline"), headers=other).status_code == 404
    assert client.get(url(draft), headers={"X-BawtHub-User": ""}).status_code == 403
    assert out.calls == []


def test_every_route_needs_the_service_bearer_and_no_bot_is_let_in():
    from llm_bawt.bot_admin_access import RULES

    assert [dep.dependency for dep in route.router.dependencies] == [require_service_token]
    assert not [rule for rule in RULES if "bug-reports" in str(rule)]


@pytest.mark.parametrize("answer, code", [
    ((429, {"error": "daily_limit"}), "daily_limit"), ((503, {"error": "closed"}), "closed"),
    ((400, {"error": "invalid_report", "field": "title", "problem": "markup"}), "invalid_report"),
    ((409, {"error": "receipt_taken"}), "receipt_taken"),  # another install's report, not this one
    (service.ServiceError("not_sent"), "unreachable")])
def test_a_refused_report_is_still_a_draft(client, draft, out, answer, code):
    out.answer = answer
    refused = client.post(url(draft, "/send"), json={"body": shown(draft)})
    assert (refused.status_code, refused.json()["detail"]["code"]) == (502, code)
    now = client.get(url(draft)).json()
    assert (now["state"], now["sent_body"]) == ("draft", None)


@pytest.mark.parametrize("answer", [
    service.ServiceError("unreachable"), (502, {}), (304, {}), (200, {}), (201, {"ok": "yes"}),  # a page on the way answered
    (503, {"error": "service_unavailable"}), (500, {"error": "closed"}), (400, {"error": {"code": 1}})])
def test_only_the_services_own_answer_settles_a_send(client, draft, out, answer):
    out.answer, body = answer, shown(draft)
    assert client.post(url(draft, "/send"), json={"body": body}).json() == {"state": "unsure"}
    assert client.get(url(draft)).json()["state"] == "unsure"  # still no answer
    assert client.post(url(draft, "/send"), json={"body": body}).json()["detail"]["code"] == "already_unsure"
    out.answer = (200, {"state": "received", "fixed_in": None})
    now = client.get(url(draft)).json()
    assert (now["state"], now["sent_body"]) == ("sent", body)


def test_until_it_is_known_whether_a_try_arrived_only_the_same_text_goes_again(client, draft, out):
    body, edited = shown(draft), shown(draft, title="Another title")
    not_here = (404, {"error": "not_found"})

    def send(text, answer):
        out.answer = answer
        return client.post(url(draft, "/send"), json={"body": text}).json()

    def look(answer):
        out.answer = answer
        row = client.get(url(draft)).json()
        return row["state"], row["sent_body"]

    assert send(body, service.ServiceError("unreachable")) == {"state": "unsure"}
    assert look(not_here) == ("draft", body)
    tries = len(out.calls)
    assert send(edited, (201, {"ok": True}))["detail"] == {"code": "already_tried", "body": body}
    assert len(out.calls) == tries
    # A refusal of the second try says nothing about the first.
    assert send(body, (429, {"error": "daily_limit"}))["detail"]["code"] == "daily_limit"
    assert look(not_here) == ("draft", body)
    # The first arrives late, and the second gets no answer either.
    assert send(body, service.ServiceError("unreachable")) == {"state": "unsure"}
    assert look((200, {"state": "received"})) == ("sent", body)


@pytest.mark.parametrize("declined", [False, True])
@pytest.mark.parametrize("by", ["opening it", "the daily check"])
def test_a_try_that_arrives_after_the_first_not_here_is_still_found(client, engine, draft, out, declined, by):
    body = shown(draft)
    out.answer = service.ServiceError("unreachable")
    assert client.post(url(draft, "/send"), json={"body": body}).json() == {"state": "unsure"}
    out.answer = (404, {"error": "not_found"})
    assert client.get(url(draft)).json()["state"] == "draft"
    if declined:
        client.post(url(draft, "/decline"))
    out.calls.clear()
    job.run_once(engine)
    assert out.calls == []  # asked at most once a day
    for out.answer in ((404, {"error": "not_found"}), (200, {"state": "received"})):
        if by == "opening it":
            client.get(url(draft))
        else:
            with engine.begin() as conn:
                conn.execute(text("UPDATE bug_report_drafts SET checked_at = now() - interval '25 hours'"))
            job.run_once(engine)
    assert len(out.calls) == 2
    with engine.connect() as conn:
        now = drafts.read(conn, draft["receipt"], "sam")
    assert (now["state"], now["sent_body"]) == ("sent", body)


def test_a_text_the_service_refuses_can_be_changed_after_an_unsure_try(client, draft, out):
    body = shown(draft)
    for out.answer in ((502, {}), (404, {"error": "not_found"}), (400, {"error": "invalid_report", "field": "title"})):
        if out.answer[0] == 404:
            client.get(url(draft))
        else:
            client.post(url(draft, "/send"), json={"body": body})
    out.answer = (201, {"ok": True})
    edited = shown(draft, title="Another title")
    assert client.post(url(draft, "/send"), json={"body": edited}).json() == {"state": "sent"}
    assert client.get(url(draft)).json()["sent_body"] == edited


def test_an_old_not_here_leaves_a_newer_send_alone(client, engine, draft, monkeypatch):
    receipt, body = draft["receipt"], shown(draft)
    seen = []

    def public(engine, method, path, sent=None):
        seen.append(method)
        if method == "POST" and seen.count("POST") == 1:
            raise service.ServiceError("unreachable")
        if method == "POST":
            # The other lookup's answer to the first try comes in while this one is under way.
            drafts.check(engine, receipt, 1)
            with engine.connect() as conn:
                assert drafts.read(conn, receipt, "sam")["state"] == "unsure"
            return 201, {"ok": True}
        return 404, {"error": "not_found"}

    monkeypatch.setattr(service, "public", public)
    assert client.post(url(draft, "/send"), json={"body": body}).json() == {"state": "unsure"}
    assert client.get(url(draft)).json()["state"] == "draft"
    assert client.post(url(draft, "/send"), json={"body": body}).json() == {"state": "sent"}
    assert seen == ["POST", "GET", "POST", "GET"]


def test_an_old_send_answering_late_leaves_a_newer_one_alone(client, engine, draft, monkeypatch):
    receipt, body = draft["receipt"], shown(draft)
    answers = [(503, {"error": "closed"}), service.ServiceError("unreachable")]
    states = []

    def public(engine, method, path, sent=None):
        answer = answers.pop(0)
        if answers:  # the first try hangs past its minute; a lookup reopens the draft and it is sent again
            with engine.begin() as conn:
                conn.execute(text("UPDATE bug_report_drafts SET state = 'draft'"))
            states.append(client.post(url(draft, "/send"), json={"body": body}).json())
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(service, "public", public)
    assert client.post(url(draft, "/send"), json={"body": body}).json()["detail"]["code"] == "closed"
    assert states == [{"state": "unsure"}]
    with engine.connect() as conn:
        now = drafts.read(conn, receipt, "sam")
    assert (now["state"], now["sent_body"], now["attempt"]) == ("unsure", body, 2)


def test_a_send_under_way_is_left_alone(client, engine, draft, out):
    with engine.begin() as conn:
        conn.execute(text("UPDATE bug_report_drafts SET state = 'unsure', sent_body = 'x', attempt = 1, tried_at = now()"))
    out.answer = (404, {"error": "not_found"})
    assert client.get(url(draft)).json()["state"] == "unsure"
    assert out.calls == []
    with engine.begin() as conn:  # the app stopped in the middle of it
        conn.execute(text("UPDATE bug_report_drafts SET tried_at = now() - interval '2 minutes'"))
    out.answer = (200, {"state": "received", "fixed_in": None})
    assert client.get(url(draft)).json()["state"] == "sent"


def test_a_no_is_remembered_for_that_bug_only(client, draft, monkeypatch):
    assert client.post(url(draft, "/decline")).json() == {"state": "declined"}
    as_bot(monkeypatch, bot="other-bot")
    again = {"title": "Replies get read twice", "happened": "Heard each answer two times."}
    assert report(**again)["status"] == "declined"
    assert report(title="The task board is empty", happened="It says there are no tasks.")["status"] == "drafted"
    assert report(**again, user_asked=True)["status"] == "drafted"
    as_bot(monkeypatch, user="alex")
    assert report(**again)["status"] == "drafted"


def test_the_bot_hears_once_it_is_fixed(client, engine, draft, out, monkeypatch):
    client.post(url(draft, "/send"), json={"body": shown(draft)})
    out.calls.clear()
    job.run_once(engine)
    assert out.calls == []  # asked at most once a day
    with engine.begin() as conn:
        conn.execute(text("UPDATE bug_report_drafts SET checked_at = now() - interval '25 hours'"))
    out.answer = (200, {"state": "fixed", "fixed_in": "0.1.232"})
    job.run_once(engine)
    with engine.begin() as conn:
        conn.execute(text("UPDATE bug_report_drafts SET checked_at = now() - interval '25 hours'"))
    job.run_once(engine)
    assert out.calls == [("GET", f"/v1/reports/{draft['receipt']}", None)]
    assert report()["reports"][0]["state"] == "sent, fixed in BawtHub 0.1.232"
    assert report(**BUG)["status"] == "drafted"  # it came back, so it's worth another report
    as_bot(monkeypatch, bot="other-bot")
    assert report() == {"reports": []}


def test_old_ones_are_deleted(engine, draft):
    with engine.begin() as conn:
        for days, state, left in ((29, "draft", 1), (31, "declined", 1), (31, "draft", 0)):
            conn.execute(text("UPDATE bug_report_drafts SET state = :s, created_at = now() - make_interval(days => :d)"), {"s": state, "d": days})
            drafts.tidy(conn)
            assert conn.execute(text("SELECT count(*) FROM bug_report_drafts")).scalar_one() == left


def test_the_shown_headers_are_all_there_is(engine, draft, monkeypatch):
    monkeypatch.undo()
    seen = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), dict(request.headers), request.read()))
        return httpx.Response(201, json={"ok": True})

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **_: client(transport=httpx.MockTransport(answer)))
    assert service.public(engine, "POST", "/v1/reports", "é") == (201, {"ok": True})
    [(where, headers, sent)] = seen
    assert (where, sent) == (draft["url"], "é".encode())
    assert headers == {**{name.lower(): value for name, value in draft["headers"].items()}, "content-length": "2"}
    assert len(draft["headers"]["X-BawtHub-Install"]) == 43
