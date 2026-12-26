"""TASK-4073: the report's controls, and the bot's own tool for them."""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from llm_bawt.bot_access import BotAccessError
from llm_bawt.mcp_server import topic_report_tools as tool
from llm_bawt.service import coming_up
from llm_bawt.service.routes import topic_reports as route
from llm_bawt.topic_reports import news
from llm_bawt.topic_reports.sources import Story
from llm_bawt.utils.db import get_shared_engine
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration
URL, SAM = "/v1/topic-reports/reporter", {"user_id": "sam"}
START = {"topic": "tech", "local_time": "18:00", "timezone": "America/Denver"}


@pytest.fixture
def client(private_app_pg, monkeypatch):  # noqa: F811
    engine = get_shared_engine(private_app_pg)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM topic_watches"))
    ran = []
    monkeypatch.setattr(route, "get_service", lambda: SimpleNamespace(config=private_app_pg))
    monkeypatch.setattr(route, "run_soon", lambda service, *who: ran.append(who))
    monkeypatch.setattr("llm_bawt.sessions.session_events.publish_topic_report", lambda *args: None)
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda config: SimpleNamespace(
        get_bot=lambda slug: slug != "ghost" or None))
    app = FastAPI()
    app.include_router(route.router)
    with TestClient(app) as client:
        client.ran = ran
        yield client


def put(client, **body):
    return client.put(URL, params=SAM, json=body)


def test_start_pause_change_and_start_again(client):
    assert client.get(URL, params=SAM).json() == {"report": None}
    assert put(client, state="paused").status_code == 422  # nothing to pause yet
    started = put(client, **START).json()["report"]
    assert (started["state"], started["topic"], client.ran) == ("on", "tech", [("reporter", "sam")])
    stopped = put(client, state="stopped").json()["report"]
    assert (stopped["state"], stopped["next_at"]) == ("stopped", None)
    again = put(client, state="on", topic="space").json()["report"]
    assert (again["state"], again["topic"]) == ("on", "space") and again["next_at"]
    assert len(client.ran) == 1  # starting again waits for the next time
    assert put(client, state="on", run_now=True).status_code == 200 and len(client.ran) == 2


def test_a_report_without_a_zone_uses_the_persons_own_and_never_guesses(client, monkeypatch):
    monkeypatch.setattr(route, "user_time_zone", lambda *_: None)
    unknown = put(client, topic="tech", local_time="18:00")
    assert unknown.status_code == 422 and "time zone" in unknown.json()["detail"]
    monkeypatch.setattr(route, "user_time_zone", lambda _config, user: {"sam": "America/Denver"}[user])
    assert put(client, topic="tech", local_time="18:00").json()["report"]["timezone"] == "America/Denver"


def test_each_person_has_their_own_report_and_only_real_bots_give_one(client):
    put(client, **START)
    assert client.get(URL, params={"user_id": "alex"}).json() == {"report": None}
    assert client.put("/v1/topic-reports/ghost", params=SAM, json=START).status_code == 404


@pytest.mark.parametrize("change", [{"topic": " ? "}, {"local_time": "7am"}, {"timezone": "Mars/Base"}])
def test_a_refused_change_says_why_and_changes_nothing(client, change):
    before = put(client, **START).json()
    reply = put(client, **change)
    assert reply.status_code == 422 and isinstance(reply.json()["detail"], str)
    assert client.get(URL, params=SAM).json() == before


def test_a_running_report_is_listed_as_coming_up(client, private_app_pg):  # noqa: F811
    def listed():
        return coming_up.read(get_shared_engine(private_app_pg), "sam")["items"]
    put(client, **START)
    [item] = listed()
    assert (item["kind"], item["title"], item["bot_id"], item["cadence"]) == ("report", "Tech report", "reporter", "daily")
    assert datetime.fromisoformat(item["at"]) > datetime.now(UTC), "the first one is being made; this is the next"
    assert item["timezone"] == "America/Denver"
    put(client, state="paused")
    assert listed() == []


def test_no_thanks_can_be_undone(client):
    put(client, **START)
    for declined in (True, False):
        reply = client.put(f"{URL}/phone-offer", params=SAM, json={"declined": declined})
        assert reply.json()["report"]["phone_declined"] is declined


@pytest.fixture
def searched(monkeypatch):
    """Two stories on any typed topic."""
    stories = [Story("BBC", f"AI story {n}", "", f"https://news.example/{n}", datetime.now(UTC)) for n in range(2)]
    monkeypatch.setattr(news, "check", lambda config, topic, **_: news.Found(stories, True))


@pytest.mark.parametrize("bot", ["check", "topics"])
def test_a_bot_named_like_a_lookup_still_has_its_own_report(client, bot):
    url = f"/v1/topic-reports/{bot}"
    assert client.put(url, params=SAM, json=START).status_code == 200
    assert client.get(url, params=SAM).json()["report"]["topic"] == "tech"


def test_a_typed_topic_is_checked_kept_and_listed_as_what_it_is_about(client, private_app_pg, searched):  # noqa: F811
    asked = {"topic": "AI news in the past 24 hours"}
    checked = client.get("/v1/topic-reports/topics/check", params=asked).json()
    assert checked == {"topic": "AI", "label": "AI", "ready_made": False, "answered": True, "count": 2}
    assert client.get("/v1/topic-reports/topics/check", params={"topic": "Space news"}).json()["ready_made"]
    assert client.get("/v1/topic-reports/topics/check", params={"topic": "?"}).status_code == 422
    shown = put(client, **{**START, **asked}).json()["report"]
    assert (shown["topic"], shown["label"], shown["noun"]) == ("AI", "AI", "AI")
    [item] = coming_up.read(get_shared_engine(private_app_pg), "sam")["items"]
    assert item["title"] == "AI report"


@pytest.fixture
def signed(client, monkeypatch):
    caller = SimpleNamespace(kind="turn", bot_id="reporter", user_id="sam")
    monkeypatch.setattr(tool, "trusted_caller", lambda: caller)
    monkeypatch.setattr(tool, "_APP_BASE_URL", "")

    class Http:
        def __init__(self, **_): pass
        def __enter__(self): return client
        def __exit__(self, *_): pass

    monkeypatch.setattr(httpx, "Client", Http)


@pytest.mark.anyio
async def test_the_tool_changes_only_the_signed_callers_report(client, signed, searched):
    assert await tool.topic_report() == {"state": "none"}
    assert (await tool.topic_report(**START))["topic"] == "tech"
    assert (await tool.topic_report(state="paused"))["state"] == "paused"
    assert (await tool.topic_report(topic="knitting"))["stories_today"] == 2
    assert "HH:MM" in (await tool.topic_report(local_time="7am"))["error"]


@pytest.mark.anyio
async def test_asked_for_another_report_the_tool_gives_todays_headlines(client, signed, searched, monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda url, *, params, timeout: client.get(url, params=params))
    assert "no daily reports" in (await tool.topic_report(headlines=True))["error"]
    before = await tool.topic_report(**{**START, "topic": "AI"})
    found = await tool.topic_report(headlines=True)
    assert [item["url"] for item in found["new"]] == ["https://news.example/0", "https://news.example/1"]
    assert found["next_report"].endswith("at 6:00 PM")
    assert "error" in await tool.topic_report(headlines=True, state="paused")
    after = await tool.topic_report()
    assert (after["state"], after["report"]) == (before["state"], before["report"]), "asking changes nothing"
    assert len(client.ran) == 1, "no second report is made"
    monkeypatch.setattr(news, "check", lambda *_, **__: news.Found([], False))
    assert "No news source" in (await tool.topic_report(headlines=True))["error"]


@pytest.mark.anyio
async def test_the_tool_refuses_an_unsigned_caller(client, monkeypatch):
    def unsigned():
        raise BotAccessError("unsigned")
    monkeypatch.setattr(tool, "trusted_caller", unsigned)
    assert await tool.topic_report(**START) == {"error": "unauthorized"}
    assert client.ran == []
