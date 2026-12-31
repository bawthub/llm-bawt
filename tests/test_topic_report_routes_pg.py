"""TASK-4073, TASK-4786: the report's controls, and the bots' tool for reading and making one."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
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
from llm_bawt.topic_reports import store
from llm_bawt.topic_reports.gather import Gathered, SourceUse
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
    async def gather(config, topic, *, now, seconds, free_only):
        assert free_only
        return Gathered(events=["one", "two"], answered=True)

    monkeypatch.setattr(route, "gather", gather)


def test_the_sources_shown_are_the_ones_the_search_uses(client, monkeypatch):
    monkeypatch.setattr(route, "report_sources", lambda config: [
        SourceUse("brave", "Brave Search", "used", True), SourceUse("reddit", "Reddit", "not_connected")])
    assert client.get("/v1/topic-reports/topics/sources").json() == {"sources": [
        {"id": "brave", "label": "Brave Search", "state": "used", "paid": True},
        {"id": "reddit", "label": "Reddit", "state": "not_connected", "paid": False}]}


@pytest.mark.parametrize("bot", ["check", "topics", "reports"])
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
    monkeypatch.setattr(tool, "calling_turn", lambda: SimpleNamespace(turn_id="this-turn"))
    monkeypatch.setattr(tool, "_URL", "/v1/topic-reports")

    class Http:
        def __init__(self, **_): pass
        def __enter__(self): return client
        def __exit__(self, *_): pass

    monkeypatch.setattr(httpx, "Client", Http)
    return caller


@pytest.mark.anyio
async def test_the_tool_changes_only_the_signed_callers_report(client, signed, searched):
    assert (await tool.topic_report())["your_own_settings"] == {"state": "none"}
    assert (await tool.topic_report(**START))["settings"]["topic"] == "tech"
    assert (await tool.topic_report(state="paused"))["settings"]["state"] == "paused"
    assert (await tool.topic_report(topic="knitting"))["stories_today"] == 2
    assert "HH:MM" in (await tool.topic_report(local_time="7am"))["error"]
    assert "error" in await tool.topic_report(find_stories=True, state="paused")


@pytest.mark.anyio
async def test_looking_for_stories_is_for_the_turn_that_asks(client, signed, monkeypatch):
    asked = []
    monkeypatch.setattr(route, "find_stories", lambda service, *who: asked.append(who) or (
        {"stories": []} if len(asked) == 1 else None))
    monkeypatch.setattr(httpx, "post", lambda url, *, params, timeout: client.post(url, params=params))
    assert await tool.topic_report(find_stories=True, look_for=["Example Labs", "AI agents"]) == {"stories": []}
    assert [(*who, list(names)) for *who, names in asked] == [("reporter", "sam", "this-turn", ["Example Labs", "AI agents"])]
    assert "no daily reports" in (await tool.topic_report(find_stories=True))["error"]


@pytest.fixture
def reports(client, private_app_pg, monkeypatch):  # noqa: F811
    """Yesterday's and today's by ``reporter``, and one by a bot others may not read."""
    engine, now = get_shared_engine(private_app_pg), datetime.now(UTC).replace(hour=12)
    monkeypatch.setattr(route, "BotTags", lambda engine: SimpleNamespace(
        snapshot=lambda: SimpleNamespace(searchable_bots={"reporter", "helper"})))
    monkeypatch.setattr(route, "user_time_zone", lambda *_: "UTC")
    stories = [{"text": "Loop fails", "source": "NASA", "url": "https://n.example/1", "published": None, "update": False},
               {"text": "Booster caught", "source": "BBC", "url": "https://b.example/2", "published": None, "update": False}]
    sources = [{"label": "Brave", "paid": True, "searches": 2, "found": 4, "error": None}]
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM turn_logs"))
        for bot, days, topic in (("reporter", 0, "space"), ("reporter", 1, "space"), ("private", 0, "AI")):
            if store.get(conn, bot, "sam") is None:
                store.start(conn, bot_id=bot, user_id="sam", topic=topic, local_time="07:00", timezone="UTC", now=now)
            name = f"{bot}-{days}"
            conn.execute(text(
                "INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id, status, lane, latency_ms,"
                " model, response_text, token_usage_json) VALUES (:id, :at, :at, '/t', false, :bot, 'sam', 'ok', 'main',"
                " 9000, 'big', :said, :usage)"),
                {"id": name, "at": now - timedelta(days=days), "bot": bot, "said": f"As {name} wrote it",
                 "usage": json.dumps({"input_tokens": 10, "output_tokens": 5,
                                      "access_path": {"billing_mode": "subscription"}})})
            conn.execute(text(
                "INSERT INTO topic_reports (id, watch_id, topic, slot, status, items, sources, turn_id, message_id)"
                " SELECT :id, id, :topic, :at, 'written', :items, :sources, :id, :id FROM topic_watches WHERE bot_id = :bot"),
                {"id": name, "topic": topic, "at": now - timedelta(days=days), "bot": bot,
                 "items": json.dumps(stories), "sources": json.dumps(sources)})


@pytest.mark.anyio
async def test_another_bot_can_read_todays_report_and_say_what_it_cost(signed, reports):
    signed.bot_id = "helper"
    read = await tool.topic_report()
    report = read["report"]
    assert (report["as_written"], report["made_by"], report["day"]) == ("As reporter-0 wrote it", "reporter", read["today"])
    assert report["stories"][1] == {"n": 2, "headline": "Booster caught", "source": "BBC",
                                    "link": "https://b.example/2", "published": None}
    assert "no charge" in report["cost"]["charged"] and report["cost"]["paid_searches"] == {"Brave": 2}
    assert (report["cost"]["tokens_in"], report["cost"]["tokens_out"], report["searched"]) == (10, 5, ["Brave"])
    assert [other["day"] for other in read["other_reports"]] < [read["today"]] and len(read["other_reports"]) == 1
    assert (await tool.topic_report(day="Yesterday"))["report"]["as_written"] == "As reporter-1 wrote it"
    assert (await tool.topic_report(about="space news"))["report"]["day"] == read["today"]


def test_a_new_report_is_listed_until_it_is_opened(client, private_app_pg, reports, monkeypatch):  # noqa: F811
    sent = []
    monkeypatch.setattr("llm_bawt.redis_clients.publish_ui_event", lambda bot, user, event: sent.append(event) or True)
    monkeypatch.setattr(coming_up, "_last_sent", {})
    engine = get_shared_engine(private_app_pg)

    def new(user="sam"):
        return [(item["report_id"], item["title"], item["status"]) for item in coming_up.read(engine, user)["items"]
                if item["kind"] == "new_report"]

    both = [("private-0", "AI report", "written"), ("reporter-0", "Space report", "written")]
    assert sorted(new()) == both and new("alex") == [], "only the latest of each"
    with engine.begin() as conn:
        conn.execute(text("UPDATE topic_reports SET status = 'nothing_new' WHERE id = 'private-0'"))
        conn.execute(text("UPDATE topic_reports SET status = 'writing' WHERE id = 'reporter-0'"))
    assert sorted(new()) == [("private-0", "AI report", "nothing_new"), ("reporter-1", "Space report", "written")]
    with engine.begin() as conn:
        conn.execute(text("UPDATE topic_reports SET status = 'written' WHERE id = 'reporter-0'"))
    client.put(URL, params=SAM, json={"state": "stopped"})
    assert len(new()) == 2, "stopping leaves the report that already came"

    sent.clear()
    opened = f"{URL}/opened/reporter-0"
    assert client.post(opened, params={"user_id": "alex"}).status_code == 204 and sent == []
    assert client.post(opened, params=SAM).status_code == 204
    assert [report[0] for report in new()] == ["private-0"]
    saved, home = sent
    assert (saved["_type"], saved["report"]["id"], saved["report"]["opened"]) == ("topic_report_saved", "reporter-0", True)
    everything = client.get("/v1/topic-reports/reports/recent", params=SAM).json()["reports"]
    assert saved["report"] in everything, "the event carries the row the page would read"
    assert home["_type"] == "coming_up_changed" and home["items"] == coming_up.read(engine, "sam")["items"]
    client.post(opened, params=SAM)
    assert len(sent) == 2, "opening it again changes nothing"


@pytest.mark.anyio
async def test_a_private_bots_report_is_only_read_by_itself(client, signed, reports):
    signed.bot_id = "helper"
    assert (await tool.topic_report(about="AI"))["report"] is None
    signed.bot_id = "private"
    assert (await tool.topic_report(about="AI"))["report"]["made_by"] == "private"
    everyone = client.get("/v1/topic-reports/reports/recent", params=SAM).json()["reports"]
    assert len(everyone) == 3, "the person sees all of theirs"
    assert client.get("/v1/topic-reports/reports/recent", params={"user_id": "alex"}).json()["reports"] == []


@pytest.mark.anyio
async def test_the_tool_refuses_an_unsigned_caller(client, monkeypatch):
    def unsigned():
        raise BotAccessError("unsigned")
    monkeypatch.setattr(tool, "trusted_caller", unsigned)
    assert await tool.topic_report(**START) == {"error": "unauthorized"}
    assert client.ran == []
