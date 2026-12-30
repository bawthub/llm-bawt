"""TASK-4073, TASK-4786: where a report's stories come from, and what a reply told."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from llm_bawt.search.base import SearchProvider, SearchResult
from llm_bawt.search.multi import SearchOutcome
from llm_bawt.search.recency import read_date
from llm_bawt.topic_reports import feeds, gather, match, packet, reply, sources, store, titles
from llm_bawt.topic_reports.sources import TOPICS, Source, Story

NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)
FEED = Source("Example News", "https://news.example/rss")
SPACE = TOPICS["space"]


def rss(items: str) -> bytes:
    return f"<?xml version='1.0'?><rss version='2.0'><channel>{items}</channel></rss>".encode()


def item(title, link="https://news.example/a", summary="", when="Mon, 05 Jan 2026 08:00:00 GMT"):
    return (f"<item><title>{title}</title><link>{link}</link><description><![CDATA[{summary}]]></description>"
            f"<pubDate>{when}</pubDate></item>")


def story(title, url="https://news.example/a", summary="", age_h=1, source="Example News"):
    return Story(source, title, summary, url, NOW - timedelta(hours=age_h))


# ---- feeds ---------------------------------------------------------------------


def test_a_feed_becomes_plain_text_with_web_links_only():
    body = rss(item("Rocket &amp; crew", summary="<p>It <b>flew</b>.</p>\n<script>x</script>")
               + item("No link", link="javascript:alert(1)") + item("", link="https://news.example/b"))
    (only,) = sources.parse(FEED, body)
    assert only.title == "Rocket & crew"
    assert only.summary.startswith("It flew .") and "<" not in only.summary
    assert only.published == datetime(2026, 1, 5, 8, tzinfo=UTC)


def test_atom_is_read_too():
    body = (b"<feed xmlns='http://www.w3.org/2005/Atom'><entry><title>Launch</title>"
            b"<link rel='self' href='https://news.example/self'/><link href='https://news.example/x'/>"
            b"<updated>2026-01-05T08:00:00Z</updated></entry></feed>")
    (only,) = sources.parse(FEED, body)
    assert (only.title, only.url) == ("Launch", "https://news.example/x")


@pytest.mark.parametrize("prolog", [
    "<!DOCTYPE rss>", "<!-- <a> --><!DOCTYPE rss [<!ENTITY a 'aa'>]>", "<!doctype rss>"])
def test_a_document_type_declaration_is_refused(prolog):
    with pytest.raises(Exception):  # noqa: B017 - ours, or the parser's own refusal
        sources.parse(FEED, f"{prolog}<rss><channel>{item('A')}</channel></rss>".encode())


def test_a_doctype_quoted_inside_an_article_is_harmless():
    assert sources.parse(FEED, rss(item("Page", summary="<!DOCTYPE html><p>text</p>")))


def test_a_note_printed_after_a_feeds_end_is_ignored():
    assert sources.parse(FEED, rss(item("Rocket")) + b"\n<!-- cached -- by a plugin -->\n")


@pytest.fixture
def fetched(monkeypatch):
    """Feeds that answer with one story each, except those in ``down``."""
    down = set()

    def fetch(source):
        if source in down:
            raise TimeoutError
        return [story(source.name, source=source.name)]

    monkeypatch.setattr(feeds, "fetch", fetch)
    feeds.forget()
    yield down
    feeds.forget()


def test_one_feed_down_never_stops_the_others_and_is_read_again_next_time(fetched):
    first, *others = SPACE.sources
    fetched.add(first)
    assert set(feeds.read(SPACE.sources, patience=5)) == set(others)
    fetched.clear()
    assert set(feeds.read(SPACE.sources, patience=5)) == set(SPACE.sources)


# ---- one story, one event ------------------------------------------------------


def test_a_link_is_known_again_whatever_tracking_it_carries():
    assert packet.link_key("https://news.example/k?utm_source=x") == packet.link_key("https://www.news.example/k/")
    watch = "https://www.youtube.com/watch?v="
    assert packet.link_key(f"{watch}one") != packet.link_key(f"{watch}two")


def test_outlets_words_for_one_event_are_one_event():
    stories = [
        story("Senate passes landmark chip export bill", url="https://a.example/1", source="Alpha",
              summary="The Senate voted 71 to 26 for limits on selling advanced chips to China."),
        story("Chip exports to China limited in Senate vote", url="https://b.example/1", source="Beta",
              summary="Senators voted 71 to 26 on Tuesday for a bill that limits advanced chips."),
        story("Senate chip bill passes 71 to 26", url="https://www.reddit.com/r/x", source="r/news",
              summary="Limits on selling advanced chips to China."),
        story("Robot wins a chess prize", url="https://a.example/2", source="Alpha")]
    first, second = match.merge(stories, "chips")
    assert set(first.outlets) == {"Alpha", "Beta", "r/news"} and second.story.title == "Robot wins a chess prize"
    assert not match.pointer(first.story.url), "the link goes to who wrote it"


# ---- what a reply told ---------------------------------------------------------


def given(n, title, url, **more):
    return {"n": n, "title": title, "source": "Example", "url": url, "published": None, "update": False,
            "earlier": False, "outlets": ["Example"], "also": [], **more}


STORIES = [given(1, "Station loses a cooling loop", "https://news.example/loop", also=["https://other.example/loop"]),
           given(2, "Booster caught at the launch pad", "https://news.example/booster", update=True),
           given(3, "Moon lander slips to June", "https://news.example/moon")]


def test_a_reply_is_read_in_its_own_order_by_any_of_a_storys_links():
    items, used = reply.told(
        "**Space**\n\n1. The booster was caught again. [Example](https://www.news.example/booster?utm_source=x)\n"
        "2. A loop failed. [Other](https://other.example/loop), also https://news.example/loop.", STORIES)
    assert [one["text"] for one in items] == ["Booster caught at the launch pad", "Station loses a cooling loop"]
    assert used == {1, 2} and items[0]["update"]


def test_a_headline_without_its_link_still_counts():
    items, used = reply.told("- The Moon lander slips to June, NASA said.\nThat's all today.", STORIES)
    assert used == {3} and items[0]["url"] == "https://news.example/moon"


def test_a_link_the_bot_found_by_itself_is_a_story_once():
    said = "3. **Rover finds ice** near the pole. [Paper](https://www.paper.example/ice_(moon))"
    items, used = reply.told(f"{said}\n\nMore on that: https://www.paper.example/ice_(moon)", STORIES)
    assert not used and [(one["source"], one["url"]) for one in items] == [
        ("paper.example", "https://www.paper.example/ice_(moon)")]
    assert "Rover finds ice" in items[0]["text"] and "*" not in items[0]["text"]


def test_a_reply_without_stories_told_none():
    assert reply.told("I couldn't get the news just now.", STORIES) == ([], set())


# ---- when ----------------------------------------------------------------------


def test_times_are_said_in_the_readers_zone():
    now = datetime(2026, 1, 5, 23, 30, tzinfo=UTC)
    assert store.when(datetime(2026, 1, 6, 0, tzinfo=UTC), "America/New_York", now) == "at 7:00 PM"
    assert store.when(datetime(2026, 1, 6, 12, tzinfo=UTC), "America/New_York", now) == "tomorrow at 7:00 AM"
    assert store.when(datetime(2026, 1, 12, 12, tzinfo=UTC), "America/New_York", now) == "on Monday, January 12, at 7:00 AM"


def test_the_next_slot_keeps_wall_time_across_a_clock_change():
    watch = {"local_time": "07:00", "timezone": "America/New_York", "cadence": "daily", "updated_at": NOW}
    before = datetime(2026, 3, 7, 13, tzinfo=UTC)  # clocks change on March 8
    assert store.next_slot(watch, before) == datetime(2026, 3, 8, 11, tzinfo=UTC)
    weekly = {**watch, "cadence": "weekly"}  # NOW is a Monday
    assert store.next_slot(weekly, NOW + timedelta(hours=1)) == datetime(2026, 1, 12, 12, tzinfo=UTC)


def test_a_weekly_report_does_not_come_again_the_day_it_was_made():
    early = datetime(2026, 1, 5, 8, tzinfo=UTC)  # 3 AM Monday, four hours before the daily time
    watch = {"local_time": "07:00", "timezone": "America/New_York", "cadence": "weekly", "updated_at": early}
    assert store.next_slot(watch, early, last=early) == datetime(2026, 1, 12, 12, tzinfo=UTC)
    assert store.next_slot(watch, early) == datetime(2026, 1, 5, 12, tzinfo=UTC)
    daily = {**watch, "cadence": "daily"}
    assert store.next_slot(daily, early, last=early) == datetime(2026, 1, 5, 12, tzinfo=UTC)


@pytest.mark.parametrize("choice", [(" ?! ", "07:00", "UTC"), ("news", "7:00", "UTC"), ("x" * 61, "07:00", "UTC"),
                                    ("space", "7:00", "UTC"), ("space", "25:00", "UTC"),
                                    ("space", "07:00", "Mars/Base"), ("space", "07:00", "../etc")])
def test_a_choice_that_cannot_work_is_refused(choice):
    with pytest.raises(store.WatchError):
        store.check_choice(*choice)


# ---- a typed topic -------------------------------------------------------------


@pytest.mark.parametrize("text,label", [
    ("AI", "AI"), ("AI news in the past 24 hours", "AI"), ("the latest AI news", "AI"),
    ("news about electric cars from the last day.", "electric cars"), ("Formula 1 today", "Formula 1"),
    ("  the   Ohio State  Buckeyes ", "the Ohio State Buckeyes"), ("New York", "New York"), ("News", "News"),
    ("latest developments in Gaza", "latest developments in Gaza"), ("AI\n", "AI"), ("Cats <dogs>", "Cats dogs"), ("AT&amp;T", "AT&amp;T"),
    ("Cats &amp;lt;dogs&amp;gt;", "Cats &amp;lt;dogs&amp;gt"), ("R&D in AI", "R&D in AI"),
    ("USA Today news", "USA Today"), ("BBC News headlines", "BBC News"), ("Psychology Today news", "Psychology Today"),
    ("AI news updates Today", "AI")])
def test_a_typed_topic_keeps_what_it_is_about(text, label):
    topic = sources.typed(text)
    assert (topic.label, topic.sources) == (label, ())
    assert store.check_topic(topic.id) == topic.id, "saving it again changes nothing"


@pytest.mark.parametrize("text", ["space", "Space news", "Tech", "world news", "World", "sports news today"])
def test_typing_a_ready_made_topic_is_picking_it(text):
    assert sources.typed(text).sources


@pytest.mark.parametrize("label,title,on", [
    ("AI", "OpenAI chief calls for AI oversight", True), ("ai", "New AI chips", True),
    ("AI", "Rain again in Spain", False), ("artificial intelligence", "Pope warns of AI risks", True),
    ("electric cars", "Electric car sales rise", True), ("electric cars", "Classic cars we love", False),
    ("Formula 1", "F1 returns to Las Vegas", True), ("US", "He told us it rains", False)])
def test_a_feed_story_counts_when_it_names_the_topic(label, title, on):
    assert match.about(story(title), label) is on


class Search:
    """One source: what it answers to each question in turn, or by the question. None fails."""

    def __init__(self, *answers, provider="duckduckgo", **by_name):
        self.provider, self.answers, self.by_name, self.asked = provider, list(answers), by_name, []

    def answer(self, query):
        self.asked.append(query)
        return self.by_name.get(query, []) if self.by_name else self.answers.pop(0) if self.answers else []


def row(title, url="https://paper.example/a", date="2026-01-05T10:00:00+00:00", body="", **raw):
    return SearchResult(title, url, body, raw={"source": "Paper· via Yahoo News", "body": body, **raw},
                        published=read_date(date))


@pytest.fixture
def look(monkeypatch):
    """``look(topic, feed stories, *sources)`` with these answers."""
    monkeypatch.setattr(gather, "RETRY_S", 0)
    monkeypatch.setattr(gather, "is_search_available", lambda provider: False)
    gather._kept_names.clear()

    def run(topic, fed, *searches, model=None, **more):
        by_provider = {SearchProvider(search.provider): search for search in searches}

        async def search_all(config, query, *, providers, **_):
            (provider,) = providers
            found = by_provider[provider].answer(query)
            return (SearchOutcome(errors={provider.value: "It is down."}) if found is None
                    else SearchOutcome(results=found, providers=[provider.value]))

        monkeypatch.setattr(gather, "search_all_detailed", search_all)
        monkeypatch.setattr(gather, "report_sources", lambda config: [
            gather.SourceUse(provider.value, provider.value.title(), "used", provider in (SearchProvider.BRAVE, SearchProvider.X))
            for provider in (*by_provider, SearchProvider.FEEDS)])
        monkeypatch.setattr(gather.feeds, "read", lambda patience: {**dict.fromkeys(feeds.FEEDS, []), FEED: fed})
        return asyncio.run(gather.gather(None, sources.typed(topic), now=NOW, ask=model, **more))

    yield run
    gather._kept_names.clear()


def told(found):
    return [event.story.title for event in found.events]


def test_what_most_outlets_carry_leads_and_nothing_old_undated_or_off_topic_gets_in(look):
    fed = [story("AI poem wins prize", source="Wired", url="https://w.example/1"),
           story("Senate passes landmark AI chip export bill", source="BBC", url="https://b.example/1"),
           story("Old AI news", source="BBC", url="https://b.example/2", age_h=30),
           story("Football results", source="BBC", url="https://b.example/3")]
    found = look("AI news", fed, Search([
        row("Landmark AI chip export bill passes Senate"),
        row("AI chip export bill passes Senate in landmark vote", url="https://c.example/1", source="Third"),
        row("Undated AI", date=None), row("Recipe of the day", url="https://c.example/2"), row("AI", url="javascript:x")]))
    first, second = found.events
    assert first.outlets == ["BBC", "Paper", "Third"] and first.story.title == "Senate passes landmark AI chip export bill"
    assert second.story.title == "AI poem wins prize"


def test_a_main_story_without_the_topics_words_needs_a_search_on_the_topic_to_find_it(look):
    title = "Astronauts repair station cooling system"
    fed = [story(title, source=source, url=f"https://{source}.example/1") for source in ("BBC", "Wired", "Third")]
    assert told(look("ferrets", fed, Search([row("Ferret shows return")]))) == ["Ferret shows return"]
    assert not look("ferrets", fed, Search([])).events
    found = look("ferrets", fed, Search([row(title, source="Fourth")]))
    assert [len(event.outlets) for event in found.events] == [4]


def test_every_source_is_asked_and_a_failed_one_is_named(look):
    paid, free = Search(None, None, provider="brave"), Search([row("Ferret shows return")])
    found = look("ferrets", [], paid, free)
    assert told(found) == ["Ferret shows return"] and found.answered
    assert len(paid.asked) == 2 and len(free.asked) == 3, "one that fails is tried twice, one that answers three ways"
    used = {source["id"]: source for source in found.used()}
    assert used["brave"]["error"] == "It is down." and used["duckduckgo"]["found"] == 1


def test_a_source_that_fails_once_still_counts(look):
    found = look("ferrets", [], Search(None, [row("Ferret shows return")]))
    assert told(found) == ["Ferret shows return"] and not any(source["error"] for source in found.used())


def test_a_check_before_someone_chooses_costs_nothing(look):
    paid, free = Search([row("Ferrets")], provider="brave"), Search([row("Ferrets")])
    assert told(look("ferrets", [], paid, free, free_only=True)) == ["Ferrets"] and not paid.asked


@pytest.mark.parametrize("answers", [(), (None, None)], ids=["empty", "failed"])
def test_a_search_that_gave_nothing_never_says_there_is_no_news(look, answers):
    assert not look("ferrets", [story("Football results")], Search(*answers)).answered


def test_a_connected_search_that_found_nothing_did_answer(look):
    assert look("ferrets", [], Search([], provider="brave")).answered
    assert not look("ferrets", [], Search(None, None, provider="brave")).answered


def test_a_link_that_leads_nowhere_is_no_story():
    items, used = reply.told("1. Ferrets win [A](https://a\uff1ab.example/x) and [B](https://b.example/y)", [])
    assert [item["url"] for item in items] == ["https://b.example/y"] and not used


def test_a_search_with_only_old_stories_did_answer(look):
    found = look("ferrets", [], Search([row("Ferrets", date="2026-01-01T10:00:00+00:00")]))
    assert found.answered and not found.events


def test_a_story_told_before_is_left_out_and_news_on_it_is_an_update(look):
    loop = row("Station loses a cooling loop", body="A pump failed on Monday, and the station lost a cooling loop.")
    more = [row("Spacewalkers fix the pump that failed", url="https://b.example/1", source="Beta",
                body="The station lost a cooling loop on Monday; astronauts replaced its pump."),
            row("Astronauts replace a failed pump", url="https://c.example/1", source="Third",
                body="Spacewalkers fixed the cooling loop the station lost on Monday.")]
    seen = {"seen_keys": [packet.link_key(loop.url)], "seen_titles": [loop.title]}
    quiet = look("station", [], Search([loop]), **seen)
    assert quiet.answered and not quiet.events and not quiet.told
    # Which words tell an event apart is read from the rest of the day's news.
    rest = [story(title, url=f"https://d.example/{title[:4]}") for title in (
        "Senate votes on budget", "Storm nears the coast", "Hawks win the final", "Prices fall in June",
        "Museum opens a new wing", "Bridge closes for repairs", "Actor wins second prize", "Whale seen near harbor")]
    found = look("station", rest, Search([loop, *more]), **seen)
    assert not found.events and [event.story.url for event in found.told] in (
        ["https://b.example/1"], ["https://c.example/1"])


@pytest.mark.parametrize(("title", "url", "kept"), [
    ("Group threatens AI sites | World News", "https://times.example/1", "Group threatens AI sites"),
    ("Leader urges a wake-up on AI - CBS News", "https://www.cbsnews.com/1", "Leader urges a wake-up on AI"),
    ("Big AI story - The Boston Globe", "https://www.bostonglobe.com/1", "Big AI story"),
    ("AI call | World | Yahoo News UK", "https://uk.news.yahoo.com/1", "AI call"),
    ("AI in schools - what parents say", "https://times.example/1", "AI in schools - what parents say"),
    ("AI", "https://ai.example/1", "AI"),
    ("Show,' 'The Spot' and More Arrive in January -...", "https://times.example/1", "'Show,' 'The Spot' and More Arrive in January"),
    ("Leader urges a wake-up on AI - CBS N...", "https://www.cbsnews.com/1", "Leader urges a wake-up on AI"),
    ("New Shows To Stream On Netflix, Hulu,...", "https://times.example/1", "New Shows To Stream On Netflix…"),
    ("Western Surges Ahead of the N...", "https://times.example/1", "Western Surges Ahead of the…"),
    ("... Fans Call Out Broadcast", "https://times.example/1", "… Fans Call Out Broadcast"),
    ("Hawks’ Howard Speaks: ‘It’s over’", "https://times.example/1", "Hawks’ Howard Speaks: ‘It’s over’"),
    ('A 65" TV for "less"', "https://times.example/1", 'A 65" TV for "less"'),
    ("Don’t Look Up,’ ‘Show’ return", "https://times.example/1", "‘Don’t Look Up,’ ‘Show’ return"),
])
def test_a_headline_leaves_out_the_site_it_came_from(title, url, kept):
    assert gather._story(row(title, url=url)).title == kept


def test_a_cut_headline_becomes_its_pages_own_and_goes_last_when_the_page_will_not_say(monkeypatch):
    pages = {
        "/shared": (200, "<head><title>Other words</title><meta content=\"Hawks’ star says &#x27;it's over&#x27; after loss\" "
                         "property=\"og:title\"/></head>"),
        "/title": (200, "<title data-x>Tennis fans call out a late stream - Paper</title>"),
        "/refused": (403, "<title>Owls sign a new coach for the season</title>"),
        "/signin": (200, "<title>Sign in to continue</title>"),
        "/moved": (302, ""),
    }
    asked = []

    def answer(request):
        asked.append(request.url.path)
        status, body = pages[request.url.path]
        return httpx.Response(status, text=body, headers={"location": "http://app:8642/"} if status == 302 else {})

    transport = httpx.MockTransport(answer)
    monkeypatch.setattr(titles.httpx, "stream", lambda *a, **k: httpx.Client(transport=transport).stream(
        *a, **{name: value for name, value in k.items() if name != "timeout"}))
    given = [("Owls sign a new…", "/refused"), ("Hawks’ star says 'it's…", "/shared"), ("Wolves win…", "/signin"),
             ("Whole already", "/whole"), ("… fans call out a…", "/title"), ("Bears open…", "/moved")]
    found = titles.whole_first([story(title, url=f"https://paper.example{path}", source="Paper") for title, path in given])
    assert [one.title for one in found] == [
        "Hawks’ star says 'it's over' after loss", "Whole already", "Tennis fans call out a late stream",
        "Owls sign a new…", "Wolves win…", "Bears open…"]
    assert sorted(asked) == sorted(pages), "whole headlines cost nothing"


# ---- the names a topic goes by -------------------------------------------------

TEXAS = "Texas pro and college sports"


def texas(**more):
    """What a search has on each question: the topic itself, then the names."""
    return Search(**{
        TEXAS: [row("Fox hunting sports club rides out", url="https://p.example/fox"),
                row("Texas lottery numbers", url="https://p.example/lottery"),
                row("Texas college sports budget grows", url="https://p.example/budget")],
        "Dallas Cowboys": [row("Cowboys sign a kicker", url="https://p.example/c1", body="TheDallas Cowboyssigned one."),
                           row("Cowboys rule out two", url="https://p.example/c2"),
                           row("Vikings win again", url="https://p.example/v")],
        "Houston Astros": [row("Houston Astros trade a pitcher", url="https://p.example/a")], **more})


def test_a_broad_topic_finds_its_teams_and_drops_what_shares_one_word(look):
    titles = told(look(TEXAS, [], texas(), model=lambda _: "- Dallas Cowboys\n2. Houston Astros (MLB)"))
    assert sorted(titles) == ["Cowboys rule out two", "Cowboys sign a kicker", "Houston Astros trade a pitcher",
                              "Texas college sports budget grows"]
    assert titles.index("Houston Astros trade a pitcher") < 3, "the team with most stories doesn't take every place"


def test_every_part_of_a_topic_gets_a_turn_before_any_gets_a_second(look):
    """TASK-4724: a report on a state's sports had only its football teams."""
    def games(team, count):
        did = ["kicker", "coach", "final", "stadium", "guard"]
        return [row(f"{team} {what}", url=f"https://p.example/{team.split()[-1]}/{what[:4]}") for what in did[:count]]

    search = Search(**{"Dallas Cowboys": games("Dallas Cowboys", 5), "Houston Texans": games("Houston Texans", 5),
                       "Dallas Mavericks": games("Dallas Mavericks", 2), "Dallas Stars": [
                           row("Late goal wins it", url="https://p.example/s", body="The Dallas Stars beat Utah.")]})
    listed = ("Football: Dallas Cowboys, and Houston Texans\n- **Basketball:** Dallas Mavericks (NBA, West), dallas cowboys\n"
              "Hockey: Dallas Stars, Inc.\nOther: none, None")
    found = look(TEXAS, [], search, model=lambda _: listed).events
    assert search.asked[3:] == ["Dallas Cowboys", "Dallas Mavericks", "Dallas Stars", "Houston Texans"]
    assert [event.story.name for event in found[:5]] == [
        "Dallas Cowboys", "Dallas Mavericks", "Dallas Stars", "Houston Texans", "Dallas Mavericks"]
    assert len(found) == 13


def test_a_part_the_reader_typed_is_asked_about_on_its_own(look):
    """TASK-4724: a small model named no real college team until it was asked about college sports alone."""
    def model(prompt):
        if "Topic: Texas college sports" in prompt:
            return "Texas Longhorns: football, basketball\nDallas Cowboys: football\nHome teams: none"
        return "NONE" if "Topic: Texas pro sports" in prompt else "Football: Dallas Cowboys"

    search = texas(**{"Texas Longhorns": [row("Texas Longhorns win", url="https://p.example/l")]})
    found = look(TEXAS, [], search, model=model).events
    assert search.asked[3:5] == ["Texas Longhorns", "Dallas Cowboys"]
    assert "Texas Longhorns" in [event.story.name for event in found[:2]]


def test_a_long_formal_name_is_also_searched_the_way_headlines_say_it(look):
    search = Search(**{"Horned Frogs": [row("Horned Frogs win", url="https://p.example/h"),
                                        row("Frogs return to the pond", url="https://p.example/f")]})
    listed = "College: Texas Christian University Horned Frogs, Liberal Party of Texas"
    found = look("Texas sports", [], search, model=lambda _: listed).events
    assert [(event.story.title, event.story.name) for event in found] == [
        ("Horned Frogs win", "Texas Christian University Horned Frogs")]
    assert search.asked[3:] == ["Texas Christian University Horned Frogs", "Horned Frogs", "Liberal Party of Texas"]


@pytest.mark.parametrize("label,parts", [
    (TEXAS, ["Texas pro sports", "Texas college sports"]),
    ("electric cars and batteries", ["electric cars", "electric batteries"]),
    ("football, hockey, and golf in Ohio", ["football in Ohio", "hockey in Ohio", "golf in Ohio"]),
    ("streaming TV and movies", ["streaming TV", "streaming movies"]),
    ("Dungeons and Dragons", []), ("home gardening", [])])
def test_the_parts_a_topic_lists(label, parts):
    assert gather.typed_parts(label) == parts


def test_a_name_no_story_gives_in_full_finds_nothing(look):
    search = texas(**{"Dallas Reading Cowboys": [row("Cowboys sign a kicker"), row("Reading is fun")]})
    titles = told(look(TEXAS, [], search, model=lambda _: "Dallas Reading Cowboys"))
    assert titles == ["Texas college sports budget grows"]


@pytest.mark.parametrize("answer", ["", "NONE", "Topic: Texas sports", "the local teams"])
def test_without_names_a_topic_is_searched_by_its_own_words(look, answer):
    search = texas()
    assert len(look(TEXAS, [], search, model=lambda _: answer).events) == 3
    assert search.asked[:3] == [TEXAS, f"{TEXAS} news", f"top {TEXAS} news stories"]


@pytest.mark.parametrize("label,parts", [
    ("General AI news and agentic coding", ["AI", "agentic coding"]),
    ("electric cars and solar power", ["electric cars", "solar power"]),
    ("chess, go; and poker news", ["chess", "go", "poker"]), ("AI/robotics", ["AI", "robotics"]),
    ("General Motors and electric trucks", ["General Motors", "electric trucks"]),
    ("Dungeons and Dragons", []), ("home gardening", [])])
def test_the_subjects_a_topic_joins(label, parts):
    assert gather.subjects(label) == parts


JOINED = "General AI news and agentic coding"


def test_a_topic_of_two_subjects_is_searched_one_by_one_when_nothing_has_every_word(look):
    """TASK-4908: a first report found nothing, because no headline has all of a long topic's words."""
    search = Search(**{"AI": [row("AI lab opens", url="https://p.example/1"), row("Bake sale", url="https://p.example/2")],
                       "agentic coding": [row("A tool for agentic coding", url="https://p.example/3")]})
    found = look(JOINED, [], search)
    assert sorted(told(found)) == ["A tool for agentic coding", "AI lab opens"] and found.answered
    assert search.asked[3:] == ["AI", "agentic coding"]


def test_a_shared_word_stays_with_each_part_before_the_parts_stand_alone(look):
    search = Search(**{"Texas college sports": [
        row(f"Texas college sports {what}", url=f"https://p.example/{number}")
        for number, what in enumerate(("budget grows by millions", "stadium opens downtown", "coach retires after decades",
                                       "lawsuit reaches judge", "attendance record broken", "tickets sell out overnight"))]})
    look(TEXAS, [], search)
    assert search.asked[3:] == ["Texas pro sports", "Texas college sports"]


def test_the_bots_own_names_are_searched_and_no_model_is_asked(look):
    search = Search(**{"Example Labs": [row("Example Labs ships a model", url="https://p.example/1")],
                       "AI agents": [row("AI agents book trips", url="https://p.example/2"),
                                     row("Free agents sign with teams", url="https://p.example/3")]})
    found = look(JOINED, [], search, model=lambda _: pytest.fail("asked"), look_for=["Example Labs", " AI  agents ", ""])
    assert sorted(told(found)) == ["AI agents book trips", "Example Labs ships a model"]


def test_an_empty_search_that_works_says_there_is_no_news(look):
    found = look("ferrets", [], Search(**{gather.CONTROL: [row("Something else happened")]}))
    assert found.answered and not found.events and not found.used()[0]["error"] and not found.used()[0]["found"]
    (broken, _) = look("ferrets", [], Search()).used()
    assert "isn't giving any news" in broken["error"]


def test_a_model_that_is_down_or_names_that_find_nothing_never_empty_a_topic(look):
    def down(_):
        raise TimeoutError

    plain = told(look(TEXAS, [], texas()))
    assert told(look(TEXAS, [], texas(), model=down)) == plain
    only = Search(**{"home gardening": [row("Garden shows return to homes")]})
    assert look("home gardening", [], only, model=lambda _: "Example Seeds").events


def test_names_are_asked_for_once_and_never_searched_on_a_paid_search(look):
    asked, paid, free = [], texas(), texas()
    paid.provider = "brave"
    for _ in range(2):
        look(TEXAS, [], paid, free, model=lambda prompt: asked.append(prompt) or "Dallas Cowboys")
    assert len(asked) == 3 and TEXAS in asked[0], "the topic, then the two parts it lists"
    assert "Dallas Cowboys" not in paid.asked and free.asked.count("Dallas Cowboys") == 2


def test_a_topic_its_own_words_fill_needs_no_names(look):
    fed = [story(f"AI story {n}", url=f"https://news.example/{n}") for n in range(gather.ENOUGH)]
    assert look("AI", fed, Search(), model=lambda _: pytest.fail("asked")).events


def test_one_word_of_a_topic_only_counts_when_it_is_the_telling_one(look):
    fed = [story("Fire at a home", url="https://news.example/1"), story("Home prices rise", url="https://news.example/2")]
    search = Search([row("Crystals for your home", url="https://p.example/1"),
                     row("Gardening in the cold", url="https://p.example/2")])
    assert told(look("home gardening", fed, search)) == ["Gardening in the cold"]
