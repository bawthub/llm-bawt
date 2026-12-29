"""TASK-4073: what a topic report may say, and where it comes from."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from llm_bawt.topic_reports import news, packet, sources, store, titles, writer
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


def test_one_feed_down_never_stops_the_others():
    def fetch(source):
        if source is SPACE.sources[0]:
            raise TimeoutError
        return [story(source.name, source=source.name)]

    found, missing = sources.collect(SPACE, fetch)
    assert missing == [SPACE.sources[0].name] and len(found) == len(SPACE.sources) - 1


# ---- what counts as new --------------------------------------------------------


def fresh(stories, *, seen_keys=(), seen_titles=()):
    return [s.title for s in packet.fresh({"a": stories}, seen_keys=set(seen_keys), seen_titles=list(seen_titles),
                                          now=NOW, window=timedelta(days=3))]


def test_seen_old_and_repeated_stories_are_dropped():
    known = story("Known story about a rocket", url="https://news.example/k?utm_source=x")
    assert packet.story_key(known) == packet.story_key(story("Other", url="https://www.news.example/k/"))
    assert fresh([known], seen_keys=[packet.story_key(known)]) == []
    assert fresh([story("Old", age_h=100)]) == []
    assert fresh([story("Starship booster caught at launch pad", url="https://news.example/1"),
                  story("Starship booster caught back at pad", url="https://news.example/2")]) \
        == ["Starship booster caught at launch pad"]
    assert fresh([story("Starship booster caught at pad")],
                 seen_titles=["Starship booster caught back at the launch pad"]) == []


def test_every_source_gets_a_place_near_the_top():
    found = {"a": [story(f"Alpha item {n} here", url=f"https://a.example/{n}") for n in range(20)],
             "b": [story("Beta one", url="https://b.example/1")]}
    picked = packet.fresh(found, seen_keys=set(), seen_titles=[], now=NOW, window=timedelta(days=3))
    assert picked[1].title == "Beta one"


# ---- the model's answer --------------------------------------------------------


STORIES = [story("Loop fails", summary="One of 2 loops failed on 1,200 missions."),
           story("Booster caught", url="https://news.example/b")]


def write(answer, reported=()):
    asked = []
    items, *_ = writer.write(lambda prompt: asked.append(prompt) or answer, topic=SPACE, stories=STORIES,
                            reported=list(reported))
    return items, asked[0]


def answer(*rows):
    return "```json\n" + json.dumps({"items": list(rows)}) + "\n```"


def test_links_and_sources_come_from_the_app_and_developments_lead():
    items, prompt = write(answer({"id": 1, "text": "One loop failed.", "update": False},
                                 {"id": 2, "text": "The booster was caught again.", "update": True}),
                          reported=["The booster was lost."])
    assert [i["text"] for i in items] == ["The booster was caught again.", "One loop failed."]
    assert items[0]["url"] == "https://news.example/b" and items[0]["update"]
    assert "- The booster was lost." in prompt and "[1] Example News, Jan 5: Loop fails" in prompt
    assert '{"items": [{"id": <story number>' in prompt and "{{" not in prompt


@pytest.mark.parametrize("text", [
    "Loop failed after 9 years.", "See https://evil.example now", "[click](x)", "", None])
def test_a_line_the_story_does_not_support_becomes_its_headline(text):
    items, _ = write(answer({"id": 1, "text": text}))
    assert items[0]["text"] == "Loop fails"


@pytest.mark.parametrize("line,kept", [
    ("Pope Rowan prayed for peace in Russia.", False),  # the story only says Pope
    ("The Pope, Francis, prayed for peace.", False),  # not the same as France
    ("Pope prayed as the Russian and Ukrainian truce held, the U.S. said.", True),
    ("The truce held. Pope prayed for peace.", True),
])
def test_a_name_the_story_never_gave_becomes_its_headline(line, kept):
    told = story("Pope prays for peace", summary="A truce between Russia and Ukraine held, the US and France said.")
    assert writer._line(line, told, [told]) == (line if kept else told.title)


@pytest.mark.parametrize("line,kept", [
    ("T.J. Watt made Steelers history in Week 16 loss to Panthers.", False),
    ("T.J. Watt made Steelers history in the loss.", False),
    ("T.J. Watt made Steelers history in Week 16 loss to Panthers, a proud night for Pittsburgh.", False),
    ("Watt criticized McCarthy after the Steelers lost to the Panthers in Week 16.", True),
    ("T.J. Watt Takes Shot at Mike McCarthy After Steelers Week 16 Loss to Panthers", True),
])
def test_a_line_that_is_another_storys_headline_becomes_its_own(line, kept):
    shot = story("T.J. Watt Takes Shot at Mike McCarthy After Steelers Week 16 Loss", source="HEAVY",
                 summary="The Pittsburgh linebacker criticized his coach after the loss to the Panthers.")
    history = story("T.J. Watt made Steelers history in Week 16 loss to Panthers", url="https://news.example/b")
    for stories in ([shot, history], [history, shot]):
        reply = json.dumps({"items": [{"id": stories.index(shot) + 1, "text": line}]})
        items, *_ = writer.write(lambda _: reply, topic=SPACE, stories=stories, reported=[])
        assert (items[0]["text"], items[0]["url"]) == (line if kept else shot.title, shot.url)


def test_numbers_from_the_story_are_kept():
    items, _ = write(answer({"id": 1, "text": "2 loops, 1200 missions."}))
    assert items[0]["text"] == "2 loops, 1200 missions."


@pytest.mark.parametrize("bad", ["", "I can't.", '{"items": 3}', '{"items": [{"id": 9, "text": "x"}]}', "{oops}"])
def test_an_unusable_answer_is_a_failure_not_an_empty_report(bad):
    with pytest.raises(writer.ReportFailed):
        write(bad)


def test_stories_left_out_are_the_ones_past_the_limit_and_those_the_model_lists():
    stories = [story(f"Story {n}", url=f"https://news.example/{n}") for n in range(1, 10)]

    def sorted_out(**more):
        rows = [{"id": n, "text": f"Story {n}"} for n in range(1, 7)]
        items, *rest = writer.write(lambda _: json.dumps({"items": rows, **more}), topic=SPACE, stories=stories, reported=[])
        assert len(items) == 5 and not any("story" in item for item in items)
        return [[one.title for one in stories] for stories in rest]

    def left_out(**more):
        return sorted_out(**more)[0]

    assert sorted_out(later=[8, 1, 8, 99, "7", True]) == [["Story 6", "Story 8"], ["Story 7", "Story 9"]], "none is lost"
    assert sorted_out(repeats=[7, 8], later=[9]) == [["Story 6", "Story 9"], []], "a repeat was mentioned"
    assert left_out(repeats=[8], later=[8, 9]) == ["Story 6", "Story 9"], "a repeat never counts as left out"
    assert left_out(repeats=[6, "9", 99], later=[9]) == ["Story 9"], "nor does one past the limit"
    assert left_out() == left_out(later=None) == ["Story 6"], "an edited prompt may not ask for them"


def test_a_short_report_is_filled_with_headlines_of_other_events():
    titles = ["Hawks beat Lions in overtime", "Hawks trade star guard", "Lions lose to Hawks in overtime", "Owls sign new coach",
              "Bears open stadium", "Wolves win cup"]
    stories = [story(title, url=f"https://news.example/{n}") for n, title in enumerate(titles)]

    def filled(count, **more):
        rows = [{"id": n, "text": ""} for n in range(1, count + 1)]
        items, *rest = writer.write(lambda _: json.dumps({"items": rows, **more}), topic=SPACE, stories=stories, reported=[])
        return [titles.index(item["text"]) + 1 for item in items if item.get("headline")], [
            [titles.index(one.title) + 1 for one in left] for left in rest]

    assert filled(1, later=[5]) == ([5, 2, 4, 6], [[], [3]]), "3 is the match already told"
    assert filled(2, repeats=[3, 4, 5, 6]) == ([], [[], []])
    assert filled(3) == ([], [[], [4, 5, 6]]), "long enough as it is"
    assert filled(0) == ([], [[], [1, 2, 3, 4, 5, 6]]), "the headlines page has its own words"


def test_one_name_does_not_fill_a_report_while_others_have_news():
    def report(names, picked, **more):
        """The names a report shows, when the model picked these stories; a headline it didn't write is in brackets."""
        stories = [replace(story(f"{chr(65 + n) * 5} {chr(75 + n) * 5} {n}", url=f"https://news.example/{n}"), name=name)
                   for n, name in enumerate(names.split())]
        rows = [{"id": n, "text": ""} for n in picked]
        items, left_out, unmentioned = writer.write(lambda _: json.dumps({"items": rows, **more}), topic=SPACE,
                                                    stories=stories, reported=[])
        by_url = {one.url: one.name for one in stories}
        told = [f"({by_url[item['url']]})" if item.get("headline") else by_url[item["url"]] for item in items]
        return " ".join(told), len(left_out)

    assert report("Hawks Hawks Hawks Hawks Owls Bears Wolves", [1, 2, 3, 4, 5]) == ("Hawks Hawks Owls (Bears) (Wolves)", 2)
    assert report("Hawks Hawks Hawks Owls Bears", [1, 2, 3]) == ("Hawks Hawks (Owls)", 1)
    assert report("Hawks Hawks Hawks Hawks", [1, 2, 3, 4]) == ("Hawks Hawks Hawks Hawks", 0), "nobody else has news"
    assert report("Hawks Hawks Hawks Owls Bears", [1]) == ("Hawks (Hawks) (Owls) (Bears) (Hawks)", 0)


def test_the_model_may_find_nothing_worth_telling():
    assert write(answer())[0] == []


# ---- what the app says ---------------------------------------------------------


def test_times_are_said_in_the_readers_zone():
    now = datetime(2026, 1, 5, 23, 30, tzinfo=UTC)
    assert writer.when(datetime(2026, 1, 6, 0, tzinfo=UTC), "America/New_York", now) == "at 7:00 PM"
    assert writer.when(datetime(2026, 1, 6, 12, tzinfo=UTC), "America/New_York", now) == "tomorrow at 7:00 AM"
    assert writer.when(datetime(2026, 1, 12, 12, tzinfo=UTC), "America/New_York", now) == "on Monday, January 12, at 7:00 AM"


def test_a_report_message_escapes_feed_text_and_names_what_is_missing():
    items = [{"text": "A *bold* [claim]", "source": "Example", "url": "https://news.example/a", "update": False}]
    said = writer.message(topic=SPACE, status="written", items=items, missing=["NASA"], answered=3, slot=NOW,
                          zone="UTC", next_at="tomorrow at 7:00 AM")
    assert r"A \*bold\* \[claim\]" in said
    assert "NASA's feed didn't answer today. This is from the other three." in said
    assert said.startswith("**Space, Monday, January 5**")


def test_a_thin_report_says_that_is_all_there_was():
    items = [{"text": f"Story {n}", "source": "Example", "url": "https://news.example/a"} for n in range(3)]
    def message(topic, n):
        return writer.message(topic=topic, status="written", items=items[:n], missing=[], answered=1, slot=NOW,
                              zone="UTC", next_at="tomorrow")
    said = {n: message(sources.typed("AI"), n) for n in (2, 3)}
    assert said[2].endswith("That's all I found worth telling from the last 24 hours.")
    assert "That's all" not in said[3]
    assert message(SPACE, 2).endswith("That's all I found worth telling."), "its feeds reach back days"


def test_headlines_in_a_short_report_are_labelled_in_the_chat():
    def message(n):
        items = [{"text": f"Story {i}", "source": "Example", "url": "https://news.example/a", **({"headline": True} if i else {})}
                 for i in range(n + 1)]
        return writer.message(topic=SPACE, status="written", items=items, missing=[], answered=1, slot=NOW, zone="UTC", next_at="tomorrow")

    assert message(2).endswith("- Story 0 [Example](https://news.example/a)\n\nMore headlines, not written up:\n\n"
                               "- Story 1 [Example](https://news.example/a)\n- Story 2 [Example](https://news.example/a)")
    assert "One more headline, not written up:" in message(1) and "That's all" not in message(1)


def test_a_message_without_news_only_says_what_is_known():
    def message(topic, status, told=True):
        return writer.message(topic=topic, status=status, items=[], missing=[], answered=0, slot=NOW, zone="UTC",
                              next_at="at 8:00 AM", told=told)

    ferrets = sources.typed("ferrets")
    assert message(ferrets, "no_sources") == (
        "I couldn't find any ferrets news just now. My search may have missed some, so I'll try again at 8:00 AM.")
    assert message(SPACE, "no_sources").startswith("I couldn't get today's news.")
    assert message(ferrets, "nothing_new").startswith("Nothing new in ferrets since your last report.")
    assert message(ferrets, "nothing_new", told=False).startswith("I found no ferrets news from the last 24 hours.")


def test_earlier_stories_are_never_said_to_be_new():
    item = {"text": "Christmas in orbit", "source": "Example", "url": "https://news.example/a", "earlier": True}

    def message(n, **more):
        return writer.message(topic=SPACE, status="nothing_new", items=[item] * n, missing=[], answered=4, slot=NOW,
                              zone="UTC", next_at="tomorrow at 7:00 AM", **more)

    assert message(1) == (
        "Nothing new in space since your last report. One earlier story that didn't make a report:\n\n"
        "- Christmas in orbit [Example](https://news.example/a)\n\nI'll check again tomorrow at 7:00 AM.")
    assert "A few earlier stories that didn't make a report:" in message(3)
    assert message(3, offer_weekly=True).endswith("once a week instead if you like.")
    hello = writer.hello(name="Rowan", topic=SPACE, status="nothing_new", next_at="at 7:00 AM", offer=None,
                         found=3, earlier=True)
    assert "Nothing new in space since your last report. The page has earlier stories" in hello


def test_no_sentence_doubles_news():
    for topic in (*TOPICS.values(), sources.typed("Good News")):
        for status in store.FINISHED:
            assert "news news" not in writer.hello(
                name="Rowan", topic=topic, status=status, next_at="at 7:00 AM", offer=None)
        assert "news news" not in writer.hello(
            name="Rowan", topic=topic, status="nothing_new", next_at="at 7:00 AM", offer=None, found=2)


@pytest.mark.parametrize("status", ["headlines", "nothing_new"])
def test_one_headline_is_never_said_to_be_several(status):
    item = {"text": "Christmas in orbit", "source": "Example", "url": "https://news.example/a"}

    def said(n):
        return (writer.message(topic=SPACE, status=status, items=[item] * n, missing=[], answered=4, slot=NOW, zone="UTC",
                               next_at="at 7:00 AM")
                + writer.hello(name="Rowan", topic=SPACE, status=status, next_at="at 7:00 AM", offer=None, found=n))

    assert "headlines" not in said(1) and "any of" not in said(1) and "one headline" in said(1)
    assert "the headlines I" in said(2) and "one headline" not in said(2)


# ---- when ----------------------------------------------------------------------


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
    assert news.about(story(title), label) is on


class Search:
    PROVIDER, REQUIRES_API_KEY = "stub", False

    def __init__(self, *answers, **by_name):
        self.answers, self.by_name, self.asked = list(answers), by_name, []

    def search_news(self, query, max_results, time_range):
        from llm_bawt.search.base import SearchError

        self.asked.append(query)
        answer = self.by_name.get(query, []) if self.by_name else self.answers.pop(0) if self.answers else []
        if answer is None:
            raise SearchError(self.PROVIDER, "down")
        return answer


def row(title, url="https://paper.example/a", date="2026-01-05T10:00:00+00:00", **raw):
    from llm_bawt.search.base import SearchResult
    from llm_bawt.search.recency import read_date

    return SearchResult(title, url, "", raw={"source": "Paper· via Yahoo News", **raw}, published=read_date(date))


@pytest.fixture
def look(monkeypatch):
    """``look(topic, feeds, *searches)`` with these feed stories and search clients."""
    news._kept.clear()

    def run(topic, feeds, *clients, ask=news.collect, model=None):
        monkeypatch.setattr(news, "_clients", lambda config: iter(clients))
        monkeypatch.setattr(news, "_feed_stories", lambda: feeds)
        return ask(None, sources.typed(topic), now=NOW, window=timedelta(hours=26), ask=model)

    yield run
    news._kept.clear()


def test_the_biggest_story_leads_and_nothing_old_undated_or_off_topic_gets_in(look):
    feeds = [story("AI poem wins prize", source="Wired", url="https://w.example/1"),
             story("Senate passes landmark AI chip export bill", source="BBC", url="https://b.example/1"),
             story("Old AI news", source="BBC", url="https://b.example/2", age_h=30),
             story("Football results", source="BBC", url="https://b.example/3")]
    found = look("AI news", feeds, Search([
        row("Chip export bill for AI clears Senate"), row("Undated AI", date=None),
        row("Recipe of the day"), row("AI", url="javascript:x")]))
    assert [(s.source, s.title) for s in found.stories] == [
        ("BBC", "Senate passes landmark AI chip export bill"), ("Wired", "AI poem wins prize"),
        ("Paper", "Chip export bill for AI clears Senate")]


def test_a_story_found_twice_counts_once(look):
    both = [row("Ferret shows return", url="https://paper.example/a?utm_source=x"), row("Ferret rescue opens", url="https://b.example/2")]
    found = look("ferrets", [story("Ferret shows return", source="BBC", url="https://paper.example/a")], Search(both, both))
    assert sorted((s.source, s.title) for s in found.stories) == [
        ("BBC", "Ferret shows return"), ("Paper", "Ferret rescue opens")]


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
    assert news._story(row(title, url=url)).title == kept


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


def test_a_short_report_is_filled_with_whole_headlines_first_and_no_line_ends_cut():
    stories = [story(title, url=f"https://news.example/{n}") for n, title in enumerate(
        ["Hawks beat Lions", "Owls sign…", "Bears open stadium", "Wolves win cup", "Foxes lose final", "Cubs hire scout"])]
    items, *_ = writer.write(lambda _: json.dumps({"items": [{"id": 1, "text": "Hawks beat the Li..."}], "later": [2]}),
                             topic=SPACE, stories=stories, reported=[])
    assert [item["text"] for item in items] == [
        "Hawks beat Lions", "Bears open stadium", "Wolves win cup", "Foxes lose final", "Cubs hire scout"]


def test_a_failed_search_passes_to_the_next(look):
    assert look("ferrets", [], Search(None, None), Search([row("Ferret shows return")])).stories


def test_an_empty_connected_search_passes_to_the_keyless_one(look):
    connected = Search()
    connected.REQUIRES_API_KEY = True
    assert look("ferrets", [], connected, Search([row("Ferret shows return")])).stories


@pytest.mark.parametrize("answers", [(), (None, None), ([], None)], ids=["empty", "failed", "both"])
def test_a_search_that_gave_nothing_never_says_there_is_no_news(look, answers):
    assert not look("ferrets", [], Search(*answers)).answered
    found = look("AI", [story("AI")], Search(*answers))
    assert found.answered and not found.searched, "the feeds had one, the search may have missed more"


def test_a_search_with_only_old_stories_did_answer(look):
    found = look("ferrets", [], Search([row("Ferrets", date="2026-01-01T10:00:00+00:00")]))
    assert found.answered and not found.stories


def test_starting_a_checked_topic_does_not_look_twice_unless_the_look_failed(look):
    def titles(*answers):
        return [s.title for s in look("ferrets", [], Search(*answers), ask=news.check).stories]

    assert titles(None, None) == [] == titles()
    assert titles([row("Ferrets")]) == ["Ferrets"] == titles([row("Other ferrets")])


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
    titles = [s.title for s in look(TEXAS, [], texas(), model=lambda _: "- Dallas Cowboys\n2. Houston Astros (MLB)").stories]
    assert sorted(titles) == ["Cowboys rule out two", "Cowboys sign a kicker", "Houston Astros trade a pitcher",
                              "Texas college sports budget grows"]
    assert titles.index("Houston Astros trade a pitcher") < 3, "the team with most stories doesn't take every place"


def test_every_part_of_a_topic_gets_a_turn_before_any_gets_a_second(look):
    """TASK-4724: a report on a state's sports had only its football teams."""
    def games(team, count):
        return [row(f"{team} game {n}", url=f"https://p.example/{team.split()[-1]}/{n}") for n in range(count)]

    search = Search(**{"Dallas Cowboys": games("Dallas Cowboys", 5), "Houston Texans": games("Houston Texans", 5),
                       "Dallas Mavericks": games("Dallas Mavericks", 2), "Dallas Stars": [
                           row("Late goal wins it", url="https://p.example/s", body="The Dallas Stars beat Utah.")]})
    listed = ("Football: Dallas Cowboys, and Houston Texans\n- **Basketball:** Dallas Mavericks (NBA, West), dallas cowboys\n"
              "Hockey: Dallas Stars, Inc.\nOther: none, None")
    found = look(TEXAS, [], search, model=lambda _: listed).stories
    assert search.asked[2:] == ["Dallas Cowboys", "Dallas Mavericks", "Dallas Stars", "Houston Texans"]
    assert [one.name for one in found[:5]] == [
        "Dallas Cowboys", "Dallas Mavericks", "Dallas Stars", "Houston Texans", "Dallas Mavericks"]
    assert len(found) == 13


def test_a_part_the_reader_typed_is_asked_about_on_its_own(look):
    """TASK-4724: a small model named no real college team until it was asked about college sports alone."""
    def model(prompt):
        if "Topic: Texas college sports" in prompt:
            return "Texas Longhorns: football, basketball\nDallas Cowboys: football\nHome teams: none"
        return "NONE" if "Topic: Texas pro sports" in prompt else "Football: Dallas Cowboys"

    search = texas(**{"Texas Longhorns": [row("Texas Longhorns win", url="https://p.example/l")]})
    found = look(TEXAS, [], search, model=model).stories
    assert search.asked[2:] == ["Texas Longhorns", "Dallas Cowboys"]
    assert "Texas Longhorns" in [one.name for one in found[:2]]


def test_a_long_formal_name_is_also_searched_the_way_headlines_say_it(look):
    search = Search(**{"Horned Frogs": [row("Horned Frogs win", url="https://p.example/h"),
                                        row("Frogs return to the pond", url="https://p.example/f")]})
    listed = "College: Texas Christian University Horned Frogs, Liberal Party of Texas"
    found = look("Texas sports", [], search, model=lambda _: listed).stories
    assert [(one.title, one.name) for one in found] == [
        ("Horned Frogs win", "Texas Christian University Horned Frogs")]
    assert search.asked[2:] == ["Texas Christian University Horned Frogs", "Horned Frogs", "Liberal Party of Texas"]


@pytest.mark.parametrize("label,parts", [
    (TEXAS, ["Texas pro sports", "Texas college sports"]),
    ("electric cars and batteries", ["electric cars", "electric batteries"]),
    ("football, hockey, and golf in Ohio", ["football in Ohio", "hockey in Ohio", "golf in Ohio"]),
    ("streaming TV and movies", ["streaming TV", "streaming movies"]),
    ("Dungeons and Dragons", []), ("home gardening", [])])
def test_the_parts_a_topic_lists(label, parts):
    assert news._typed_parts(label) == parts


def test_a_name_no_story_gives_in_full_finds_nothing(look):
    search = texas(**{"Dallas Reading Cowboys": [row("Cowboys sign a kicker"), row("Reading is fun")]})
    titles = [s.title for s in look(TEXAS, [], search, model=lambda _: "Dallas Reading Cowboys").stories]
    assert titles == ["Texas college sports budget grows"]


@pytest.mark.parametrize("answer", ["", "NONE", "Topic: Texas sports", "the local teams"])
def test_without_names_a_topic_is_searched_by_its_own_words(look, answer):
    search = texas()
    assert len(look(TEXAS, [], search, model=lambda _: answer).stories) == 3
    assert search.asked == [TEXAS, f"{TEXAS} news"]


def test_a_model_that_is_down_or_names_that_find_nothing_never_empty_a_topic(look):
    def down(_):
        raise TimeoutError

    plain = look(TEXAS, [], texas()).stories
    assert look(TEXAS, [], texas(), model=down).stories == plain
    only = Search(**{"home gardening": [row("Garden shows return to homes")]})
    assert look("home gardening", [], only, model=lambda _: "Example Seeds").stories


def test_names_are_asked_for_once_and_never_searched_on_a_paid_search(look):
    asked, paid, free = [], texas(), texas()
    paid.REQUIRES_API_KEY = True
    for _ in range(2):
        look(TEXAS, [], paid, free, model=lambda prompt: asked.append(prompt) or "Dallas Cowboys")
    assert len(asked) == 3 and TEXAS in asked[0], "the topic, then the two parts it lists"
    assert "Dallas Cowboys" not in paid.asked and free.asked == ["Dallas Cowboys"] * 2


def test_a_topic_its_own_words_fill_needs_no_names(look):
    feeds = [story(f"AI story {n}", url=f"https://news.example/{n}") for n in range(packet.MAX_OFFERED)]
    assert look("AI", feeds, Search(), model=lambda _: pytest.fail("asked")).stories


def test_one_word_of_a_topic_only_counts_when_it_is_the_telling_one(look):
    feeds = [story("Fire at a home", url="https://news.example/1"), story("Home prices rise", url="https://news.example/2")]
    search = Search([row("Crystals for your home", url="https://p.example/1"),
                     row("Gardening in the cold", url="https://p.example/2")])
    assert [s.title for s in look("home gardening", feeds, search).stories] == ["Gardening in the cold"]
