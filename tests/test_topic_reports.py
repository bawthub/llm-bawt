"""TASK-4073: what a topic report may say, and where it comes from."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from llm_bawt.topic_reports import packet, sources, store, writer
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
    items = writer.write(lambda prompt: asked.append(prompt) or answer, topic=SPACE, stories=STORIES,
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
    assert '{"items": [{"id": 3' in prompt and "{{" not in prompt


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
    assert writer._line(line, told) == (line if kept else told.title)


def test_numbers_from_the_story_are_kept():
    items, _ = write(answer({"id": 1, "text": "2 loops, 1200 missions."}))
    assert items[0]["text"] == "2 loops, 1200 missions."


@pytest.mark.parametrize("bad", ["", "I can't.", '{"items": 3}', '{"items": [{"id": 9, "text": "x"}]}', "{oops}"])
def test_an_unusable_answer_is_a_failure_not_an_empty_report(bad):
    with pytest.raises(writer.ReportFailed):
        write(bad)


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


def test_no_sentence_doubles_news():
    for topic in TOPICS.values():
        for status in store.FINISHED:
            assert "news news" not in writer.hello(
                name="Rowan", topic=topic, status=status, next_at="at 7:00 AM", offer=None)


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


@pytest.mark.parametrize("choice", [("gossip", "07:00", "UTC"), ("space", "7:00", "UTC"), ("space", "25:00", "UTC"),
                                    ("space", "07:00", "Mars/Base"), ("space", "07:00", "../etc")])
def test_a_choice_that_cannot_work_is_refused(choice):
    with pytest.raises(store.WatchError):
        store.check_choice(*choice)
