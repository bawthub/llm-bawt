"""TASK-4677: "past 24 hours" gives stories dated in the past 24 hours, and says so when there are none."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from llm_bawt.search import multi, recency
from llm_bawt.search.base import SearchError, SearchProvider, SearchResult
from llm_bawt.tools.executor import ToolExecutor
from llm_bawt.tools.parser import ToolCall

NOW = datetime(2026, 3, 10, 1, 0, tzinfo=UTC)


@pytest.mark.parametrize("query,topic", [
    ("AI news past 24 hours", "AI news"),
    ("AI news from the last 24 hours", "AI news"),
    ("latest AI news today", "AI news"),
    ("AI news March 9 2026", "AI news"),
    ("AI news March 9, 2026", "AI news"),
    ("AI news 2026-03-10", "AI news"),
    ("AI news March 2026", "AI news"),
    ("AI news today March 9th", "AI news"),
    # Words that are the topic, not the window.
    ("USA Today layoffs", "USA Today layoffs"),
    ("Last Week Tonight finale", "Last Week Tonight finale"),
    ("January 6 2021 trial", "January 6 2021 trial"),
    ("March Madness bracket", "March Madness bracket"),
    ("24 hours of Le Mans", "24 hours of Le Mans"),
    # Nothing left to search for.
    ("today", "today"),
])
def test_words_the_window_covers_are_left_out_of_the_search(query, topic):
    assert recency.topic_words(query, "d", NOW) == topic


@pytest.mark.parametrize("query,topic", [
    ("today's headlines", recency.HEADLINES), ("What are today's headlines?", recency.HEADLINES),
    ("top news stories today", recency.HEADLINES), ("breaking news", recency.HEADLINES),
    ("sports headlines today", "sports headlines"), ("US news", "US news"), ("what is new today", "what is new"),
])
def test_headlines_on_no_topic_search_for_the_main_stories(query, topic):
    assert recency.news_words(recency.topic_words(query, "d", NOW)) == topic


@pytest.mark.parametrize("value,date", [
    ("2026-03-09T23:34:58", datetime(2026, 3, 9, 23, 34, 58, tzinfo=UTC)),
    ("2026-03-09T18:00:00-05:00", datetime(2026, 3, 9, 23, tzinfo=UTC)),
    ("Mon, 09 Mar 2026 23:00:00 GMT", datetime(2026, 3, 9, 23, tzinfo=UTC)),
    ("soon", None), ("", None), (None, None), (5, None), ("99999999999999 days ago", None),
])
def test_dates_are_read_as_utc(value, date):
    assert recency.read_date(value) == date


@pytest.mark.parametrize("value,hours", [("8hoursago ·", 8), ("3 hours ago", 3), ("1 day ago", 24), ("an hour ago", 1)])
def test_a_relative_date_counts_back_from_now(value, hours):
    age = datetime.now(UTC) - recency.read_date(value)
    assert abs(age - timedelta(hours=hours)) < timedelta(seconds=5)


@pytest.mark.parametrize("value,letter", [("day", "d"), ("D", "d"), ("week", "w"), ("m", "m"), (None, None), ("", None)])
def test_a_window_has_a_name_and_a_letter(value, letter):
    assert recency.time_range(value) == letter


def test_an_unknown_window_is_refused():
    with pytest.raises(ValueError, match="day, week or month"):
        recency.time_range("fortnight")


def story(name: str, hours: float | None) -> SearchResult:
    return SearchResult(name, f"https://{name}.example", "s",
                        published=None if hours is None else datetime.now(UTC) - timedelta(hours=hours))


@pytest.fixture
def found(monkeypatch):
    """Each provider's news, or its error; ``asked`` records the searches."""
    news: dict[SearchProvider, list[SearchResult] | Exception] = {}
    asked: list[tuple[SearchProvider, str, str, int]] = []

    class Client:
        def __init__(self, provider):
            self.provider = provider

        def search(self, query, max_results):
            raise AssertionError("a window needs the news search")

        def search_news(self, query, max_results, time_range):
            asked.append((self.provider, query, time_range, max_results))
            if isinstance(news[self.provider], Exception):
                raise news[self.provider]
            return news[self.provider]

    monkeypatch.setattr(multi, "available_providers",
                        lambda config: [p for p in news if p is not SearchProvider.DUCKDUCKGO] or list(news))
    monkeypatch.setattr(multi, "is_search_available", lambda provider=None: provider in news)
    monkeypatch.setattr(multi, "get_search_client", lambda config, provider, **_: Client(provider))
    return SimpleNamespace(news=news, asked=asked)


def web_search(**arguments) -> dict:
    from llm_bawt.mcp_server import search_tools

    return asyncio.run(search_tools.web_search("AI news past 24 hours", depth="quick", **arguments))


def test_a_day_window_drops_older_stories_and_puts_the_newest_first(found):
    found.news[SearchProvider.BRAVE] = [story("undated", None), story("over", 24.2), story("ten", 10), story("two", 2)]
    found.news[SearchProvider.TAVILY] = [story("five", 5)]
    answer = web_search(recency="day")

    assert [r["title"] for r in answer["results"]] == ["two", "five", "ten", "undated"]
    assert answer["results"][-1]["published"] == "undated"
    assert datetime.fromisoformat(answer["results"][0]["published"]).tzinfo is not None
    assert (SearchProvider.BRAVE, "AI news", "d", recency.FETCH) in found.asked


def test_max_results_keeps_each_providers_best_recent_ones(found):
    found.news[SearchProvider.BRAVE] = [story("old", 30), story("best", 9), story("next", 3), story("last", 1)]
    assert [r["title"] for r in web_search(recency="day", max_results=2)["results"]] == ["next", "best"]


def test_nothing_recent_is_said_and_is_not_an_error(found):
    found.news[SearchProvider.BRAVE] = [story("old", 30)]
    answer = web_search(recency="day")

    assert answer["results"] == [] and "error" not in answer
    assert "Nothing from the past day" in answer["note"]


def test_the_keyless_search_stands_in_for_a_failed_one(found):
    found.news.update({SearchProvider.BRAVE: SearchError(SearchProvider.BRAVE, "over quota"),
                       SearchProvider.DUCKDUCKGO: [story("free", 1)]})
    answer = web_search(recency="day")

    assert [r["title"] for r in answer["results"]] == ["free"]
    assert "brave failed" in answer["note"]


@pytest.mark.parametrize("arguments,window", [
    ({"type": "web", "time_range": "d"}, "d"), ({"type": "news"}, "w"), ({"type": "web", "recency": "day"}, "d")])
def test_the_chat_bots_own_search_has_the_same_window(found, arguments, window):
    found.news[SearchProvider.BRAVE] = [story("ancient", 24 * 40), story("fresh", 2), story("undated", None)]
    result = ToolExecutor(user_id="u", config=SimpleNamespace()).execute(
        ToolCall(name="search", arguments={"query": "AI news today", "depth": "quick", **arguments}, raw_text=""))

    assert "fresh.example" in result and "ancient" not in result
    assert "Published: 20" in result and "Published: undated" in result
    assert found.asked == [(SearchProvider.BRAVE, "AI news", window, recency.FETCH)]


def test_the_chat_bots_own_search_says_when_nothing_is_recent(found):
    found.news[SearchProvider.BRAVE] = [story("old", 30)]
    result = ToolExecutor(user_id="u", config=SimpleNamespace()).execute(
        ToolCall(name="search", arguments={"query": "AI", "type": "news", "time_range": "d", "depth": "quick"}, raw_text=""))
    assert "Nothing from the past day" in result and "old.example" not in result


def test_reddit_news_is_its_recent_posts(monkeypatch):
    from llm_bawt.search.reddit_client import RedditSearchClient

    client, asked = RedditSearchClient("id", "secret"), []
    monkeypatch.setattr(client, "search_reddit", lambda **kw: asked.append(kw) or [])
    client.search_news("AI", max_results=3, time_range="d")
    assert asked == [{"query": "AI", "max_results": 3, "time_range": "d"}]
