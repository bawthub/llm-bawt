"""TASK-4679, TASK-4683: one question to every source, or one of them; pages read, exact quotes back."""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from llm_bawt.integrations.web_fetch.client import WebFetchError
from llm_bawt.recall.contracts import RecallError
from llm_bawt.search import deep, recency
from llm_bawt.search.base import SearchError, SearchProvider, SearchResult
from llm_bawt.search.factory import PROVIDERS
from llm_bawt.search.multi import SearchOutcome, _kind
from llm_bawt.search.settings import SearchSettings
from llm_bawt.search.sources import Filters

P = SearchProvider
CONFIG = SimpleNamespace()
NOW = datetime.now(UTC)


def _result(url: str, *, age_h: float | None = None, title: str = "", snippet: str = "A short preview.",
            popularity: int | None = None) -> SearchResult:
    return SearchResult(title=title or f"Title of {url}", url=url, snippet=snippet, popularity=popularity,
                        published=None if age_h is None else NOW - timedelta(hours=age_h))


@pytest.fixture
def world(monkeypatch):
    """Every source, page and model step, faked. ``asked`` and ``steps`` record what was used."""
    w = SimpleNamespace(general=[P.BRAVE], news=[], x=False, settings=SearchSettings(), found={}, pages={},
                        asked=[], opened=[], steps={}, prompts={})

    async def search(config, query, *, providers, max_results, time_range, filters):
        provider = providers[0]
        w.asked.append((provider, query, time_range, filters))
        answer = w.found.get(provider, [])
        if isinstance(answer, SearchError):
            return SearchOutcome(errors={provider.value: str(answer)})
        if answer == "hangs":
            await asyncio.sleep(30)
        return SearchOutcome(results=[SearchResult(**{**vars(one), "source": provider, "kind": _kind(provider, time_range, filters)}) for one in answer],
                             providers=[provider.value])

    def open_page(url):
        w.opened.append(url)
        page = w.pages.get(url)
        if page is None:
            raise WebFetchError("no")
        return page

    async def complete(step, system, prompt, max_tokens):
        w.prompts[step] = json.loads(prompt)
        reply = w.steps.get(step, {"searches": []})
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)

    monkeypatch.setattr(deep, "search_all_detailed", search)
    monkeypatch.setattr(deep, "search_settings", lambda config: w.settings)
    monkeypatch.setattr(deep, "general_providers", lambda config: list(w.general))
    monkeypatch.setattr(deep, "able_providers", lambda config: [*w.general, *w.news, *([P.X] if w.x else [])])
    monkeypatch.setattr(deep, "source_providers", lambda config, source: [
        provider for provider in deep.able_providers(config) if source in PROVIDERS[provider].sources])
    monkeypatch.setattr(deep, "duckduckgo_on", lambda config: False)
    monkeypatch.setattr("llm_bawt.integrations.web_fetch.public_page.open_public_page", open_page)
    monkeypatch.setattr("llm_bawt.prompts.text.prompt_text", lambda key, bot_id=None, **_: key)
    w.ask = lambda question, **options: asyncio.run(deep.deep_search(CONFIG, question, complete=complete, **options))
    return w


def _page(url: str, text: str, published: str = "", transcript: bool = False) -> SimpleNamespace:
    return SimpleNamespace(url=url, text=text, published=published, sparse=False, transcript=transcript)


def test_the_bot_gets_exact_quotes_from_pages_and_nothing_else(world):
    world.found[P.BRAVE] = [_result("https://a.example/1"), _result("https://b.example/2")]
    world.pages["https://a.example/1"] = _page(
        "https://a.example/1", "The battery lasted eleven hours in our test.\nSubscribe to our newsletter.")
    world.steps["sort"] = {"findings": [
        {"id": "s1", "quote": "The battery lasted eleven hours in our test."},
        {"id": "s1", "quote": "The battery lasted nineteen hours."},
        {"id": "s9", "quote": "The battery lasted eleven hours in our test."},
    ], "missing": ["the price"]}

    said = world.ask("how long does the battery last").to_dict("q")

    assert [(one["url"], one["snippet"], one["source"]) for one in said["results"]] == [
        ("https://a.example/1", "The battery lasted eleven hours in our test.", "web")]
    assert said["not_found"] == ["the price"] and said["pages_read"] == 1 and said["providers"] == ["brave"]
    assert "note" not in said and "error" not in said and "newsletter" not in json.dumps(said)


@pytest.mark.parametrize("reply", [
    RecallError("model_unavailable"), "not json", "[]",
    {"findings": [{"id": "s1", "quote": "Words that are nowhere in it."}], "missing": []},
], ids=["down", "prose", "wrong shape", "invented"])
def test_a_failed_sort_gives_plain_results_and_says_so(world, reply):
    world.found[P.BRAVE] = [_result("https://a.example/1")]
    world.steps["sort"] = reply
    outcome = world.ask("anything")
    assert [one.url for one in outcome.results] == ["https://a.example/1"]
    assert "unsorted" in outcome.note


def test_nothing_that_answers_is_not_a_failure(world):
    world.found[P.BRAVE] = [_result("https://a.example/1")]
    world.steps["sort"] = {"findings": [], "missing": ["all of it"]}
    outcome = world.ask("anything")
    assert outcome.results == [] and outcome.problem is None and "Nothing found answers" in outcome.note


def test_a_failed_plan_still_searches_the_question(world):
    world.steps["plan"] = RecallError("timeout")
    world.found[P.BRAVE] = [_result("https://a.example/1")]
    world.steps["sort"] = {"findings": [{"id": "s1", "quote": "A short preview."}], "missing": []}
    assert world.ask("tea kettles").results
    assert [query for _, query, *_ in world.asked] == ["tea kettles"]


def test_a_page_dated_outside_the_window_is_dropped(world):
    old = (NOW - timedelta(days=9)).isoformat()
    world.found[P.BRAVE] = [_result("https://a.example/1", age_h=2, title="Robots march in town"),
                            _result("https://b.example/2", age_h=3, title="Chip prices fall again")]
    world.pages = {"https://a.example/1": _page("https://a.example/1", "Old story told again.", old),
                   "https://b.example/2": _page("https://b.example/2", "Fresh story here today.")}
    world.steps["sort"] = {"findings": [{"id": "s1", "quote": "Fresh story here today."}], "missing": []}
    outcome = world.ask("AI news past 24 hours")
    assert outcome.window == "d"
    assert [source["text"] for source in world.prompts["sort"]["untrusted_sources"]] == ["Fresh story here today."]
    assert [one.url for one in outcome.results] == ["https://b.example/2"]


def test_a_slow_source_is_left_behind_and_named(world, monkeypatch):
    monkeypatch.setattr(deep, "SEARCH_S", 0.2)
    world.general = [P.BRAVE, P.TAVILY]
    world.found = {P.BRAVE: [_result("https://a.example/1")], P.TAVILY: "hangs"}
    world.steps["sort"] = {"findings": [{"id": "s1", "quote": "A short preview."}], "missing": []}
    outcome = world.ask("anything")
    assert outcome.results and outcome.errors == {"tavily": "Tavily took too long."}


def test_duckduckgo_answers_when_every_other_source_fails(world):
    world.found = {P.BRAVE: SearchError(P.BRAVE, "rate limited"), P.DUCKDUCKGO: [_result("https://a.example/1")]}
    world.steps["sort"] = {"findings": [{"id": "s1", "quote": "A short preview."}], "missing": []}
    outcome = world.ask("anything")
    assert outcome.sources == {"duckduckgo": 1} and list(outcome.errors) == ["brave"]


def test_when_nothing_can_be_searched_it_is_an_error(world):
    world.found = {P.BRAVE: SearchError(P.BRAVE, "rate limited"), P.DUCKDUCKGO: SearchError(P.DUCKDUCKGO, "offline")}
    said = world.ask("anything").to_dict("q")
    assert "couldn't check" in said["error"] and "offline" in said["error"] and "sort" not in world.prompts


@pytest.mark.parametrize("reddit_key, expected", [
    (False, (P.BRAVE, "kettle experience", None, Filters(within="reddit.com"))),
    (True, (P.REDDIT, "kettle experience", None, Filters())),
])
def test_opinions_come_from_reddit_with_or_without_a_key(world, reddit_key, expected):
    world.general += [P.REDDIT] if reddit_key else []
    world.steps["plan"] = {"searches": [{"query": "kettle experience", "where": "reddit"}]}
    world.ask("which kettle should I buy")
    assert expected in world.asked


@pytest.mark.parametrize("question, x_mode, asks", [
    ("what are people on Twitter saying about kettles", "asked", True),
    ("what are people on Twitter saying about kettles", "off", False),
    ("AI news past 24 hours", "asked", False),
    ("AI news past 24 hours", "news", True),
    ("which kettle should I buy", "news", False),
])
def test_x_is_paid_so_it_is_only_asked_as_the_setting_says(world, question, x_mode, asks):
    world.x, world.settings = True, SearchSettings(x_mode=x_mode)
    world.ask(question)
    assert (P.X in [provider for provider, *_ in world.asked]) is asks


def test_reddit_posts_are_offered_ahead_of_other_previews_and_empty_ones_are_not(world):
    world.found[P.BRAVE] = [_result("https://a.example/1")] + [
        _result(f"https://www.reddit.com/r/x/{n}", snippet="It died after a month.") for n in range(7)] + [
        _result("https://www.reddit.com/r/x/9", snippet="The site owner hides the web page description.")]
    world.steps["sort"] = {"findings": [{"id": "s1", "quote": "It died after a month."}], "missing": []}
    outcome = world.ask("which kettle should I buy")
    offered = [source["site"] for source in world.prompts["sort"]["untrusted_sources"]]
    assert offered == ["reddit.com"] * deep.MAX_REDDIT + ["a.example"]
    assert outcome.results[0].url.startswith("https://www.reddit.com/")


def test_a_named_source_is_the_only_one_asked_and_keeps_its_filters(world):
    world.general = [P.BRAVE, P.REDDIT, P.YOUTUBE]
    world.found[P.REDDIT] = [_result("https://www.reddit.com/r/tea/1", popularity=5),
                             _result("https://www.reddit.com/r/tea/2", snippet="It died in a month.", popularity=90)]
    world.steps["plan"] = {"searches": [{"query": "kettle broke", "where": "web"}]}
    world.steps["sort"] = {"findings": [{"id": "s1", "quote": "A short preview."},
                                        {"id": "s2", "quote": "It died in a month."}], "missing": []}
    filters = Filters(source="reddit", within="tea", sort="popular")
    outcome = world.ask("which kettle should I buy today", filters=filters)
    assert world.prompts["plan"]["sources"] == ["reddit"]
    assert world.asked == [(P.REDDIT, "which kettle should I buy today", None, filters),
                           (P.REDDIT, "kettle broke", None, filters)], "no window is guessed for a named source"
    assert [one.popularity for one in outcome.results] == [90, 5]


@pytest.mark.parametrize("source", ["reddit", "x", "youtube"])
def test_a_named_source_that_fails_is_never_stood_in_for(world, source):
    world.general, world.x = [P.BRAVE, P.REDDIT, P.YOUTUBE], True
    world.found = {provider: SearchError(provider, "down") for provider in (P.REDDIT, P.X, P.YOUTUBE)}
    said = world.ask("kettles", filters=Filters(source=source)).to_dict("q")
    assert said["results"] == [] and list(said["errors"]) == [source] and "down" in said["error"]
    assert {provider.value for provider, *_ in world.asked} == {source}


def test_x_is_never_searched_for_a_plan(world):
    world.x = True
    world.found[P.X] = [_result("https://x.com/i/status/1")]
    world.ask("from:nasa launch", filters=Filters(source="x"))
    assert "plan" not in world.prompts and len(world.asked) == 1 and world.opened == []


def test_a_video_is_quoted_from_its_transcript_and_one_without_says_so(world):
    heard, silent = "https://www.youtube.com/watch?v=aaaaaaaaaaa", "https://www.youtube.com/watch?v=bbbbbbbbbbb"
    world.general = [P.YOUTUBE]
    world.found[P.YOUTUBE] = [_result(heard, title="Boiling water fast"), _result(silent, title="Tea at home")]
    world.pages = {heard: _page(heard, "So the copper one won.", transcript=True),
                   silent: _page(silent, "All the links are below.")}
    world.steps["sort"] = {"findings": [{"id": "s1", "quote": "So the copper one won."},
                                        {"id": "s2", "quote": "All the links are below."}], "missing": []}
    first, second = world.ask("kettles", filters=Filters(source="youtube")).to_dict("q")["results"]
    assert first["source"] == "youtube" and "note" not in first
    assert second["note"] == deep._NOT_HEARD


def test_page_limits_hold(world):
    world.found[P.BRAVE] = [_result(f"https://{site}.example/{n}", title=f"{site} {n}")
                            for n in range(3) for site in "abcdef"] + [_result("https://www.reddit.com/r/x/1")]
    world.steps["sort"] = {"findings": [], "missing": []}
    world.ask("anything")
    assert len(world.opened) == deep.MAX_PAGES
    assert not any("reddit" in url for url in world.opened)
    assert all(sum(f"//{site}." in url for url in world.opened) <= deep.MAX_PAGES_PER_SITE for site in "abcdef")


def test_the_reading_and_the_answer_stay_inside_their_budgets(world):
    long = "\n".join(f"Kettle fact number {n} says that this kettle boils water in {n} seconds flat every time."
                     for n in range(400))
    world.found[P.BRAVE] = [_result(f"https://site{n}.example/", title=f"story{n} about{n} thing{n}") for n in range(20)]
    world.pages = {f"https://site{n}.example/": _page("", long) for n in range(20)}
    line = "Kettle fact number 0 says that this kettle boils water in 0 seconds flat every time."
    world.steps["sort"] = {"findings": [{"id": f"s{n}", "quote": line} for n in range(1, 9)] * 9, "missing": ["x" * 900]}
    outcome = world.ask("kettle seconds")
    assert deep.tokens(json.dumps(world.prompts["sort"])) <= deep.MAX_SORT_TOKENS * 1.1
    assert deep.tokens(json.dumps(outcome.to_dict("kettle seconds"))) < deep.MAX_OUTPUT_TOKENS + 400


def test_passages_keep_what_the_question_is_about():
    filler = "\n".join(f"Unrelated paragraph {n} about gardening and the weather, going on for a while." for n in range(200))
    said = deep.passages(f"{filler}\nThe kettle switch failed after two months of daily use, the owner wrote.", "kettle switch")
    assert "The kettle switch failed after two months" in said and deep._GAP in said
    assert deep.tokens(said) <= deep.PAGE_TOKENS + 50


@pytest.mark.parametrize("question, window", [
    ("AI news past 24 hours", "d"), ("news from the last hour", "d"), ("last 3 days in AI", "w"),
    ("what changed in the past month", "m"), ("past 6 months of rate cuts", "y"),
    ("what happened today", "d"), ("latest AI news", "w"), ("news this week", "w"),
    ("weather today", None), ("latest iPhone price", None), ("which kettle should I buy", None),
])
def test_the_window_a_question_names(question, window):
    assert recency.asked_for(question) == window


def test_a_page_quoted_twice_is_one_result():
    page = "The ship left port on Monday morning. Nobody was hurt. It carried nine hundred tons of grain."
    candidates = [deep.Candidate(_result("https://a.example/ship", snippet=page), page=page)]
    quotes = ["The ship left port on Monday morning.", "It carried nine hundred tons of grain.", "Nobody was hurt."]
    kept = deep._grounded([{"id": "s1", "quote": quote} for quote in quotes], candidates)
    assert [result.url for result in kept] == ["https://a.example/ship"]
    assert quotes[0] in kept[0].snippet and quotes[1] in kept[0].snippet
    assert kept[0].snippet.count(deep._GAP) == deep.MAX_PER_SOURCE - 1


def test_feeds_that_all_stay_silent_are_a_failure_and_a_quick_one_is_enough(monkeypatch):
    from llm_bawt.search.news_clients import FeedsClient
    from llm_bawt.topic_reports import feeds
    from llm_bawt.topic_reports.sources import Story

    monkeypatch.setattr(feeds, "read", lambda **_: {})
    with pytest.raises(SearchError):
        FeedsClient().find("harbor strike")
    now = datetime.now(UTC)
    stories = [Story("Wire", "Harbor strike enters second week", "", "https://wire.example/strike", now),
               Story("Wire", "A new recipe for soup", "", "https://wire.example/soup", now)]
    monkeypatch.setattr(feeds, "read", lambda **_: {"wire": stories})
    assert [result.url for result in FeedsClient().find("harbor strike")] == ["https://wire.example/strike"]
