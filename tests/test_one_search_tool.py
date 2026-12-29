"""TASK-4683: one search tool that offers only what is connected, and what it asks each source."""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from llm_bawt.integrations import x_api
from llm_bawt.search import factory, multi, settings, tool, youtube_client
from llm_bawt.search.base import SearchError, SearchProvider, SearchResult
from llm_bawt.search.credentials import SearchKey
from llm_bawt.search.news_clients import x_query
from llm_bawt.search.settings import SearchSettings
from llm_bawt.search.sources import SOURCES, Filters

P = SearchProvider


class Rows(dict):
    """The settings table, global scope only."""

    def __bool__(self):
        return True

    def get_value(self, _scope, _id, key, default=None):
        return self.get(key, default)

    def set_value(self, _scope, _id, key, value):
        self[key] = value

    def get_scope_settings(self, _scope, _id):
        return dict(self)


@pytest.fixture
def world(monkeypatch):
    """An installation: ``keys`` are its connected providers, ``rows`` its settings, ``found`` what each source has."""
    w = SimpleNamespace(keys=set(), rows=Rows(), found={}, asked=[], config=SimpleNamespace())
    monkeypatch.setattr(settings, "_store", lambda config: w.rows)
    monkeypatch.setattr(settings, "_noted", {})
    for module in (factory, multi):
        monkeypatch.setattr(module, "is_search_available", lambda provider=None: True)

    class Client:
        def __init__(self, provider):
            self.provider = provider

        def find(self, query, *, max_results, time_range, filters):
            w.asked.append((self.provider, query, max_results, time_range, filters))
            found = w.found.get(self.provider, [])
            if isinstance(found, Exception):
                raise found
            return list(found)

    for provider, about in factory.PROVIDERS.items():
        credentials = about.credentials and (
            lambda config, p=provider: SearchKey(value="k" if p in w.keys else None, problem="not_connected"))
        monkeypatch.setitem(factory.PROVIDERS, provider, about._replace(
            credentials=credentials, build=lambda config, creds, max_results, p=provider: Client(p)))
    monkeypatch.setattr("llm_bawt.utils.config.config", w.config)
    return w


def _set(world, **choices):
    world.rows[settings.SETTING_KEY] = SearchSettings(**choices).stored()


def _search(query="kettles", **arguments) -> dict:
    from llm_bawt.mcp_server.search_tools import web_search

    return asyncio.run(web_search(query, **{"depth": "quick", **arguments}))


# ---- what is offered -----------------------------------------------------------


def test_only_connected_sources_are_offered_with_only_their_options(world):
    description, fields = tool.listing(world.config)
    assert fields["source"]["enum"] == ["web", "news", "youtube"]
    assert "output" not in fields and "reddit" not in json.dumps(fields) + description
    assert "views (youtube)" in fields["min_popularity"]["description"]

    world.keys |= {P.REDDIT, P.X}
    description, fields = tool.listing(world.config)
    assert fields["source"]["enum"] == list(SOURCES)
    assert "x: paid" in fields["source"]["description"] and fields["output"]["enum"] == ["results", "counts"]

    _set(world, x_mode="off", off=frozenset({"reddit", "youtube"}))
    _, fields = tool.listing(world.config)
    assert fields["source"]["enum"] == ["web", "news"]
    assert "min_popularity" not in fields and fields["sort"]["enum"] == ["relevance", "newest"]


def test_the_same_connections_give_the_same_words(world):
    world.keys |= {P.X, P.BRAVE}
    before = tool.listing(world.config)
    world.keys |= {P.TAVILY}  # another web provider is not another source
    assert tool.listing(world.config) == before


def test_a_refused_key_is_not_connected_until_a_new_one_is_saved(world):
    world.keys |= {P.X}
    world.found[P.X] = SearchError(P.X, "X rejected the token.", rejected=True)
    assert "rejected" in _search(source="x")["error"]
    assert "x" not in factory.connected_sources(world.config)
    assert "can't be searched here" in _search(source="x")["error"] and len(world.asked) == 1

    settings.sources_changed(world.config, "x")
    assert "x" in factory.connected_sources(world.config)
    _search(source="x")
    assert "x" not in factory.connected_sources(world.config), "the new key was refused too"


def test_any_other_failure_leaves_a_source_connected(world):
    world.keys |= {P.X}
    world.found[P.X] = SearchError(P.X, "rate limited", 429)
    _search(source="x")
    assert "x" in factory.connected_sources(world.config)


def test_the_catalog_publishes_the_listing_and_drops_the_old_names(world):
    from llm_bawt.mcp_server.search_tools import mcp

    world.keys |= {P.REDDIT}

    def listed():
        return {one.name: one for one in asyncio.run(mcp.list_tools())}

    tools = listed()
    assert tools["web_search"].input_schema["properties"]["source"]["enum"] == ["web", "news", "reddit", "youtube"]
    assert tools["web_search"].input_schema["required"] == ["query"]
    assert not {"x_search", "x_counts", "search", "news_search", "reddit_search"} & set(tools)
    world.keys.clear()
    assert "reddit" not in json.dumps(listed()["web_search"].input_schema)


# ---- what is refused -----------------------------------------------------------


@pytest.mark.parametrize("arguments, said", [
    ({"source": "bing"}, "'bing' can't be searched here. Available: web, news, reddit, x, youtube."),
    ({"source": "x", "recency": "month"}, "x can't go back a month"),
    ({"source": "web", "sort": "popular"}, "web can't be sorted by popular"),
    ({"source": "news", "min_popularity": 5}, "no popularity"),
    ({"source": "reddit", "output": "counts"}, "Only x can"),
    ({"within": "bbc.com"}, "within needs a source"),
    ({"min_popularity": 5}, "min_popularity needs a source"),
    ({"output": "counts"}, "output=counts needs a source"),
])
def test_what_a_source_cannot_do_is_said_before_anything_is_searched(world, arguments, said):
    world.keys |= {P.REDDIT, P.X}
    answer = _search(**arguments)
    assert said in answer["error"] and answer["results"] == [] and world.asked == []


# ---- what is asked and returned ------------------------------------------------


def test_a_named_source_gets_its_filters_and_one_plain_shape_comes_back(world):
    world.keys |= {P.REDDIT, P.BRAVE}
    now = datetime.now(UTC)
    world.found[P.REDDIT] = [
        SearchResult("few", "https://r.example/1", "s", popularity=3, published=now),
        SearchResult("old", "https://r.example/2", "s", popularity=99, published=now - timedelta(days=9)),
        SearchResult("good", "https://r.example/3", "s", popularity=40, author="u/a", published=now),
        SearchResult("best", "https://r.example/4", "s", popularity=70, published=now)]
    answer = _search(source="reddit", within="tea", recency="week", sort="popular", min_popularity=10)
    assert [provider for provider, *_ in world.asked] == [P.REDDIT]
    assert world.asked[0][4] == Filters("reddit", "tea", "popular", 10)
    assert [one["title"] for one in answer["results"]] == ["best", "good"]
    assert answer["results"][1] == {
        "title": "good", "url": "https://r.example/3", "snippet": "s", "source": "reddit", "author": "u/a",
        "published": now.isoformat(timespec="minutes"), "popularity": "40 upvotes"}


def test_leaving_out_the_source_never_asks_a_paid_one(world):
    world.keys |= {P.BRAVE, P.REDDIT, P.X}
    _search()
    assert {provider for provider, *_ in world.asked} == {P.BRAVE, P.REDDIT, P.YOUTUBE}


def test_x_is_never_asked_for_more_than_was_wanted(world):
    world.keys |= {P.X}
    _search(source="x", recency="day", sort="newest", max_results=12)
    assert [asked[2] for asked in world.asked] == [12]


def test_counts_give_posts_over_time(world, monkeypatch):
    world.keys |= {P.X}
    seen = {}
    monkeypatch.setattr(x_api, "recent_counts", lambda config, query, **options: seen.update(options, query=query)
                        or {"total": 5, "peaks": [], "buckets": []})
    answer = _search("kettle", source="x", output="counts", recency="day", within="@nasa")
    assert answer["total"] == 5 and seen["granularity"] == "hour" and seen["since"] is not None
    assert seen["query"] == "kettle from:nasa -is:retweet"

    def refuse(*_args, **_options):
        raise x_api.XApiError("unauthorized", "X rejected the token.")

    monkeypatch.setattr(x_api, "recent_counts", refuse)
    assert _search("kettle", source="x", output="counts")["error"] == "X rejected the token."
    assert "x" not in factory.connected_sources(world.config)


@pytest.mark.parametrize("query, filters, sent", [
    ("from:nasa (launch OR landing)", Filters("x"), "from:nasa (launch OR landing) -is:retweet"),
    ("kettle recall", Filters("x", within="@nasa", min_popularity=50), "kettle recall from:nasa min_likes:50 -is:retweet"),
    ("nasa is:retweet", Filters("x"), "nasa is:retweet"),
])
def test_an_x_search_goes_as_written(query, filters, sent):
    assert x_query(query, filters) == sent


def test_a_sentence_becomes_its_topic_on_x():
    said = x_query("what are people on Twitter saying about the new electric kettles", Filters("x")).split()
    assert "kettles" in said and "twitter" not in [word.lower() for word in said] and len(said) <= 7


def test_an_impossible_account_is_refused():
    with pytest.raises(SearchError, match="isn't an X account name"):
        x_query("q", Filters("x", within="two words"))


# ---- YouTube -------------------------------------------------------------------


@pytest.fixture
def youtube(monkeypatch):
    """yt-dlp, faked: ``info`` is what it extracts, ``captions`` what a caption address holds."""
    y = SimpleNamespace(info={}, captions={}, opened=[], options=[], extractor=SimpleNamespace())

    class YoutubeDL:
        def get_info_extractor(self, _name):
            return y.extractor

        def __init__(self, options):
            y.options.append(options)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def extract_info(self, url, download):
            assert download is False
            y.opened.append(url)
            if isinstance(y.info, Exception):
                raise y.info
            return y.info

        def urlopen(self, url):
            return SimpleNamespace(read=lambda: json.dumps(y.captions[url]).encode())

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=YoutubeDL))
    return y


def _video(number: int, **more) -> dict:
    return {"ie_key": "Youtube", "id": f"video{number:06d}", "title": f"v{number}", "channel": "Tea", "uploader_id": "@tea",
            "view_count": number, **more}


def test_videos_have_a_channel_views_and_a_date(youtube):
    when = datetime(2026, 3, 1, 12, tzinfo=UTC)
    youtube.info = {"entries": [_video(5, timestamp=when.timestamp()), {"ie_key": "YoutubeTab", "id": "a channel"}, None]}
    found = youtube_client.YouTubeSearchClient().find("a&b kettle", filters=Filters("youtube"))
    assert [(one.url, one.author, one.popularity, one.published) for one in found] == [
        ("https://www.youtube.com/watch?v=video000005", "Tea (@tea)", 5, when)]
    assert "search_query=a%26b%20kettle&" in youtube.opened[0]


def test_views_and_channel_narrow_a_video_search(youtube):
    youtube.info = {"entries": [_video(5), _video(500)]}
    found = youtube_client.YouTubeSearchClient().find("tea", filters=Filters("youtube", within="@tea", min_popularity=100))
    assert [one.popularity for one in found] == [500]
    assert youtube.opened == ["https://www.youtube.com/@tea/search?query=tea"]
    assert youtube.options[0]["playlistend"] == 50


def test_a_failed_video_search_never_repeats_what_the_library_said(youtube):
    youtube.info = RuntimeError("HTTP Error 404 https://private.example")
    client = youtube_client.YouTubeSearchClient()
    with pytest.raises(SearchError, match="There is no YouTube channel 'nobody'") as missing:
        client.find("tea", filters=Filters("youtube", within="nobody"))
    with pytest.raises(SearchError, match=r"YouTube search failed \(RuntimeError\)") as failed:
        client.find("tea")
    assert "private" not in f"{missing.value}{failed.value}"


@pytest.mark.parametrize("url, video", [
    ("https://www.youtube.com/watch?v=aaaaaaaaaaa&t=5", "aaaaaaaaaaa"), ("https://youtu.be/aaaaaaaaaaa?si=x", "aaaaaaaaaaa"),
    ("https://m.youtube.com/shorts/aaaaaaaaaaa", "aaaaaaaaaaa"), ("https://www.youtube.com/@tea", None),
    ("https://youtube.com.evil.example/watch?v=aaaaaaaaaaa", None), ("ftp://youtu.be/aaaaaaaaaaa", None), ("http://[bad", None),
])
def test_a_video_is_known_by_its_address(url, video):
    assert youtube_client.video_id(url) == video


def test_reading_a_video_address_gives_what_is_said_in_it(youtube):
    from llm_bawt.integrations.web_fetch.public_page import open_public_page

    youtube.info = {"title": "Kettles", "channel": "Tea", "upload_date": "20260301", "description": "Links below.",
                    "subtitles": {"live_chat": [{"ext": "json3", "url": "chat"}]},
                    "automatic_captions": {"en-orig": [{"ext": "vtt", "url": "no"}, {"ext": "json3", "url": "yes"}]}}
    youtube.captions["yes"] = {"events": [{"segs": [{"utf8": "The copper"}, {"utf8": " one"}]}, {"segs": [{"utf8": "won."}]}, {}]}
    page = open_public_page("https://youtu.be/aaaaaaaaaaa")
    assert page.transcript and page.text == "The copper one won." and page.published == "2026-03-01"
    assert youtube.extractor._SUBTITLE_FORMATS == ("json3",)

    youtube.info = {**youtube.info, "automatic_captions": {}}
    page = open_public_page("https://youtu.be/aaaaaaaaaaa")
    assert not page.transcript and page.text == "Links below." and any("no transcript" in note for note in page.notes)


@pytest.mark.parametrize(("language", "tracks", "first"), [
    ("es-US", ["ar-orig", "en", "en-orig", "es-orig"], "es-orig"),
    ("en-US", ["ar-orig", "en", "en-orig"], "en-orig"),
    (None, ["ar-orig", "en", "en-orig"], "en"),
    (None, ["de-orig", "en"], "de-orig"),
])
def test_a_dubbed_video_is_read_in_the_language_really_spoken(language, tracks, first):
    about = {"language": language, "automatic_captions": {name: [{"url": name}] for name in tracks}}
    assert youtube_client._captions(about)[0] == [{"url": first}]
