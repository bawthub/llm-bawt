"""Tests for search tool execution modes."""

from llm_bawt.search.base import SearchClient, SearchProvider, SearchResult
from llm_bawt.tools.executor import ToolExecutor
from llm_bawt.tools.parser import ToolCall


class _FakeSearchClient(SearchClient):
    PROVIDER = SearchProvider.DUCKDUCKGO
    REQUIRES_API_KEY = False

    def __init__(self) -> None:
        super().__init__(max_results=5)
        self.last_call: tuple[str, str, str | None] | None = None

    def search(
        self,
        query: str,
        max_results: int | None = None,
        region: str | None = None,
    ) -> list[SearchResult]:
        del max_results, region
        self.last_call = ("web", query, None)
        return [
            SearchResult(
                title="Web result",
                url="https://example.com",
                snippet="web snippet",
                source=self.PROVIDER,
            )
        ]

    def search_news(
        self,
        query: str,
        max_results: int | None = None,
        time_range: str | None = None,
    ) -> list[SearchResult]:
        del max_results
        self.last_call = ("news", query, time_range)
        return [
            SearchResult(
                title="News result",
                url="https://news.example.com",
                snippet="news snippet",
                source=self.PROVIDER,
            )
        ]

    def search_reddit(
        self,
        query: str,
        max_results: int | None = None,
        time_range: str | None = None,
    ) -> list[SearchResult]:
        del max_results
        self.last_call = ("reddit", query, time_range)
        return [
            SearchResult(
                title="Reddit result",
                url="https://www.reddit.com/r/python/",
                snippet="reddit snippet",
                source=self.PROVIDER,
            )
        ]


def test_search_tool_executes_reddit_type() -> None:
    search_client = _FakeSearchClient()
    executor = ToolExecutor(user_id="test-user", search_client=search_client)

    result = executor.execute(
        ToolCall(
            name="search",
            arguments={"type": "reddit", "query": "uv vs pip", "time_range": "w"},
            raw_text="",
        )
    )

    assert 'status="success"' in result
    assert "Reddit result" in result
    assert search_client.last_call == ("reddit", "uv vs pip", "w")


def test_legacy_reddit_search_alias_normalizes_to_search_tool() -> None:
    search_client = _FakeSearchClient()
    executor = ToolExecutor(user_id="test-user", search_client=search_client)

    result = executor.execute(
        ToolCall(
            name="reddit_search",
            arguments={"query": "local llm setup"},
            raw_text="",
        )
    )

    assert 'status="success"' in result
    assert "Reddit result" in result
    assert search_client.last_call == ("reddit", "local llm setup", "w")


def _web(monkeypatch, found: dict, **config) -> tuple[str, list[SearchProvider]]:
    """One web search through the real fan-out; ``found`` is each provider's results or error."""
    from types import SimpleNamespace

    from llm_bawt.search import multi

    asked: list[SearchProvider] = []

    class Client:
        def __init__(self, provider):
            self.provider = provider

        def search(self, query, max_results):
            asked.append(self.provider)
            if isinstance(found[self.provider], Exception):
                raise found[self.provider]
            return [SearchResult(title=url, url=f"https://{url}.example", snippet="s")
                    for url in found[self.provider]][:max_results]

    monkeypatch.setattr(multi, "available_providers",
                        lambda config: [p for p in found if p is not SearchProvider.DUCKDUCKGO])
    monkeypatch.setattr(multi, "is_search_available", lambda provider=None: provider in found)
    monkeypatch.setattr(multi, "get_search_client", lambda config, provider, **_: Client(provider))
    executor = ToolExecutor(user_id="test-user", config=SimpleNamespace(**config))
    result = executor.execute(ToolCall(name="web_search", arguments={"query": "q", "max_results": 3}, raw_text=""))
    return result, asked


def test_web_search_merges_every_connected_provider_up_to_max_results(monkeypatch) -> None:
    result, asked = _web(monkeypatch, {SearchProvider.BRAVE: ["a", "b", "c"], SearchProvider.REDDIT: ["d", "e"]})

    assert set(asked) == {SearchProvider.BRAVE, SearchProvider.REDDIT}
    assert "Found 3 results" in result
    assert all(url in result for url in ("a.example", "d.example", "b.example")) and "e.example" not in result


def test_web_search_asks_only_the_configured_provider(monkeypatch) -> None:
    result, asked = _web(monkeypatch, {SearchProvider.BRAVE: ["a"], SearchProvider.REDDIT: ["d"]},
                         SEARCH_PROVIDER="brave")

    assert asked == [SearchProvider.BRAVE]
    assert "a.example" in result and "Note:" not in result


def test_web_search_falls_back_for_the_configured_provider_and_says_so(monkeypatch) -> None:
    down = {SearchProvider.REDDIT: RuntimeError("private"), SearchProvider.DUCKDUCKGO: ["z"]}
    result, _asked = _web(monkeypatch, down, SEARCH_PROVIDER="reddit")

    assert "z.example" in result and "these results are from duckduckgo instead" in result
    assert "private" not in result


def test_a_failed_page_fetch_or_news_call_is_an_error_result() -> None:
    from llm_bawt.integrations.newsapi.client import NewsAPIClient
    from llm_bawt.integrations.web_fetch.client import WebFetchClient

    executor = ToolExecutor(user_id="test-user", news_client=NewsAPIClient(api_key=""),
                            web_fetch_client=WebFetchClient(base_url="http://127.0.0.1:1"))
    calls = [("web_fetch", {"url": "https://example.com"}, "Cannot connect to web fetch service"),
             ("web_fetch", {"url": "ftp://example.com"}, "Invalid URL"),
             ("news", {}, "NewsAPI key not configured")]
    for name, arguments, problem in calls:
        result = executor.execute(ToolCall(name=name, arguments=arguments, raw_text=""))
        assert 'status="error"' in result and problem in result, name


def test_headlines_carry_their_publish_time() -> None:
    from llm_bawt.integrations.newsapi.client import NewsAPIClient

    text = NewsAPIClient()._format_articles([
        {"title": "Dated", "url": "https://a.example/1", "publishedAt": "2026-12-28T00:44:57Z"},
        {"title": "Bare", "url": "https://a.example/2", "description": None, "publishedAt": None},
    ])
    assert "Published: 2026-12-28T00:44+00:00" in text and "Published: undated" in text
