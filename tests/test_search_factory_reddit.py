"""Tests for Reddit integration in search factory."""

from dataclasses import dataclass

import pytest

from llm_bawt.search import factory
from llm_bawt.search.base import SearchProvider
from llm_bawt.search.credentials import RedditCredentials
from llm_bawt.search.factory import get_search_client, get_search_unavailable_reason


@dataclass
class _Config:
    SEARCH_MAX_RESULTS: int = 5
    SEARCH_TIMEOUT: int = 10
    SEARCH_INCLUDE_ANSWER: bool = False
    SEARCH_DEPTH: str = "basic"
    BRAVE_SAFESEARCH: str = "moderate"
    TAVILY_API_KEY: str = ""
    BRAVE_API_KEY: str = ""
    REDDIT_CLIENT_ID: str = ""
    REDDIT_CLIENT_SECRET: str = ""
    REDDIT_USER_AGENT: str = "llm-bawt/0.1"


def test_factory_returns_reddit_client_when_explicit_and_configured():
    config = _Config(
        REDDIT_CLIENT_ID="cid",
        REDDIT_CLIENT_SECRET="csecret",
        REDDIT_USER_AGENT="llm-bawt-test/1.0",
    )
    client = get_search_client(config, provider=SearchProvider.REDDIT)

    assert client is not None
    assert client.PROVIDER == SearchProvider.REDDIT


def test_reddit_never_stands_in_for_web_search(monkeypatch):
    monkeypatch.setattr(factory, "is_search_available", lambda provider=None: True)
    config = _Config(
        REDDIT_CLIENT_ID="cid",
        REDDIT_CLIENT_SECRET="csecret",
    )
    assert factory.default_provider(config) == SearchProvider.DUCKDUCKGO
    assert factory.source_providers(config, "web") == [SearchProvider.DUCKDUCKGO]
    assert factory.source_providers(config, "reddit") == [SearchProvider.REDDIT]


@pytest.mark.parametrize("creds", [RedditCredentials(), RedditCredentials(problem="not_connected")],
                         ids=["never connected", "disconnected"])
def test_unavailable_reason_says_reddit_gives_out_no_new_keys(monkeypatch, creds):
    # TASK-4492: a new user can't get a key, so the message must not send them for one.
    monkeypatch.setattr(factory, "reddit_credentials", lambda config: creds)
    message = get_search_unavailable_reason(_Config(), provider=SearchProvider.REDDIT)
    assert "no longer gives out new API keys" in message
    assert "March 2027" in message
    assert "site:reddit.com" in message
    # Someone who already has a key can still enter it.
    assert "already have" in message and "Settings → Integrations" in message
