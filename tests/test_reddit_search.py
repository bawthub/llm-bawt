"""Tests for Reddit Search client."""

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock, patch

import pytest

from llm_bawt.search.base import SearchError, SearchProvider
from llm_bawt.search.reddit_client import RedditSearchClient, is_reddit_available, subreddit_name
from llm_bawt.search.sources import Filters


class TestRedditSearchClient:
    """Tests for RedditSearchClient."""

    def test_provider_constant(self):
        """Verify provider metadata."""
        assert RedditSearchClient.PROVIDER == SearchProvider.REDDIT
        assert RedditSearchClient.REQUIRES_API_KEY is True

    def test_init_without_credentials(self):
        """Client should be unavailable without both credentials."""
        client = RedditSearchClient(client_id="", client_secret="")
        assert client.is_available() is False

    @patch("llm_bawt.search.reddit_client.httpx.Client")
    def test_one_subreddits_posts_with_enough_upvotes(self, mock_client_class):
        """Search should authenticate, and ask Reddit for the subreddit, window and order."""
        now_ts = datetime.now(UTC).timestamp()
        old_ts = (datetime.now(UTC) - timedelta(days=14)).timestamp()

        auth_response = Mock()
        auth_response.raise_for_status = Mock()
        auth_response.json.return_value = {
            "access_token": "token-123",
            "expires_in": 3600,
        }

        search_response = Mock()
        search_response.raise_for_status = Mock()
        search_response.json.return_value = {
            "data": {
                "children": [
                    {
                        "data": {
                            "title": "Fresh post",
                            "permalink": "/r/test/comments/abc/fresh/",
                            "created_utc": now_ts,
                            "subreddit_name_prefixed": "r/test",
                            "author": "someone",
                            "score": 42,
                            "num_comments": 7,
                        }
                    },
                    {
                        "data": {
                            "title": "Old post",
                            "permalink": "/r/test/comments/def/old/",
                            "created_utc": old_ts,
                            "subreddit_name_prefixed": "r/test",
                            "score": 3,
                            "num_comments": 1,
                        }
                    },
                ]
            }
        }

        mock_client = Mock()
        mock_client.post.return_value = auth_response
        mock_client.get.return_value = search_response
        mock_client_class.return_value = mock_client

        client = RedditSearchClient(
            client_id="cid",
            client_secret="csecret",
            user_agent="llm-bawt-test/1.0",
        )
        results = client.find("python tooling", max_results=5, time_range="w",
                              filters=Filters(source="reddit", within="r/test", sort="popular", min_popularity=10))

        assert len(results) == 1
        assert results[0].title == "Fresh post"
        assert results[0].url.startswith("https://www.reddit.com/r/test/comments/abc/fresh/")
        assert (results[0].author, results[0].popularity) == ("u/someone", 42)

        mock_client.post.assert_called_once()
        mock_client.get.assert_called_once()
        assert mock_client.get.call_args.args[0].endswith("/r/test/search")
        asked = mock_client.get.call_args.kwargs["params"]
        assert (asked["restrict_sr"], asked["sort"], asked["t"], asked["limit"]) == ("true", "top", "week", 100)

    @patch("llm_bawt.search.reddit_client.httpx.Client")
    def test_search_reuses_cached_token(self, mock_client_class):
        """Token request should be reused across searches until expiry."""
        auth_response = Mock()
        auth_response.raise_for_status = Mock()
        auth_response.json.return_value = {
            "access_token": "token-123",
            "expires_in": 3600,
        }

        search_response = Mock()
        search_response.raise_for_status = Mock()
        search_response.json.return_value = {"data": {"children": []}}

        mock_client = Mock()
        mock_client.post.return_value = auth_response
        mock_client.get.return_value = search_response
        mock_client_class.return_value = mock_client

        client = RedditSearchClient(client_id="cid", client_secret="csecret")
        _ = client.find("query one")
        _ = client.find("query two")

        assert mock_client.post.call_count == 1
        assert mock_client.get.call_count == 2


@pytest.mark.parametrize("said, name", [
    ("sewing", "sewing"), ("r/sewing", "sewing"), ("/r/sewing/", "sewing"),
    ("https://www.reddit.com/r/sewing/top", "sewing"), ("not a name", None)])
def test_a_subreddit_is_known_by_name_or_address(said, name):
    if name is None:
        with pytest.raises(SearchError, match="isn't a subreddit name"):
            subreddit_name(said)
    else:
        assert subreddit_name(said) == name


class TestRedditAvailability:
    """Tests for availability checks."""

    def test_is_reddit_available(self):
        """httpx should always be available in this project."""
        assert is_reddit_available() is True
