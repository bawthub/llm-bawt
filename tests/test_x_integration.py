from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.integrations import x_api
from llm_bawt.integrations.web_fetch.client import WebFetchError
from llm_bawt.integrations.web_fetch.public_page import read_public_page
from llm_bawt.providers import crypto
from llm_bawt.providers.base import CredentialStore
from llm_bawt.providers.registry import get_adapter
from llm_bawt.providers.x import XAdapter
from llm_bawt.search.news_clients import XSearchClient
from llm_bawt.search.sources import Filters
from llm_bawt.service.routes import providers as routes
from llm_bawt.service.routes.service_auth import require_service_token
from tests.support.stores import settings_store


@pytest.fixture
def store(monkeypatch):
    settings = settings_store()
    monkeypatch.setattr("llm_bawt.providers.base.RuntimeSettingsStore", lambda _: settings)
    from cryptography.fernet import Fernet
    monkeypatch.setattr(crypto, "_get_fernet", lambda: fernet)
    fernet = Fernet(Fernet.generate_key())
    return settings


def response(status=200, data=None):
    return httpx.Response(status, json=data or {"data": {"project_id": "123"}})


def test_connect_route_encrypts_and_disconnect_removes_token(monkeypatch, store):
    calls = []
    monkeypatch.setattr(x_api.httpx, "get", lambda url, **kw: calls.append((url, kw)) or response())
    config = SimpleNamespace()
    monkeypatch.setattr(routes, "get_service", lambda: SimpleNamespace(config=config))
    app = FastAPI()
    app.dependency_overrides[require_service_token] = lambda: None  # BawtHub's bearer (TASK-2370)
    app.include_router(routes.router)
    client = TestClient(app)
    secret = "secret-bearer-token"
    result = client.post("/v1/providers/x/connect/api-key", json={"api_key": secret})
    assert result.status_code == 200
    assert secret not in result.text
    raw = store.get_value("global", "*", "provider_connection:x")
    assert crypto.is_encrypted(raw["secret_enc"])
    assert secret not in str(raw)
    assert CredentialStore(config).load("x").secret == {"api_key": secret}
    assert calls[0][0] == "https://api.x.com/2/usage/tweets"
    assert calls[0][1]["headers"]["Authorization"] == f"Bearer {secret}"
    descriptor = client.get("/v1/providers/x").json()
    assert descriptor["category"] == "search"
    assert descriptor["credential_label"] == "Bearer token"
    assert secret not in str(descriptor)
    assert descriptor["health"]["state"] == "ok"
    assert len(calls) == 1  # descriptor/health polling never calls X
    assert client.delete("/v1/providers/x").json()["disconnected"]
    assert get_adapter(config, "x").api_key() is None
    assert get_adapter(config, "x").health()["state"] == "unconfigured"


@pytest.mark.parametrize("status,code", [(401, "unauthorized"), (402, "credits_required"), (403, "forbidden"), (429, "rate_limited"), (500, "upstream_error"), (400, "invalid_query"), (302, "upstream_error")])
def test_failures_are_actionable_and_never_echo_upstream_body(monkeypatch, status, code):
    monkeypatch.setattr(x_api.httpx, "get", lambda *a, **kw: response(status, {"detail": "secret-bearer-token"}))
    with pytest.raises(x_api.XApiError) as err:
        x_api.request_x("secret-bearer-token", "tweets/search/recent")
    assert err.value.code == code
    assert "secret-bearer-token" not in str(err.value)


def test_bad_reconnect_preserves_existing_token(monkeypatch, store):
    monkeypatch.setattr(x_api.httpx, "get", lambda *a, **kw: response())
    adapter = XAdapter(SimpleNamespace())
    assert adapter.set_api_key("working-token").ok
    monkeypatch.setattr(x_api.httpx, "get", lambda *a, **kw: response(401))
    assert not adapter.set_api_key("bad-token").ok
    assert adapter.api_key() == "working-token"


@pytest.mark.parametrize("payload", [{}, {"data": []}, {"data": {}}, [1, 2]])
def test_probe_rejects_malformed_success(monkeypatch, store, payload):
    monkeypatch.setattr(x_api.httpx, "get", lambda *a, **kw: httpx.Response(200, json=payload))
    assert not XAdapter(SimpleNamespace()).set_api_key("token").ok
    assert store.get_scope_settings("global", "*") == {}


def test_timeout_is_sanitized(monkeypatch):
    def fail(*args, **kwargs):
        raise httpx.ReadTimeout("secret-bearer-token")
    monkeypatch.setattr(x_api.httpx, "get", fail)
    with pytest.raises(x_api.XApiError, match="unreachable") as err:
        x_api.request_x("secret-bearer-token", "usage/tweets")
    assert "secret-bearer-token" not in str(err.value)


def test_search_single_page_recency_fields_and_time_filters(monkeypatch):
    monkeypatch.setattr("llm_bawt.providers.api_key.resolve_api_key", lambda config, provider: "stored-token" if provider == "x" else None)
    calls = []
    data = {"data": [{"id": "1234", "text": "Server down", "author_id": "42", "created_at": "2026-09-21T23:00:00Z"}], "meta": {"result_count": 1, "next_token": "next-page"}}
    monkeypatch.setattr(x_api.httpx, "get", lambda url, **kw: calls.append((url, kw)) or response(data=data))
    since = datetime.now(timezone.utc) - timedelta(hours=2)
    result = x_api.recent_search(SimpleNamespace(), "from:BlizzardCS -is:retweet", max_results=10, since=since)
    assert len(calls) == 1
    url, kw = calls[0]
    assert url.endswith("/tweets/search/recent")
    assert kw["params"]["sort_order"] == "recency"
    assert "next_token" not in kw["params"]
    assert kw["params"]["max_results"] == 10
    assert "expansions" not in kw["params"]  # no extra paid user resources
    assert kw["params"]["start_time"].endswith("Z")
    assert kw["follow_redirects"] is False
    assert result[0]["url"] == "https://x.com/i/status/1234"
    assert result[0]["created_at"] == "2026-09-21T23:00:00Z"
    assert "stored-token" not in str(result)


@pytest.mark.parametrize("kwargs", [{"query": ""}, {"query": "a" * 513}, {"max_results": 5}, {"max_results": 101}, {"max_results": True}])
def test_invalid_inputs_never_make_paid_request(monkeypatch, kwargs):
    def fail(*a, **kw):
        pytest.fail("must reject before API call")
    monkeypatch.setattr(x_api.httpx, "get", fail)
    args = {"query": "outage", **kwargs}
    with pytest.raises(x_api.XApiError) as err:
        x_api.recent_search(SimpleNamespace(), **args)
    assert err.value.code == "invalid_request"


def test_missing_credentials_never_fall_back(monkeypatch):
    monkeypatch.setattr("llm_bawt.providers.api_key.resolve_api_key", lambda *a: None)
    with pytest.raises(x_api.XApiError) as err:
        x_api.recent_search(SimpleNamespace(), "outage")
    assert err.value.code == "not_connected"


def test_empty_search_is_distinct_from_failure(monkeypatch):
    monkeypatch.setattr("llm_bawt.providers.api_key.resolve_api_key", lambda *a: "token")
    monkeypatch.setattr(x_api.httpx, "get", lambda *a, **kw: response(data={"meta": {"result_count": 0}}))
    assert x_api.recent_search(SimpleNamespace(), "outage") == []


def test_x_not_a_first_bot_provider_or_automatic_search_target(store):
    from llm_bawt.search.factory import general_providers
    from llm_bawt.providers.x import XAdapter
    # The first bot runs on an access path; X authorizes none, so it can't back one.
    assert XAdapter.access_path_keys == ()
    assert "x" not in [p.value for p in general_providers(SimpleNamespace())]


def test_search_relevancy_metrics_and_opt_in_authors(monkeypatch):
    monkeypatch.setattr("llm_bawt.providers.api_key.resolve_api_key", lambda *a: "token")
    calls = []
    data = {
        "data": [
            {"id": "1", "text": "a", "author_id": "42", "public_metrics": {"like_count": 9, "retweet_count": 3, "reply_count": 1, "quote_count": 0}},
            {"id": "2", "text": "b", "author_id": "99"},
        ],
        "includes": {"users": [{"id": "42", "username": "Reuters", "name": "Reuters", "verified": True, "public_metrics": {"followers_count": 25000000}}]},
        "meta": {"result_count": 2},
    }
    monkeypatch.setattr(x_api.httpx, "get", lambda url, **kw: calls.append(kw) or response(data=data))
    result = x_api.recent_search(SimpleNamespace(), "iran min_reposts:50", sort_order="relevancy", include_authors=True)
    params = calls[0]["params"]
    assert params["sort_order"] == "relevancy"
    assert params["expansions"] == "author_id"
    assert "public_metrics" in params["tweet.fields"]
    first, second = result
    assert (first["likes"], first["reposts"], first["replies"]) == (9, 3, 1)
    assert first["author"]["username"] == "Reuters" and first["author"]["followers"] == 25000000
    assert first["url"] == "https://x.com/Reuters/status/1"
    assert "author" not in second and second["url"] == "https://x.com/i/status/2"


def test_counts_buckets_peaks_and_params(monkeypatch):
    monkeypatch.setattr("llm_bawt.providers.api_key.resolve_api_key", lambda *a: "token")
    calls = []
    data = {"data": [{"start": f"s{i}", "end": f"e{i}", "tweet_count": c} for i, c in enumerate([5, 50, 7])], "meta": {"total_tweet_count": 62}}
    monkeypatch.setattr(x_api.httpx, "get", lambda url, **kw: calls.append((url, kw)) or response(data=data))
    result = x_api.recent_counts(SimpleNamespace(), "iran -is:retweet", granularity="day")
    url, kw = calls[0]
    assert url.endswith("/tweets/counts/recent")
    assert kw["params"]["granularity"] == "day"
    assert result["total"] == 62
    assert result["peaks"][0] == {"start": "s1", "end": "e1", "count": 50}
    assert len(result["buckets"]) == 3


@pytest.mark.parametrize("url,post", [
    ("https://x.com/someone/status/2138", "2138"),
    ("https://twitter.com/someone/status/20?s=46&t=abc", "20"),
    ("https://mobile.twitter.com/someone/statuses/20/photo/1", "20"),
    ("https://x.com/i/web/status/20", "20"),
    ("https://x.com/someone", None),
    ("https://x.com/someone/status/20abc", None),
    ("https://notx.com/someone/status/20", None),
    ("https://example.com/?u=https://x.com/someone/status/20", None),
])
def test_post_links(url, post):
    assert x_api.post_id(url) == post


@pytest.fixture
def x_answers(monkeypatch):
    """Connected to X, which answers every request with what the test puts in ``answer``."""
    monkeypatch.setattr("llm_bawt.providers.api_key.resolve_api_key", lambda *a: "token")
    noted = []
    monkeypatch.setattr("llm_bawt.search.settings.note_outcome", lambda config, name, error, **kw: noted.append(error))
    said = SimpleNamespace(answer=None, status=200, calls=[], noted=noted)
    monkeypatch.setattr(x_api.httpx, "get", lambda url, **kw: said.calls.append((url, kw)) or response(said.status, said.answer))
    return said


def test_opening_a_post_link_gives_all_its_text_counts_and_pictures(x_answers):
    x_answers.answer = {
        "data": {
            "id": "2138", "created_at": "2026-12-31T04:31:26.000Z", "text": "cut short… https://t.co/pic",
            "note_tweet": {"text": "the whole long post &amp; more https://t.co/out",
                           "entities": {"urls": [{"url": "https://t.co/out", "expanded_url": "https://example.com/a"}]}},
            "entities": {"urls": [{"url": "https://t.co/pic", "expanded_url": "https://x.com/p", "media_key": "3_1"}]},
            "public_metrics": {"like_count": 6679, "retweet_count": 0},
            "referenced_tweets": [{"type": "quoted", "id": "2137"}],
        },
        "includes": {"users": [{"id": "1", "username": "someone", "name": "Some One"}], "media": [
            {"media_key": "3_1", "type": "photo", "url": "https://pbs.twimg.com/media/a.jpg", "alt_text": "A chat\nwindow"},
            {"media_key": "7_2", "type": "video", "preview_image_url": "https://pbs.twimg.com/b.jpg"}]},
    }
    said = read_public_page("https://twitter.com/someone/status/2138?s=20")
    assert [url for url, _ in x_answers.calls] == ["https://api.x.com/2/tweets/2138"]
    assert said.startswith("Title: Some One (@someone) on X\nURL: https://x.com/someone/status/2138\n"
                           "Published: 2026-12-31T04:31:26.000Z")
    assert "the whole long post & more https://example.com/a" in said and "cut short" not in said
    assert "6,679 likes" in said and "reposts" not in said
    assert "Quotes this post: https://x.com/i/status/2137" in said
    assert "Picture: https://pbs.twimg.com/media/a.jpg (described as: A chat window)" in said
    assert "Still from its video: https://pbs.twimg.com/b.jpg" in said
    assert x_answers.noted == [None]


@pytest.mark.parametrize("status,answer,why", [
    (200, {"errors": [{"type": "https://api.x.com/2/problems/resource-not-found"}]}, "deleted"),
    (200, {"errors": [{"type": "https://api.x.com/2/problems/not-authorized-for-resource"}]}, "private"),
    (402, {}, "credits"),
])
def test_a_post_that_cant_be_read_says_why(x_answers, status, answer, why):
    x_answers.status, x_answers.answer = status, answer
    with pytest.raises(WebFetchError, match=why):
        read_public_page("https://x.com/someone/status/2138")
    assert (x_answers.noted == [None]) is (status == 200)  # a missing post is not a broken connection


@pytest.mark.parametrize("on,key,why", [(False, "token", "turned off"), (True, None, "Connect X")])
def test_a_post_is_never_opened_another_way(monkeypatch, on, key, why):
    monkeypatch.setattr("llm_bawt.search.settings.search_settings", lambda config: SimpleNamespace(on=lambda name: on))
    monkeypatch.setattr("llm_bawt.providers.api_key.resolve_api_key", lambda *a: key)
    monkeypatch.setattr(x_api.httpx, "get", lambda *a, **kw: pytest.fail("no request may be made"))
    monkeypatch.setattr("llm_bawt.integrations.web_fetch.public_page.own_public_address",
                        lambda *a: pytest.fail("the page itself may not be opened"))
    with pytest.raises(WebFetchError, match=why):
        read_public_page("https://x.com/someone/status/2138")


def test_search_says_which_posts_have_pictures_without_paying_for_them(x_answers):
    x_answers.answer = {"data": [{"id": "1", "text": "a", "attachments": {"media_keys": ["3_1"]}}, {"id": "2", "text": "b"}],
                        "meta": {"result_count": 2}}
    with_picture, without = XSearchClient(SimpleNamespace()).find("outage", filters=Filters(source="x"))
    assert "web_fetch" in with_picture.note and without.note is None
    assert x_answers.calls[0][1]["params"]["expansions"] == "author_id"


@pytest.mark.parametrize("call", [
    lambda: x_api.recent_search(SimpleNamespace(), "q", sort_order="popular"),
    lambda: x_api.recent_counts(SimpleNamespace(), "q", granularity="week"),
    lambda: x_api.recent_counts(SimpleNamespace(), ""),
])
def test_invalid_choices_never_make_paid_request(monkeypatch, call):
    monkeypatch.setattr(x_api.httpx, "get", lambda *a, **kw: pytest.fail("must reject before API call"))
    with pytest.raises(x_api.XApiError) as err:
        call()
    assert err.value.code == "invalid_request"


