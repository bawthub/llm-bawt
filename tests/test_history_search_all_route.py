"""TASK-1301 route contract for POST /v1/history/search_all (hermetic)."""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.bot_access import BotAccessError
from llm_bawt.memory import storage as storage_module
from llm_bawt.memory.read_scope import EffectiveAuthorRule
from llm_bawt.message_authorship import AuthorReference
from llm_bawt.service.routes.history_search import router
from llm_bawt.service.routes.service_auth import web_user


class FakeStorage:
    def __init__(self, rows=None, error: Exception | None = None):
        self.rows = rows or []
        self.error = error
        self.search = self
        self.calls: list[tuple[str, dict]] = []

    async def search_messages_operator(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if self.error is not None:
            raise self.error
        return self.rows


@pytest.fixture
def client_with(monkeypatch):
    def build(fake: FakeStorage) -> TestClient:
        monkeypatch.setattr(storage_module, "get_storage", lambda: fake)
        app = FastAPI()
        app.include_router(router)
        return TestClient(app)
    return build


def test_query_string_transport_passes_parsed_filters(client_with):
    fake = FakeStorage([{
        "id": "m1", "role": "user", "content": "hi", "timestamp": 2.0,
        "source": "peer", "rank": 0.0, "total": 7, "author_class": "delivery",
        "author": {"entity_type": "bot", "entity_id": "byte", "status": "canonical"},
    }])
    response = client_with(fake).post(
        "/v1/history/search_all",
        params={"query": "", "author": "Bot:Byte", "in_bot": " Peer ", "mode": "trgm", "limit": 5},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total_count"] == 7
    assert body["messages"][0]["author_class"] == "delivery"
    query, kwargs = fake.calls[0]
    assert query == ""
    assert kwargs["author"] == AuthorReference.bot("byte")
    assert kwargs["in_bot"] == "peer"
    assert kwargs["mode"] == "trgm" and kwargs["n_results"] == 5
    assert kwargs["user_id"] is None


def test_the_search_is_the_signed_in_persons(client_with):
    """TASK-4204: whoever signed in, whatever the request itself names."""
    fake = FakeStorage()
    client = client_with(fake)
    for person in ("alice", "bob"):
        client.app.dependency_overrides[web_user] = lambda person=person: person
        client.post("/v1/history/search_all",
                    params={"query": "x", "author": "user:alice", "user_id": "alice", "signed_in": "alice"})
    assert [kwargs["user_id"] for _, kwargs in fake.calls] == ["alice", "bob"]


@pytest.mark.parametrize("params", [
    {"query": "  "},
    {},
    {"query": "x", "author": "operator"},
    {"query": "x", "author": "team:operator"},
    {"query": "x", "author": "user:"},
    {"query": "x", "author": ":operator"},
])
def test_invalid_requests_are_400_without_searching(client_with, params):
    fake = FakeStorage()
    response = client_with(fake).post("/v1/history/search_all", params=params)
    assert response.status_code == 400
    assert fake.calls == []


@pytest.mark.parametrize("code", ["policy_unavailable", "source_unavailable"])
def test_unavailable_policy_or_source_is_503_not_empty(client_with, code):
    response = client_with(FakeStorage(error=BotAccessError(code))).post(
        "/v1/history/search_all", params={"query": "x"})
    assert response.status_code == 503
    assert response.json()["detail"] == code


def test_operator_case_is_the_aggregate_case_without_the_user_pin():
    operator = EffectiveAuthorRule.operator_case()
    assert ":authority_user" not in operator
    assert "m.author_entity_id = p.bot_id" in operator
    assert EffectiveAuthorRule.aggregate_case().replace(
        " AND m.author_entity_id = :authority_user", "") == operator
