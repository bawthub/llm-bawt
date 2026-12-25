"""TASK-4204: a signed-in person reads only their own messages and summaries of a shared bot."""

from __future__ import annotations

import time
import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.mcp_server import storage as storage_module
from llm_bawt.mcp_server.client import MemoryClient
from llm_bawt.memory.summarization import HistorySummarizer
from llm_bawt.service.routes import history_summaries, memory
from llm_bawt.service.routes.service_auth import web_user
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)
from tests.test_forget_owner_scope_pg import _session, backend  # noqa: F401  (fixtures)

pytestmark = pytest.mark.integration


@pytest.fixture
def people(backend):  # noqa: F811
    """What each person said, and the summary of it."""
    now = time.time()
    made = {}
    for start, person in ((now - 90_000, "alice"), (now - 50_000, "bob")):
        session = _session(backend, person)
        said = [str(uuid.uuid4()) for _ in range(4)]
        for i, mid in enumerate(said):
            backend.add_message(mid, "assistant" if i % 2 else "user", f"{person} " * 50, start + i,
                                session_id=session)
        summary = str(uuid.uuid4())
        backend.add_message(summary, "summary", f"summary of {person}", start + 9, session_id=session)
        made[person] = SimpleNamespace(said=said, summary=summary)
    return made


@pytest.fixture
def read(backend, monkeypatch):  # noqa: F811
    config = backend.config
    summarizer = HistorySummarizer(config, backend.bot_id, max_context_tokens=20,
                                   job_parameters={"protected_recent_turns": 0, "min_messages_per_session": 2})
    service = SimpleNamespace(
        config=config, _default_bot=backend.bot_id,
        get_memory_client=lambda bot, user=None: MemoryClient(config=config, bot_id=bot, user_id=user))
    storage = storage_module.MemoryStorage(config)
    monkeypatch.setattr(storage_module, "get_storage", lambda: storage)
    for module in (memory, history_summaries):
        monkeypatch.setattr(module, "get_service", lambda: service)
    monkeypatch.setattr(history_summaries, "_build_as_the_job",
                        lambda *_, **__: SimpleNamespace(summarizer=summarizer))
    app = FastAPI()
    app.include_router(memory.router)
    app.include_router(history_summaries.management_router)

    def ask(person, path, **params):
        app.dependency_overrides[web_user] = lambda: person
        return TestClient(app).get(path, params={"bot_id": backend.bot_id, **params})

    return ask


@pytest.mark.parametrize(("person", "other"), [("alice", "bob"), ("bob", "alice")])
def test_a_message_opens_only_for_its_owner(people, read, person, other):
    mine, theirs = people[person].said[0], people[other].said[0]
    assert read(person, "/v1/memory/message", message_id=mine).json()["message"]["id"] == mine
    for wanted in (theirs, theirs[:12]):
        assert read(person, "/v1/memory/message", message_id=wanted).status_code == 404
    # A bot or internal caller, as before.
    assert read(None, "/v1/memory/message", message_id=theirs).status_code == 200


def test_summaries_list_only_the_persons_own(people, read):
    def listed(person):
        response = read(person, "/v1/history/summaries")
        assert response.status_code == 200, response.text
        return {row["id"] for row in response.json()["summaries"]}

    for person in people:
        assert listed(person) == {people[person].summary}
    assert listed("stranger") == set()
    assert listed(None) == {made.summary for made in people.values()}


def test_the_summary_preview_shows_only_the_persons_own(people, read):
    def previewed(person):
        response = read(person, "/v1/history/summarize/preview")
        assert response.status_code == 200, response.text
        body = response.json()
        return {row["first_message"].split()[0] for row in body["sessions"]}, body["total_messages"]

    everyone, total = previewed(None)
    assert everyone == {"alice", "bob"}
    parts = [previewed(person) for person in people]
    assert [names for names, _ in parts] == [{"alice"}, {"bob"}]
    assert sum(count for _, count in parts) == total
    assert previewed("stranger") == (set(), 0)
