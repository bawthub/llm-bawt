"""TASK-4061: search, recall, message tools and the chat page show a dream as a dream."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from llm_bawt.bot_access import PartitionScope, TrustedCaller
from llm_bawt.mcp_server import server
from llm_bawt.memory import dreams
from llm_bawt.recall.contracts import RecallScope
from llm_bawt.recall.postgres import MessageSource, RecallDatabase
from llm_bawt.retrieval.context import ContextRequest, MessageContext
from llm_bawt.retrieval.find import FindRequest, MessageFinder
from llm_bawt.retrieval.ranked import CallerMessageScope, CrossBotMessageSearcher
from llm_bawt.service.jobs import dreams as job
from llm_bawt.service.routes.history_pages import _dreams_for_page
from tests.bot_policy_helpers import warm_policy_resolver
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)
from tests.test_dreams_pg import Chat

pytestmark = pytest.mark.integration

HOUR = 3600


@pytest.fixture
def dreamt(private_app_pg):  # noqa: F811
    """The user spoke 9 hours ago, the bot dreamt of a gate, and they talked again an hour ago."""
    chat = Chat(private_app_pg)
    chat.sid = chat.session()
    chat.asked = chat.say(chat.sid, 9 * HOUR)
    chat.answered = chat.say(chat.sid, 9 * HOUR - 60, "oil the hinge", role="assistant", author="bot")
    chat.held = chat.dream(chat.now - 2 * HOUR)
    chat.back = chat.say(chat.sid, HOUR, "morning, the gate again")
    with chat.engine.begin() as conn:  # searches only trust a message with a known author
        conn.execute(text("UPDATE messages SET author_entity_id = CASE role WHEN 'user' THEN 'sam' ELSE :b END"
                          " WHERE bot_id = :p"), {"b": chat.bot, "p": chat.backend.bot_id_sanitized})
    return chat


def access(chat):
    return warm_policy_resolver(chat.engine).resolve_sync(TrustedCaller(chat.bot, "sam", "turn"))


def is_dream(row):
    return dreams.CONTEXT_MARK in (row.get("content") or row.get("snippet"))


def test_ranked_search_labels_a_dream_and_role_filters_leave_it_out(dreamt):
    scope = CallerMessageScope((PartitionScope(dreamt.bot, dreamt.backend.bot_id_sanitized, "global"),))
    searcher = CrossBotMessageSearcher(dreamt.engine, lambda rows, _source: rows)

    def search(query="gate", **over):
        return searcher.search(query, scope, **{"n_results": 10, "role_filter": None, "sort_by": "recent",
                                                "since": None, "until": None, **over})
    rows = search()
    assert [r["role"] for r in rows] == ["user", "dream", "user"]
    assert is_dream(rows[1]) and rows[1]["anchor_message_id"] == dreamt.asked
    assert {r["total"] for r in rows} == {3}
    assert len(search(n_results=2)) == 2
    assert [r["role"] for r in search("dream")] == ["dream"]
    assert "dream" in [r["role"] for r in search(mode="trgm")]
    assert "dream" not in [r["role"] for r in search(role_filter="user")]


def test_find_lists_dreams_apart_and_context_opens_one(dreamt):
    found = json.loads(MessageFinder(dreamt.engine).find(access(dreamt), FindRequest(query="gate", bot=dreamt.bot)))
    [hit] = found["dreams"]
    assert hit["speaker"] == "dream" and is_dream(hit)
    assert "dream" not in found["facets"]["speaker"]
    only = json.loads(MessageFinder(dreamt.engine).find(access(dreamt), FindRequest(query="carry", bot=dreamt.bot)))
    assert only["status"] == "no_match" and len(only["dreams"]) == 1

    context = MessageContext(dreamt.engine)
    opened = json.loads(context.context(access(dreamt), ContextRequest(bot=dreamt.bot, id=hit["id"])))
    assert opened["anchor"]["speaker"] == "dream" and is_dream(opened["anchor"])
    beside = json.loads(context.context(access(dreamt), ContextRequest(bot=dreamt.bot, id=dreamt.back, before=2)))
    assert [n["speaker"] for n in beside["neighbors"]["before"]][-1] == "dream"


def test_recall_gives_dreams_only_to_a_question_about_dreams(dreamt):
    scope = RecallScope(dreamt.bot, "sam", dreamt.sid, frozenset(), frozenset({dreamt.bot}))

    def recall(question):
        return asyncio.run(MessageSource(RecallDatabase(dreamt.engine)).search(question, scope, ()))
    assert "dream" not in [e.speaker for e in recall("what happened with the gate")]
    told = [e for e in recall("what did you dream about the gate") if e.speaker == "dream"]
    assert len(told) == 1 and told[0].text.startswith(dreams.CONTEXT_MARK)


def test_message_tools_show_the_dream_in_its_place(dreamt, monkeypatch):
    from llm_bawt.mcp_server.storage import MemoryStorage

    storage = MemoryStorage(dreamt.config)
    monkeypatch.setattr(server, "_get_storage", lambda: storage)
    monkeypatch.setattr(server, "history_caller_user", lambda _bot, _user: "sam")

    async def tools():
        return (await server.get_messages(dreamt.bot),
                await server.get_message_by_id(dreamt.bot, dreamt.held.id),
                await server.get_message_by_id(dreamt.bot, dreamt.back, before=1),
                await server.get_message_by_id(dreamt.bot, dreamt.asked, before=0, after=1))
    everything, one, before, after = asyncio.run(tools())
    assert [m["role"] for m in everything] == ["user", "assistant", "dream", "user"]
    assert one["role"] == "dream" and is_dream(one)
    assert [m["role"] for m in before["before"]] == ["assistant", "dream"]
    assert [m["role"] for m in after["after"]] == ["assistant"]


def test_a_chat_page_carries_the_dreams_that_followed_its_messages(dreamt):
    service = SimpleNamespace(_turn_log_store=SimpleNamespace(engine=dreamt.engine))

    def page(*ids, user="sam"):
        return _dreams_for_page(service, dreamt.bot, [{"id": i, "role": "user"} for i in ids], user)
    [dream] = page(dreamt.asked, dreamt.back)
    assert (dream.id, dream.anchor_message_id, dream.content) == (dreamt.held.id, dreamt.asked, "I carry a gate.")
    assert page(dreamt.back) == [] and page(dreamt.asked, user="alex") == [] and page(dreamt.asked, user=None) == []


def test_a_saved_dream_is_sent_to_open_windows(dreamt, monkeypatch):
    sent = []
    monkeypatch.setattr("llm_bawt.sessions.session_events._publish_from_thread",
                        lambda bot, user, event: sent.append((bot, user, event)))
    job._show(dreamt.engine, dreamt.held)
    [(bot, user, event)] = sent
    assert (bot, user, event["_type"]) == (dreamt.bot, "sam", "dream")
    assert event["dream"]["content"] == "I carry a gate."
