"""TASK-3997 (F202): a question that wasn't saved is reported, never shown as answerable."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_bawt.service import turn_stream_publish
from llm_bawt.sessions.chat_pending_questions import PendingQuestionStore
from llm_bawt.service.turn_stream_finalize import TurnStreamFinalizer
from llm_bawt.utils.error_text import StoreUnavailable

CHUNK = {"tool_use_id": "q1", "tool_name": "AskUserQuestion", "arguments": {"questions": []},
         "provider": "claude-code"}


class Questions:
    def __init__(self, failures):
        self.failures, self.calls = failures, []

    def upsert_awaiting(self, **kwargs):
        self.calls.append("save")
        if self.calls.count("save") <= self.failures:
            raise StoreUnavailable("Couldn't save the question.")

    def supersede_awaiting_for_scope(self, *_args, **_kwargs):
        self.calls.append("supersede")
        return ["older"]

    def supersede_awaiting_for_turn(self, *_args, **_kwargs):
        return 0


@pytest.fixture
def ask(monkeypatch):
    monkeypatch.setattr(turn_stream_publish.time, "sleep", lambda _s: None)

    def run(failures):
        store, events = Questions(failures), []
        publisher = turn_stream_publish.TurnStreamPublishMixin()
        publisher.ctx = SimpleNamespace(
            svc=SimpleNamespace(_pending_question_store=store), _await_handled=set(), bot_id="bot",
            user_id="user", question_id_holder=[None], trigger_message_id="m1", turn_log_id="turn-1")
        publisher._publish_event_direct = events.append
        shown = publisher._persist_publish_await(CHUNK)
        return shown, publisher.ctx, store, [event["_type"] for event in events]

    return run


def test_a_brief_outage_is_retried_and_the_form_is_shown(ask):
    shown, ctx, store, events = ask(failures=2)
    assert shown is True and ctx.question_id_holder == ["q1"]
    assert store.calls == ["save"] * 3 + ["supersede"]
    assert events == ["tool_await_resolved", "tool_await_result"]


def test_an_unsaved_question_shows_no_form_and_keeps_the_older_one(ask):
    shown, ctx, store, events = ask(failures=99)
    assert shown is False and ctx.question_id_holder == [None]
    assert ctx.question_save_failed is True
    assert "supersede" not in store.calls and events == []


def test_a_question_without_a_database_is_not_silently_dropped():
    store = PendingQuestionStore.__new__(PendingQuestionStore)
    store.engine = None
    with pytest.raises(StoreUnavailable):
        store.upsert_awaiting(tool_use_id="q1", bot_id="b", user_id="u", turn_id="t", arguments={})


@pytest.mark.parametrize("row, answered", [
    (SimpleNamespace(live_deadline=1, status="answered"), True),
    (SimpleNamespace(live_deadline=None, status="answered"), False),
    (None, False),
    (StoreUnavailable("down"), False),
])
def test_only_a_known_live_answer_clears_the_question(row, answered):
    def get(_id):
        if isinstance(row, Exception):
            raise row
        return row

    finalizer = TurnStreamFinalizer.__new__(TurnStreamFinalizer)
    finalizer.ctx = SimpleNamespace(svc=SimpleNamespace(_pending_question_store=SimpleNamespace(get=get)),
                                    turn_log_id="turn-1")
    assert finalizer._answered_live("q1") is answered
