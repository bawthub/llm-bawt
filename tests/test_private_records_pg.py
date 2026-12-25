"""TASK-4030: the approvals and questions of a private session lose their words
when it ends, and nothing else does."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text as sa_text
from sqlmodel import Session

from llm_bawt.approvals.models import ToolApprovalRequest
from llm_bawt.sessions.chat_pending_questions import PendingQuestion
from llm_bawt.service.turn_logs import TurnLog, TurnLogStore
from llm_bawt.sessions import private_media, private_records, private_streams
from tests.test_inter_bot_delivery import delivery_store  # noqa: F401  (fixture)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]
MARKER = "hush-marker"


class Rows:
    """Approvals and questions of one bot, in a private and an ordinary session."""

    def __init__(self, engine, bot):
        self.engine, self.bot, self.open, self.events = engine, bot, set(), []

    def turn(self, private, *, bound=True):
        sid, tid = str(uuid.uuid4()), f"turn-{uuid.uuid4().hex}"
        with self.engine.begin() as conn:
            conn.execute(sa_text("INSERT INTO sessions (id, bot_id, user_id, status, started_at, is_private)"
                                 " VALUES (:id, :bot, 'operator', 'archived', now(), :private)"),
                         {"id": sid, "bot": self.bot, "private": private})
        with Session(self.engine) as session:
            session.add(TurnLog(id=tid, bot_id=self.bot, user_id="operator", status="completed", path="/chat",
                                stream=True, history_session_id=sid if bound else None))
            session.commit()
        return sid, tid

    def approval(self, sid, tid, **fields):
        row = ToolApprovalRequest(**{
            "id": uuid.uuid4().hex, "bot_id": self.bot, "user_id": "operator", "turn_id": tid,
            "tool_name": "Bash", "tool_arguments_json": json.dumps({"command": MARKER}), "subject": MARKER,
            "grant_key": "g", "prompt": MARKER, "caller_context_json": json.dumps({"session_id": sid}), **fields})
        return self._add(row, row.id)

    def question(self, tid, **fields):
        row = PendingQuestion(**{
            "tool_use_id": uuid.uuid4().hex, "bot_id": self.bot, "user_id": "operator", "turn_id": tid,
            "arguments_json": json.dumps({"questions": [{"question": MARKER}]}), **fields})
        return self._add(row, row.tool_use_id)

    def _add(self, row, key):
        with Session(self.engine) as session:
            session.add(row)
            session.commit()
        return key

    def get(self, model, key):
        with Session(self.engine) as session:
            return session.get(model, key)

    def says(self, model, key):
        return MARKER in self.get(model, key).model_dump_json()

    def sweep(self):
        return private_records.sweep(
            self.engine, holds=lambda sid, turn_id: sid in self.open,
            publish=lambda bot, user, event: self.events.append(event))


@pytest.fixture
def rows(delivery_store):  # noqa: F811
    store, _, target = delivery_store
    TurnLogStore(store.config)
    yield Rows(store.engine, target)
    with store.engine.begin() as conn:
        for name in ("tool_approval_requests", "chat_pending_questions"):
            conn.execute(sa_text(f"DELETE FROM {name} WHERE bot_id=:bot"), {"bot": target})


def test_words_go_when_the_session_ends_and_the_decision_stays(rows):
    now = datetime.now(timezone.utc)
    decided = {"status": "approved", "resolved_at": now, "resolved_by": "operator", "resolution_message": MARKER,
               "request_kind": "mcp", "execution_state": "succeeded", "continuation_capable": True,
               "continuation_state": "delivered", "result_json": json.dumps(MARKER),
               "operations_snapshot_json": json.dumps(MARKER), "execution_error": MARKER,
               "continuation_last_error": MARKER, "grant_error": MARKER}
    answered = {"status": "answered", "answer": MARKER, "answer_json": json.dumps([MARKER]), "answered_at": now}
    sid, tid = rows.turn(True)
    other_sid, other_tid = rows.turn(False)
    approval, question = rows.approval(sid, tid, **decided), rows.question(tid, **answered)
    other = rows.approval(other_sid, other_tid, **decided), rows.question(other_tid, **answered)

    rows.open.add(sid)
    assert rows.sweep() == 0 and rows.says(ToolApprovalRequest, approval)

    rows.open.clear()
    assert rows.sweep() == 2 and rows.events == []
    kept = rows.get(ToolApprovalRequest, approval)
    assert not rows.says(ToolApprovalRequest, approval) and not rows.says(PendingQuestion, question)
    assert (kept.tool_name, kept.status, kept.resolved_by, kept.resolved_at) == ("Bash", "approved", "operator", now)
    assert kept.continuation_state == "delivered" and kept.to_api()["tool_arguments"] == {}
    assert rows.get(PendingQuestion, question).status == "answered"
    assert rows.says(ToolApprovalRequest, other[0]) and rows.says(PendingQuestion, other[1])
    assert rows.sweep() == 0


def test_what_is_still_open_is_closed_and_windows_are_told(rows):
    sid, tid = rows.turn(True)
    pending = rows.approval(sid, tid, request_kind="mcp", execution_state="pending", continuation_capable=True,
                            trigger_message_id="m", session_key="k", backend="claude-code", tool_use_id="u",
                            mcp_server="bawthub", invocation_hash="a" * 64)
    live = rows.question(tid, status="awaiting_live", live_deadline=datetime.now(timezone.utc) + timedelta(minutes=5))
    rows.sweep()
    row = rows.get(ToolApprovalRequest, pending)
    assert (row.status, row.execution_state, row.continuation_state) == ("expired", "skipped", "suppressed")
    assert rows.get(PendingQuestion, live).status == "abandoned"
    assert [(e["_type"], e.get("request_id") or e["question_id"]) for e in rows.events] == [
        ("approval_resolved", pending), ("question_answered", live)]
    assert MARKER not in json.dumps(rows.events, default=str)


def test_an_approved_action_finishes_first_and_its_reply_is_not_sent(rows):
    sid, tid = rows.turn(True)
    running = rows.approval(sid, tid, status="approved", request_kind="mcp", execution_state="running",
                            continuation_capable=True)
    assert rows.sweep() == 0 and rows.says(ToolApprovalRequest, running)
    with rows.engine.begin() as conn:
        conn.execute(sa_text("UPDATE tool_approval_requests SET execution_state='succeeded', result_json=:r,"
                             " continuation_state='pending' WHERE id=:id"), {"r": json.dumps(MARKER), "id": running})
    assert rows.sweep() == 1 and not rows.says(ToolApprovalRequest, running)
    assert rows.get(ToolApprovalRequest, running).continuation_state == "suppressed"


def test_a_turn_that_never_bound_its_session_is_found_by_its_caller(rows):
    sid, tid = rows.turn(True, bound=False)
    other_sid, other_tid = rows.turn(False, bound=False)
    private, ordinary = rows.approval(sid, tid), rows.approval(other_sid, other_tid)
    rows.sweep()
    assert not rows.says(ToolApprovalRequest, private) and rows.says(ToolApprovalRequest, ordinary)


def test_one_sweep_failing_does_not_stop_the_others(monkeypatch):
    ran = []

    def down():
        raise ConnectionError("redis")

    monkeypatch.setattr(private_streams, "sweep", down)
    monkeypatch.setattr(private_records, "sweep", lambda: ran.append("records") or down())
    monkeypatch.setattr(private_media, "sweep", lambda: ran.append("media"))
    private_streams.sweep_quietly()
    assert ran == ["records", "media"]
