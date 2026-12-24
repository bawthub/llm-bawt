"""A recording stand-in for a turn's one ending, for services with no database.

``FakeTurnStore`` admits every turn and hands out its lease; ``FakeEnding`` is
the ``TurnTerminalProtocol`` its follower then uses. Install both with
``install_fake_ending``; a real ``TurnLogStore`` keeps the real protocol.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

from llm_bawt.service.turn_terminal_protocol import FollowerLease, TurnTerminalProtocol
from tests.empty_sessions_engine import empty_sessions_engine


class FakeTurnStore(SimpleNamespace):
    """``ended`` holds the outcome each turn committed, in order."""

    def __init__(self, **overrides):
        super().__init__(**{
            "engine": empty_sessions_engine(), "ended": [], "progress": [],
            "accept_session_binding": Mock(), "get_turn": Mock(return_value=None),
            "record_in_process_start": Mock(), "changed_files_summary": Mock(return_value=None),
            "set_error_code": Mock(), "session_id": None, **overrides,
        })

    @staticmethod
    def admit(**row) -> FollowerLease:
        return FollowerLease(row["turn_id"], "insert-token", datetime.now(timezone.utc),
                             row.get("assistant_message_id"))


class FakeEnding:
    def __init__(self, store: FakeTurnStore):
        self.store = store

    def renew(self, lease):
        return lease

    def release(self, lease):
        pass

    def bind_history_session(self, lease, *, session_id):
        self.store.session_id = session_id

    def turn_sink(self, turn_id):
        return None

    def write_partial(self, lease, **partial):
        pass

    def record_progress(self, lease, **progress):
        self.store.progress.append(progress)

    def commit(self, lease, **candidate):
        self.store.ended.append(candidate)
        status = candidate["status"]
        self.tail = candidate.get("tts_tail")
        self.published = {
            **(candidate.get("completion_fields") or {}),
            "_type": "turn_complete", "turn_id": lease.turn_id,
            "assistant_message_id": lease.assistant_message_id,
            "session_id": self.store.session_id,
            "status": {"ok": "completed", "aborted": "cancelled"}.get(status, status),
            "end_reason": candidate["end_reason"], "error_text": candidate.get("error_text"),
            "response_text": candidate.get("response_text") or "",
            "token_usage": candidate.get("token_usage"),
        }
        return SimpleNamespace(won=True, snapshot={
            "response_text": self.published["response_text"],
            "history_session_id": self.store.session_id, "completion": self.published,
        })


def install_fake_ending(monkeypatch) -> None:
    from llm_bawt.service import turn_terminal_finalize

    monkeypatch.setattr(
        "llm_bawt.service.turn_terminal_follower.TurnTerminalProtocol",
        lambda store: (FakeEnding if isinstance(store, FakeTurnStore) else TurnTerminalProtocol)(store),
    )
    project = turn_terminal_finalize.project_execution_terminal_from_worker

    def publish(protocol, turn_id, subscriber, loop, *, publish_lock=None):
        if not isinstance(protocol, FakeEnding):
            return project(protocol, turn_id, subscriber, loop, publish_lock=publish_lock)
        events = [{**protocol.tail, "_type": "tts_delta"}] if protocol.tail else []
        for event in [*events, protocol.published]:
            asyncio.run_coroutine_threadsafe(
                subscriber.publish_tool_event(None, None, event), loop,
            ).result(timeout=10)

    monkeypatch.setattr(turn_terminal_finalize, "project_execution_terminal_from_worker", publish)
