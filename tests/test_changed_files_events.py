"""TASK-3207: conversation changed-file lists published as rows on the owner's row stream."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from llm_bawt.service import changed_files_events as events


def _summary(total: int, turn: str = "t2") -> dict:
    return {"turn_id": turn, "turn_ids": ["t1", turn], "files": [{"path": "a.py"}] * total,
            "total_files": total, "total_additions": total, "total_deletions": 0}


class FakeStore:
    engine = None

    def __init__(self, summaries: dict[str, dict]):
        self.summaries = summaries
        self.reads: list[str] = []

    def uncommitted_changed_files_summaries(self, *, session_id, anchor_turn_id, bot_id, user_id):
        self.reads.append(session_id)
        summary = self.summaries.get(session_id)
        if summary is None:
            return None, _summary(0), _summary(0)
        return session_id, dict(summary), _summary(0, "t1")


def _publisher(summaries: dict[str, dict]):
    subscriber = SimpleNamespace(publish_user_rows_event=AsyncMock(return_value="1-0"))
    service = SimpleNamespace(_redis_subscriber=subscriber, _turn_log_store=FakeStore(summaries))
    publisher = events.ChangedFilesPublisher(service)
    publisher._read = lambda key: (True, *service._turn_log_store.uncommitted_changed_files_summaries(
        session_id=key[2], anchor_turn_id=None, bot_id=key[0], user_id=key[1])[1:])
    return publisher, subscriber


async def _run(publisher):
    await asyncio.sleep(0)
    while publisher._task is not None and not publisher._task.done():
        await publisher._task


def test_turn_end_publishes_rows_to_the_owners_row_stream_only():
    async def scenario():
        publisher, subscriber = _publisher({"s1": _summary(2)})
        publisher.schedule(("bot-a", "user-a", "s1"), sweep=True)
        await _run(publisher)
        subscriber.publish_user_rows_event.assert_awaited_once()
        user, event = subscriber.publish_user_rows_event.await_args.args
        assert user == "user-a"
        assert event["_type"] == "changed_files_changed"
        assert event["session_id"] == "s1" and event["active"] is True
        assert event["summary"]["total_files"] == 2
        assert event["summary"]["bot_id"] == "bot-a" and event["other_summary"]["user_id"] == "user-a"
        assert event["anchor_turn_id"] == "t2" and isinstance(event["at"], int)

    asyncio.run(scenario())


def test_unchanged_aggregates_are_not_republished_but_a_commit_is():
    async def scenario():
        publisher, subscriber = _publisher({"s1": _summary(2)})
        key = ("bot-a", "user-a", "s1")
        publisher.schedule(key, sweep=True)
        await _run(publisher)
        publisher.schedule(key, sweep=True)  # another bot finished; nothing moved here
        await _run(publisher)
        assert subscriber.publish_user_rows_event.await_count == 1
        # A commit in some other turn clears this conversation: the sweep sends it.
        publisher.service._turn_log_store.summaries["s1"] = _summary(0)
        publisher.schedule(None, sweep=True)
        await _run(publisher)
        assert subscriber.publish_user_rows_event.await_count == 2
        assert subscriber.publish_user_rows_event.await_args.args[1]["summary"]["total_files"] == 0

    asyncio.run(scenario())


def test_watched_conversations_include_ones_a_client_read_with_pending_files():
    async def scenario():
        publisher, subscriber = _publisher({"s9": _summary(0)})
        publisher.remember(("bot-b", "user-a", "s9"), _summary(3))  # a window read 3 pending
        publisher.schedule(None, sweep=True)  # some other bot merged the worktree
        await _run(publisher)
        event = subscriber.publish_user_rows_event.await_args.args[1]
        assert event["bot_id"] == "bot-b" and event["summary"]["total_files"] == 0

    asyncio.run(scenario())


def test_forced_write_publishes_even_when_a_reader_already_saw_it():
    async def scenario():
        publisher, subscriber = _publisher({"s1": _summary(1)})
        key = ("bot-a", "user-a", "s1")
        publisher.remember(key, {**_summary(1), "bot_id": "bot-a", "user_id": "user-a"})
        publisher.schedule(key, force=True)
        await _run(publisher)
        subscriber.publish_user_rows_event.assert_awaited_once()

    asyncio.run(scenario())


def test_internal_users_and_oversized_bodies():
    async def scenario():
        publisher, subscriber = _publisher({"s1": _summary(1)})
        publisher.schedule(("bot-a", "_anonymous", "s1"))
        await _run(publisher)
        subscriber.publish_user_rows_event.assert_not_awaited()

    asyncio.run(scenario())
    big = {**_summary(1), "files": [{"path": "x" * 1000}] * 1000}
    event = events.build_event(bot_id="b", user_id="u", session_id="s", active=False, at=1,
                               summary=big, other_summary=_summary(0))
    assert event["reload"] is True and "summary" not in event


def test_after_turn_without_a_service_is_a_no_op(monkeypatch):
    monkeypatch.setattr(events, "_current_service", lambda: None)
    events.after_turn({"bot_id": "b", "user_id": "u", "session_id": "s"})
