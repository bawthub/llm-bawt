"""TASK-3207: conversation changed-file lists published as rows on the owner's row stream."""

from __future__ import annotations

import asyncio
import json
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
        publisher.watch(("bot-b", "user-a", "s9"), _summary(3))  # a window read 3 pending
        publisher.schedule(None, sweep=True)  # some other bot merged the worktree
        await _run(publisher)
        event = subscriber.publish_user_rows_event.await_args.args[1]
        assert event["bot_id"] == "bot-b" and event["summary"]["total_files"] == 0

    asyncio.run(scenario())


def test_forced_write_publishes_even_when_a_reader_already_saw_it():
    async def scenario():
        publisher, subscriber = _publisher({"s1": _summary(1)})
        key = ("bot-a", "user-a", "s1")
        publisher._broadcasted(key, _summary(1))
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


def test_codex_r2_oversized_pending_rows_travel_as_chunks_never_a_reload():
    big = {**_summary(1000), "files": [{"path": f"{i}-" + "x" * 1000} for i in range(1000)]}
    event = events.build_event(bot_id="b", user_id="u", session_id="s", active=False, at=1,
                               summary=big, other_summary=_summary(0))
    assert "reload" not in event and len(event["summary"]["files"]) == 1000
    frames = events.event_frames(event)
    assert len(frames) > 1
    assert all(len(json.dumps(frame)) < events.MAX_EVENT_BYTES for frame in frames)
    assert [frame["chunk"]["index"] for frame in frames] == list(range(len(frames)))
    assert len({frame["chunk"]["id"] for frame in frames}) == 1
    assert json.loads("".join(frame["data"] for frame in frames)) == event
    assert all("reload" not in frame for frame in frames)


def test_codex_r2_publisher_sends_every_chunk_in_order():
    async def scenario():
        big = {**_summary(1000), "files": [{"path": f"{i}-" + "x" * 1000} for i in range(1000)]}
        publisher, subscriber = _publisher({"s1": big})
        publisher.schedule(("bot-a", "user-a", "s1"))
        await _run(publisher)
        frames = [call.args[1] for call in subscriber.publish_user_rows_event.await_args_list]
        assert len(frames) > 1 and all("chunk" in frame for frame in frames)
        assert json.loads("".join(frame["data"] for frame in frames))["summary"]["total_files"] == 1000

    asyncio.run(scenario())


def test_codex_b4_large_history_is_cut_not_turned_into_a_reload():
    history = [{"path": f"f{i}.py", "pad": "x" * 1000} for i in range(2000)]
    summary = {**_summary(1), "history_files": history}
    event = events.build_event(bot_id="b", user_id="u", session_id="s", active=True, at=1,
                               summary=summary, other_summary={**_summary(0), "history_files": history})
    assert "reload" not in event
    assert event["summary"]["total_files"] == 1 and event["summary"]["history_truncated"] is True
    kept = event["summary"]["history_files"]
    assert kept and kept[-1]["path"] == "f1999.py", "keeps the newest history"


def test_codex_b1_one_tabs_read_does_not_suppress_the_broadcast():
    async def scenario():
        publisher, subscriber = _publisher({"s1": _summary(2)})
        key = ("bot-a", "user-a", "s1")
        publisher.schedule(key)
        await _run(publisher)  # both tabs got 2 pending
        publisher.service._turn_log_store.summaries["s1"] = _summary(0)
        events_read = publisher.service._turn_log_store.summaries["s1"]
        publisher.watch(key, events_read)  # tab A reloads and already sees the commit
        publisher.schedule(None, sweep=True)
        await _run(publisher)
        assert subscriber.publish_user_rows_event.await_count == 2, "tab B still needs the cleared rows"

    asyncio.run(scenario())


def test_codex_b2_sweeps_rotate_so_no_watched_chat_is_skipped_forever():
    async def scenario():
        summaries = {f"s{i}": _summary(1) for i in range(25)}
        publisher, subscriber = _publisher(summaries)
        for i in range(25):
            publisher.watch(("bot-a", "user-a", f"s{i}"), _summary(1))
        for _ in range(2):
            publisher.schedule(None, sweep=True)
            await _run(publisher)
        sessions = {call.args[1]["session_id"] for call in subscriber.publish_user_rows_event.await_args_list}
        assert sessions == set(summaries)

    asyncio.run(scenario())


def test_after_turn_without_a_service_is_a_no_op(monkeypatch):
    monkeypatch.setattr(events, "_current_service", lambda: None)
    events.after_turn({"bot_id": "b", "user_id": "u", "session_id": "s"})
