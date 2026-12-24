"""A private turn ends like any other, and nothing it said reaches the database."""
from __future__ import annotations

import asyncio
import json

import pytest
import redis.asyncio as aioredis
from sqlalchemy import text
from sqlmodel import SQLModel

from agent_bridge.publisher import UNIFIED_EVENTS_PREFIX
from llm_bawt.approval_models import ToolApprovalRequest
from llm_bawt.service.chat_pending_questions import PendingQuestion
from llm_bawt.service.tool_call_store import ToolCallRecord
from llm_bawt.service.turn_terminal_evidence import load_recovery_evidence
from llm_bawt.service.turn_terminal_projection import project_committed_terminal, terminal_message_rows
from llm_bawt.sessions import persistence
from tests.session_lifecycle_pg_fixtures import rig
from tests.test_terminal_publish import private_redis
from tests.test_turn_terminal_protocol import expire, insert_turn, publishing, read

__all__ = ["private_redis", "rig"]
pytestmark = [pytest.mark.integration, pytest.mark.offline_integration]


@pytest.fixture
def private_turn(rig, private_redis, monkeypatch):
    from llm_bawt.service.turn_logs import TurnLogStore
    from tests.pg_isolation import isolated_pg_store

    monkeypatch.setattr(persistence, "_lookup_private", lambda sid: sid == rig.session_id)
    monkeypatch.setattr(persistence, "PRIVATE_HISTORY", persistence.PrivateHistoryStore())
    persistence._private_cache.clear()
    protocol = publishing(isolated_pg_store(TurnLogStore))
    turn = insert_turn(
        protocol.engine, bot_id=rig.bot, user_id=rig.user, history_session_id=rig.session_id,
    )
    persistence.bind_turn_for_session(turn, rig.session_id, rig.bot, rig.user)
    rows = terminal_message_rows(protocol.engine, rig.bot)
    stream = f"{UNIFIED_EVENTS_PREFIX}{rig.bot}:{rig.user}"

    def publish():
        async def run():
            client = aioredis.Redis(unix_socket_path=private_redis, decode_responses=True)
            try:
                await project_committed_terminal(protocol, turn, client, rows_for_bot=lambda bot: rows)
                return [json.loads(fields["payload"]) for _, fields in await client.xrange(stream)]
            finally:
                await client.aclose()

        return asyncio.run(run())

    yield protocol, turn, rows, publish
    persistence.release_turn(turn)
    persistence._private_cache.clear()


def saved_text(protocol, turn, rows) -> str:
    """Everything the database holds about the turn and its bot's messages."""
    with protocol.engine.connect() as connection:
        row = connection.execute(
            text("SELECT to_jsonb(t)::text FROM turn_logs t WHERE id=:id"), {"id": turn}).scalar_one()
        messages = connection.execute(rows.table.select()).mappings().all()
    return row + repr([dict(message) for message in messages])


def finish(protocol, turn):
    lease = protocol.claim(turn)
    protocol.record_progress(lease, request_payload={"messages": [{"content": "hush prompt"}]})
    protocol.write_partial(lease, text_value="hush so far", reasoning="hush thinking")
    assert "hush" not in str(read(protocol.engine, turn).model_dump())
    return protocol.commit(
        lease, status="ok", end_reason="stop", response_text="hush answer", reasoning="hush reasons",
        tool_context="[Read]\nhush file", attachments=[{"asset_id": "hush-asset"}],
        tts_tail={"delta": "hush speech", "tts_offset": 0},
        completion_fields={"tts_text": "hush speech", "changed_files": [{"path": "hush.txt"}]},
    )


def replies():
    [entry] = persistence.PRIVATE_HISTORY._sessions.values()
    return [(message.role, message.content) for message in entry.messages]


def test_the_reply_reaches_open_chats_and_the_session_but_not_the_database(private_turn):
    protocol, turn, rows, publish = private_turn
    result = finish(protocol, turn)
    assert result.won and result.snapshot["response_text"] == "hush answer"
    assert result.snapshot["completion"]["private"] is True  # TASK-4075: shown only in its own pane

    events = str(publish())

    assert "hush answer" in events and "hush speech" in events
    assert replies() == [("system", "[Tool Results]\n[Read]\nhush file"), ("assistant", "hush answer")]
    assert "hush" not in saved_text(protocol, turn, rows)
    row = read(protocol.engine, turn)
    assert (row.status, row.terminal_protocol_state) == ("ok", "published")


def test_repeating_the_delivery_adds_the_reply_once(private_turn):
    protocol, turn, _rows, publish = private_turn
    snapshot = finish(protocol, turn).snapshot
    persistence.persistence_for_session(snapshot["history_session_id"]).add_terminal_reply(snapshot)
    publish()
    assert [role for role, _ in replies()] == ["system", "assistant"]


def test_a_restart_before_delivery_ends_the_turn_and_says_the_reply_is_gone(private_turn, monkeypatch):
    protocol, turn, rows, publish = private_turn
    finish(protocol, turn)
    monkeypatch.setattr(persistence, "PRIVATE_HISTORY", persistence.PrivateHistoryStore())
    persistence.release_turn(turn)

    [event] = publish()

    assert (event["_type"], event["status"]) == ("turn_complete", "error")
    assert event["error_text"] == persistence.PRIVATE_REPLY_LOST and "hush" not in str(event)
    assert "hush" not in saved_text(protocol, turn, rows)


@pytest.mark.parametrize("reopened", [False, True])
def test_a_reply_delivered_late_does_not_bring_the_conversation_back(private_turn, monkeypatch, reopened):
    """The session ends after delivery has read the reply, before it is added."""
    protocol, turn, rows, publish = private_turn
    session_id = finish(protocol, turn).snapshot["history_session_id"]
    load = protocol.load_projection

    def load_then_end(lease):
        projection = load(lease)
        monkeypatch.setattr(protocol, "load_projection", load)
        assert projection.snapshot["response_text"] == "hush answer"
        persistence.PRIVATE_HISTORY.end(session_id)
        if reopened:
            persistence.PRIVATE_HISTORY.claim(session_id, "bot", "user", "a-later-turn")
        return projection

    monkeypatch.setattr(protocol, "load_projection", load_then_end)
    [event] = publish()

    assert (event["_type"], event["status"]) == ("turn_complete", "error")
    assert event["error_text"] == persistence.PRIVATE_REPLY_LOST and "hush" not in str(event)
    assert persistence.PRIVATE_HISTORY.messages(session_id) == []
    assert (session_id in persistence.PRIVATE_HISTORY) is reopened
    assert "hush" not in saved_text(protocol, turn, rows)


@pytest.mark.parametrize("app_stopped", [False, True])
def test_a_session_ended_while_its_reply_is_sent_still_ends_the_turn(
    private_turn, rig, private_redis, monkeypatch, app_stopped,
):
    """The sweep takes the reply off the stream before a chat reads it. With
    ``app_stopped`` the first attempt dies right after sending, and the retry
    finds Redis already has a receipt for this turn."""
    import redis as sync_redis

    from llm_bawt.service import turn_terminal_projection as projection
    from llm_bawt.sessions import private_streams

    monkeypatch.setattr(private_streams, "app_redis", lambda config=None: sync_redis.Redis(
        unix_socket_path=private_redis, decode_responses=True))
    monkeypatch.setattr(persistence, "_publish_command", lambda *a: None)
    protocol, turn, _rows, publish = private_turn
    # Again, now that there is a Redis to list the turn in.
    persistence.bind_turn_for_session(turn, rig.session_id, rig.bot, rig.user)
    finish(protocol, turn)
    send = projection.publish_terminal
    sent = []

    async def send_then_end(redis, **kwargs):
        monkeypatch.setattr(projection, "publish_terminal", send)
        result = await send(redis, **kwargs)
        sent.append(kwargs["completion"]["response_text"])
        await asyncio.to_thread(persistence.end_private_session, rig.session_id, rig.bot)
        if app_stopped:
            raise RuntimeError("the app stopped")
        return result

    monkeypatch.setattr(projection, "publish_terminal", send_then_end)
    if app_stopped:
        with pytest.raises(RuntimeError, match="the app stopped"):
            publish()
        expire(protocol.engine, turn)
    [event] = publish()

    assert sent == ["hush answer"]
    assert (event["_type"], event["status"]) == ("turn_complete", "error")
    assert event["error_text"] == persistence.PRIVATE_REPLY_LOST and "hush" not in str(event)
    assert read(protocol.engine, turn).terminal_protocol_state == "published"


def test_stop_keeps_what_was_said_for_open_chats_only(private_turn):
    protocol, turn, rows, publish = private_turn
    protocol.write_partial(protocol.claim(turn), text_value="hush so far")

    stopped = protocol.interrupt(turn, status="aborted", end_reason="aborted")

    assert stopped.snapshot["completion"]["status"] == "cancelled"
    assert "hush so far" in str(publish())
    assert replies() == [("assistant", "hush so far")]
    assert "hush" not in saved_text(protocol, turn, rows)


def test_recovery_in_the_same_process_reads_the_reply_so_far(private_turn):
    protocol, turn, _rows, _publish = private_turn
    SQLModel.metadata.create_all(protocol.engine, tables=[
        model.__table__ for model in (ToolCallRecord, PendingQuestion, ToolApprovalRequest)])
    protocol.write_partial(protocol.claim(turn), text_value="hush so far", reasoning="hush thinking")
    expire(protocol.engine, turn)
    row = load_recovery_evidence(protocol, protocol.claim(turn)).row
    assert (row.response_text, row.reasoning) == ("hush so far", "hush thinking")
