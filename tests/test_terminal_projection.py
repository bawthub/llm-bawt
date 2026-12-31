"""Real private PG/Redis crash windows between durable terminal projections."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import redis.asyncio as aioredis
from sqlalchemy import select, update

from agent_bridge.terminal_publish import TerminalPublishStatus
from agent_bridge.publisher import UNIFIED_EVENTS_PREFIX
from llm_bawt.sessions.turn_log_schema import TurnLog
from llm_bawt.service.turn_terminal_finalize import project_execution_terminal
from llm_bawt.service.turn_terminal_projection import project_committed_terminal, terminal_message_rows
from llm_bawt.service.turn_terminal_protocol import FollowerFenceLost
from tests.session_lifecycle_pg_fixtures import rig
from tests.support.private_redis import private_redis
from tests.support.terminal_turns import expire, insert_turn, publishing, read

__all__ = ["private_redis", "rig"]
pytestmark = [pytest.mark.integration, pytest.mark.offline_integration]


@pytest.fixture
def projection_case(rig, private_redis):
    from llm_bawt.service.turn_logs import TurnLogStore
    from tests.pg_isolation import isolated_pg_store

    protocol = publishing(isolated_pg_store(TurnLogStore))
    assert protocol.engine is rig.engine
    rows = terminal_message_rows(protocol.engine, rig.bot)
    turn = insert_turn(
        protocol.engine, bot_id=rig.bot, user_id=rig.user, history_session_id=rig.session_id,
    )
    lease = protocol.claim(turn)
    frozen = protocol.commit(
        lease, status="ok", end_reason="stop", response_text="immutable final answer",
        tool_context="[Read]\nimmutable tool result", reasoning="immutable reasoning",
        tts_tail={"delta": "final speech", "tts_offset": 10},
    ).snapshot
    completion = frozen["completion"]
    stream = f"{UNIFIED_EVENTS_PREFIX}{completion['bot_id']}:{completion['user_id']}"

    def run(scenario):
        async def wrapper():
            client = aioredis.Redis(
                unix_socket_path=private_redis, decode_responses=True,
                socket_timeout=5, socket_connect_timeout=5,
            )
            try:
                return await scenario(client)
            finally:
                await client.aclose()

        return asyncio.run(wrapper())

    # rig owns the real private partition/session and removes them at teardown.
    return protocol, rows, turn, frozen, stream, run


def history_rows(rows):
    """Projected rows only; preserve rig's existing user message unchanged."""
    with rows.engine.connect() as connection:
        return list(connection.execute(select(rows.table).where(
            rows.table.c.role.in_(("system", "assistant")),
        ).order_by(rows.table.c.timestamp)).mappings())


def test_nul_bytes_project_once_and_rerun_adds_no_duplicates(rig, private_redis):
    """PostgreSQL rejects U+0000; recovery must still write each row exactly once."""
    from llm_bawt.service.turn_logs import TurnLogStore
    from tests.pg_isolation import isolated_pg_store

    protocol = publishing(isolated_pg_store(TurnLogStore))
    rows = terminal_message_rows(protocol.engine, rig.bot)
    turn = insert_turn(
        protocol.engine, bot_id=rig.bot, user_id=rig.user, history_session_id=rig.session_id,
    )
    protocol.commit(
        # Live shape: NUL inside tool output, which only the JSON snapshot carries.
        protocol.claim(turn), status="ok", end_reason="stop", response_text="answer",
        tool_context="[Bash]\nbinary\x00result",
    )

    async def scenario():
        client = aioredis.Redis(unix_socket_path=private_redis, decode_responses=True)
        try:
            await project_committed_terminal(protocol, turn, client, rows_for_bot=lambda bot: rows)
            first = history_rows(rows)
            # Rerun the projection itself, as a crash before its receipt would.
            snapshot = json.loads(read(protocol.engine, turn).terminal_snapshot_json)
            from llm_bawt.service.turn_terminal_history import project_terminal_history
            project_terminal_history(snapshot, rows)
            return first, history_rows(rows)
        finally:
            await client.aclose()

    first, again = asyncio.run(scenario())
    assert len(first) == 2 and again == first
    assert [r["content"] for r in first] == ["[Tool Results]\n[Bash]\nbinary�result", "answer"]


def test_committed_snapshot_projects_history_then_ordered_completion(projection_case):
    protocol, rows, turn, frozen, stream, run = projection_case

    async def scenario(client):
        assert history_rows(rows) == []
        assert await client.xlen(stream) == 0
        result = await project_committed_terminal(protocol, turn, client)
        assert result.status is TerminalPublishStatus.PUBLISHED
        events = await client.xrange(stream)
        assert [json.loads(fields["payload"])["_type"] for _, fields in events] == [
            "tts_delta", "turn_complete",
        ]
        assert json.loads(events[-1][1]["payload"]) == frozen["completion"]
        assert result.completion_stream_id == events[-1][0]
        assert await project_committed_terminal(protocol, turn, client, rows_for_bot=Mock()) is None

    run(scenario)
    stored = history_rows(rows)
    assert len(stored) == 2
    assert {item["session_id"] for item in stored} == {frozen["history_session_id"]}
    assert stored[1]["content"] == "immutable final answer"
    row = read(protocol.engine, turn)
    assert row.terminal_protocol_state == "published"
    assert row.terminal_history_projected_at and row.terminal_published_stream_id


def test_without_a_redis_publisher_history_is_saved_and_publication_waits(projection_case):
    """TASK-3856: Redis down at app start must not cost the next turn its memory."""
    protocol, rows, turn, frozen, stream, run = projection_case

    async def scenario(client):
        with pytest.raises(RuntimeError, match="Redis publisher"):
            await project_execution_terminal(protocol, turn, None)
        saved = history_rows(rows)
        assert [row["content"] for row in saved][-1] == "immutable final answer"
        row = read(protocol.engine, turn)
        assert row.terminal_history_projected_at and row.terminal_protocol_state != "published"
        expire(protocol.engine, turn)
        result = await project_committed_terminal(protocol, turn, client, rows_for_bot=Mock())
        assert result.status is TerminalPublishStatus.PUBLISHED
        assert history_rows(rows) == saved

    run(scenario)


def test_crash_after_history_before_db_receipt_retries_without_duplicate_rows(projection_case, monkeypatch):
    protocol, rows, turn, frozen, stream, run = projection_case

    async def scenario(client):
        with monkeypatch.context() as patch:
            patch.setattr(protocol, "mark_history_projected", Mock(side_effect=ConnectionError("lost DB write")))
            with pytest.raises(ConnectionError, match="lost DB write"):
                await project_committed_terminal(protocol, turn, client, rows_for_bot=lambda bot: rows)
        original = history_rows(rows)
        assert len(original) == 2
        assert read(protocol.engine, turn).terminal_history_projected_at is None
        assert await client.xlen(stream) == 0
        expire(protocol.engine, turn)
        await project_committed_terminal(protocol, turn, client, rows_for_bot=lambda bot: rows)
        assert history_rows(rows) == original
        assert await client.xlen(stream) == 2

    run(scenario)
    assert json.loads(read(protocol.engine, turn).terminal_snapshot_json) == frozen


def test_a_reply_id_used_twice_saves_both_replies_and_ends_the_retries(projection_case, monkeypatch):
    """TASK-5084: the second save failed every 30 s, and its reply was never in the history."""
    protocol, rows, turn, frozen, stream, run = projection_case
    first = [("[Tool Results]\nfirst tools", "system", "tools_message_id"),
             ("first answer", "assistant", "assistant_message_id")]
    for content, role, key in first:
        rows.insert_terminal(message_id=frozen[key], role=role, content=content, timestamp=100.0,
                             session_id=frozen["history_session_id"])

    async def scenario(client):
        with monkeypatch.context() as patch:
            patch.setattr(protocol, "mark_history_projected", Mock(side_effect=ConnectionError("lost DB write")))
            with pytest.raises(ConnectionError, match="lost DB write"):
                await project_committed_terminal(protocol, turn, client, rows_for_bot=lambda bot: rows)
        expire(protocol.engine, turn)
        result = await project_committed_terminal(protocol, turn, client, rows_for_bot=lambda bot: rows)
        assert result.status is TerminalPublishStatus.PUBLISHED

    run(scenario)
    stored = history_rows(rows)
    assert sorted(row["content"] for row in stored) == sorted([
        "[Tool Results]\nfirst tools", "first answer",
        "[Tool Results]\n[Read]\nimmutable tool result", "immutable final answer",
    ])
    row = read(protocol.engine, turn)
    assert row.assistant_message_id == next(r["id"] for r in stored if r["content"] == "immutable final answer")
    assert row.assistant_message_id != frozen["assistant_message_id"]
    assert row.terminal_protocol_state == "published" and turn not in protocol.recoverable_ids()


@pytest.mark.parametrize("dies", ["before the save", "after the save"])
@pytest.mark.parametrize("edited", [False, True])
def test_a_renamed_reply_stays_renamed_once_the_old_id_is_free(projection_case, monkeypatch, dies, edited):
    """The other message is deleted between a crash and the retry."""
    from llm_bawt.service import turn_terminal_history
    from llm_bawt.service.turn_wipe import wipe_turn

    protocol, rows, turn, frozen, stream, run = projection_case
    rows.insert_terminal(message_id=frozen["assistant_message_id"], role="assistant", content="first answer",
                         timestamp=100.0, session_id=frozen["history_session_id"])
    save = turn_terminal_history.project_terminal_history

    def dies_before_renamed_save(snapshot, target):
        if snapshot["assistant_message_id"] != frozen["assistant_message_id"]:
            raise ConnectionError("died")
        save(snapshot, target)

    async def scenario(client):
        with monkeypatch.context() as patch:
            if dies == "before the save":
                patch.setattr(turn_terminal_history, "project_terminal_history", dies_before_renamed_save)
            else:
                patch.setattr(protocol, "mark_history_projected", Mock(side_effect=ConnectionError("died")))
            with pytest.raises(ConnectionError, match="died"):
                await project_committed_terminal(protocol, turn, client, rows_for_bot=lambda bot: rows)
        renamed = read(protocol.engine, turn).assistant_message_id
        assert renamed != frozen["assistant_message_id"]
        with rows.engine.begin() as connection:
            connection.execute(rows.table.delete().where(rows.table.c.id == frozen["assistant_message_id"]))
            if edited:
                connection.execute(update(rows.table).where(rows.table.c.id == renamed).values(content="edited since"))
        expire(protocol.engine, turn)
        await project_committed_terminal(protocol, turn, client, rows_for_bot=lambda bot: rows)
        assert read(protocol.engine, turn).assistant_message_id == renamed

    run(scenario)
    reply = "edited since" if edited and dies == "after the save" else "immutable final answer"
    assert [row["content"] for row in history_rows(rows)] == [
        "[Tool Results]\n[Read]\nimmutable tool result", reply]
    assert turn not in protocol.recoverable_ids()
    wipe_turn(protocol.engine, turn)
    assert history_rows(rows) == []


def test_a_saved_reply_changed_before_its_receipt_is_kept_and_ends_the_retries(projection_case, monkeypatch):
    protocol, rows, turn, frozen, stream, run = projection_case

    async def scenario(client):
        with monkeypatch.context() as patch:
            patch.setattr(protocol, "mark_history_projected", Mock(side_effect=ConnectionError("lost DB write")))
            with pytest.raises(ConnectionError, match="lost DB write"):
                await project_committed_terminal(protocol, turn, client, rows_for_bot=lambda bot: rows)
        with rows.engine.begin() as connection:
            connection.execute(update(rows.table).where(
                rows.table.c.id == frozen["assistant_message_id"]).values(content="edited since"))
        expire(protocol.engine, turn)
        await project_committed_terminal(protocol, turn, client, rows_for_bot=lambda bot: rows)

    run(scenario)
    assert [row["content"] for row in history_rows(rows)] == [
        "[Tool Results]\n[Read]\nimmutable tool result", "edited since"]
    row = read(protocol.engine, turn)
    assert row.assistant_message_id == frozen["assistant_message_id"]
    assert row.terminal_protocol_state == "published" and turn not in protocol.recoverable_ids()


def test_crash_after_redis_before_db_ack_reuses_original_receipt(projection_case, monkeypatch):
    protocol, rows, turn, frozen, stream, run = projection_case

    async def scenario(client):
        with monkeypatch.context() as patch:
            patch.setattr(protocol, "record_publication", Mock(side_effect=ConnectionError("lost ACK write")))
            with pytest.raises(ConnectionError, match="lost ACK write"):
                await project_committed_terminal(protocol, turn, client, rows_for_bot=lambda bot: rows)
        events = await client.xrange(stream)
        assert len(events) == 2
        original_history = history_rows(rows)
        assert read(protocol.engine, turn).terminal_protocol_state == "projected"
        expire(protocol.engine, turn)
        forbidden_factory = Mock(side_effect=AssertionError("history already durably projected"))
        result = await project_committed_terminal(protocol, turn, client, rows_for_bot=forbidden_factory)
        assert result.status is TerminalPublishStatus.ALREADY_PUBLISHED
        assert result.completion_stream_id == events[-1][0]
        assert await client.xrange(stream) == events
        assert history_rows(rows) == original_history
        forbidden_factory.assert_not_called()

    run(scenario)
    assert read(protocol.engine, turn).terminal_protocol_state == "published"


def test_unbound_setup_failure_projects_without_opening_any_history_store(projection_case):
    protocol, rows, _, frozen, stream, run = projection_case
    completion = frozen["completion"]
    turn = insert_turn(
        protocol.engine, unbound=True, bot_id=completion["bot_id"], user_id=completion["user_id"],
    )
    committed = protocol.commit(
        protocol.claim(turn), status="error", end_reason="setup_error", error_text="setup failed",
    ).snapshot

    async def scenario(client):
        forbidden_factory = Mock(side_effect=AssertionError("must not resolve a session/store"))
        result = await project_committed_terminal(
            protocol, turn, client, rows_for_bot=forbidden_factory,
        )
        assert result.status is TerminalPublishStatus.PUBLISHED
        assert json.loads((await client.xrange(stream))[0][1]["payload"]) == committed["completion"]
        forbidden_factory.assert_not_called()

    run(scenario)
    assert history_rows(rows) == []
    row = read(protocol.engine, turn)
    assert row.history_session_id is None
    assert row.terminal_history_projected_at
    assert row.terminal_protocol_state == "published"


def test_mismatched_history_engine_leaves_durable_retry_without_publication(projection_case):
    protocol, rows, turn, frozen, stream, run = projection_case

    async def scenario(client):
        wrong_rows = Mock(engine=object())
        with pytest.raises(ValueError, match="canonical engine"):
            await project_committed_terminal(protocol, turn, client, rows_for_bot=lambda bot: wrong_rows)
        wrong_rows.insert_terminal.assert_not_called()
        assert history_rows(rows) == []
        assert await client.xlen(stream) == 0
        assert read(protocol.engine, turn).terminal_history_projected_at is None
        expire(protocol.engine, turn)
        result = await project_committed_terminal(protocol, turn, client)
        assert result.status is TerminalPublishStatus.PUBLISHED

    run(scenario)
    assert len(history_rows(rows)) == 2


def test_publication_expiry_still_finishes_history_before_closing_work(projection_case):
    protocol, rows, turn, frozen, stream, run = projection_case
    with protocol.engine.begin() as connection:
        connection.execute(update(TurnLog).where(TurnLog.id == turn).values(
            terminal_publication_deadline=datetime(2000, 1, 1, tzinfo=timezone.utc),
        ))

    async def scenario(client):
        result = await project_committed_terminal(protocol, turn, client, rows_for_bot=lambda bot: rows)
        assert result.status is TerminalPublishStatus.EXPIRED
        assert result.completion_stream_id is None
        assert await client.xlen(stream) == 0
        assert await project_committed_terminal(protocol, turn, client, rows_for_bot=Mock()) is None

    run(scenario)
    assert len(history_rows(rows)) == 2
    row = read(protocol.engine, turn)
    assert row.terminal_protocol_state == "publication_expired"
    assert row.terminal_history_projected_at
    assert turn not in protocol.recoverable_ids()
    assert json.loads(row.terminal_snapshot_json) == frozen


def test_an_install_without_redis_ends_the_turn_once_the_reply_is_saved(projection_case):
    protocol, rows, turn, frozen, _, _ = projection_case
    protocol.turn_store.config = SimpleNamespace(REDIS_URL="")
    result = asyncio.run(project_committed_terminal(protocol, turn, None, rows_for_bot=lambda bot: rows))
    assert result.status is TerminalPublishStatus.EXPIRED
    assert len(history_rows(rows)) == 2
    row = read(protocol.engine, turn)
    assert row.terminal_protocol_state == "publication_expired"
    assert row.terminal_history_projected_at
    assert turn not in protocol.recoverable_ids()


def test_lease_loss_after_redis_ack_cannot_record_stale_owner_receipt(projection_case, monkeypatch):
    protocol, rows, turn, frozen, stream, run = projection_case
    original_record = protocol.record_publication

    def stale_record(lease, *, result):
        expire(protocol.engine, turn)
        return original_record(lease, result=result)

    async def scenario(client):
        with monkeypatch.context() as patch:
            patch.setattr(protocol, "record_publication", stale_record)
            with pytest.raises(FollowerFenceLost):
                await project_committed_terminal(protocol, turn, client, rows_for_bot=lambda bot: rows)
        original_events = await client.xrange(stream)
        assert len(original_events) == 2
        result = await project_committed_terminal(protocol, turn, client, rows_for_bot=Mock())
        assert result.status is TerminalPublishStatus.ALREADY_PUBLISHED
        assert await client.xrange(stream) == original_events

    run(scenario)
    assert read(protocol.engine, turn).terminal_protocol_state == "published"


@pytest.fixture
def heard_events(monkeypatch):
    from llm_bawt.sessions import session_events

    published = []
    monkeypatch.setattr(session_events, "publish_reply_heard", lambda *args: published.append(args))
    return published


@pytest.mark.parametrize("retried", [False, True])
def test_interruption_before_the_reply_is_saved_cuts_it_and_can_be_undone(
    projection_case, heard_events, monkeypatch, retried,
):
    """TASK-3974: a leased turn saved the whole reply over the interruption."""
    from llm_bawt.memory.heard_cut import INTERRUPTION_MARK, PENDING_CUTS
    from llm_bawt.service.heard_reply import keep_full_reply

    protocol, rows, turn, frozen, stream, run = projection_case
    message_id, full = frozen["assistant_message_id"], frozen["response_text"]
    PENDING_CUTS.put(message_id, len("immutable"))

    async def scenario(client):
        if retried:
            with monkeypatch.context() as patch:
                patch.setattr(protocol, "mark_history_projected", Mock(side_effect=ConnectionError("lost")))
                with pytest.raises(ConnectionError):
                    await project_committed_terminal(protocol, turn, client)
            expire(protocol.engine, turn)
        result = await project_committed_terminal(protocol, turn, client)
        assert result.status is TerminalPublishStatus.PUBLISHED

    run(scenario)
    heard = f"immutable{INTERRUPTION_MARK}"
    assert history_rows(rows)[-1]["content"] == heard
    assert read(protocol.engine, turn).response_text == full
    assert PENDING_CUTS.take(message_id) is None
    owner = frozen["completion"]["user_id"]
    assert [event[:4] for event in heard_events] == [(frozen["completion"]["bot_id"], owner, message_id, heard)]
    assert keep_full_reply(protocol.engine, frozen["completion"]["bot_id"], message_id, owner)["content"] == full
    assert history_rows(rows)[-1]["content"] == full


def test_a_wipe_before_the_save_is_not_undone(projection_case, monkeypatch):
    """The turn is wiped after its reply was read and before it is saved."""
    from llm_bawt.service import turn_terminal_projection
    from llm_bawt.service.turn_wipe import wipe_turn

    protocol, rows, turn, _, _, run = projection_case
    save = turn_terminal_projection.save_terminal_reply

    def wiped_first(snapshot, target):
        wipe_turn(protocol.engine, turn)
        return save(snapshot, target)

    monkeypatch.setattr(turn_terminal_projection, "save_terminal_reply", wiped_first)
    with pytest.raises(FollowerFenceLost, match="wiped"):
        run(lambda client: project_committed_terminal(protocol, turn, client))
    assert history_rows(rows) == []


def test_a_wipe_during_the_save_takes_the_saved_reply(projection_case, monkeypatch):
    """The wipe waits for a save already under way, then removes its rows."""
    import threading

    from llm_bawt.service.turn_terminal_history import project_terminal_history
    from llm_bawt.service.turn_wipe import wipe_turn

    protocol, rows, turn, frozen, _, _ = projection_case
    wipe = threading.Thread(target=wipe_turn, args=(protocol.engine, turn))
    insert = rows.insert_terminal

    def insert_during_wipe(**values):
        insert(**values)
        if values["role"] == "assistant":
            wipe.start()
            wipe.join(timeout=0.5)
            assert wipe.is_alive()  # waiting for the turn, not finished underneath the save

    monkeypatch.setattr(rows, "insert_terminal", insert_during_wipe)
    project_terminal_history(frozen, rows)
    wipe.join(timeout=10)
    assert not wipe.is_alive()
    assert history_rows(rows) == []  # the reply and its tool results


def test_interruption_during_the_save_is_not_lost(projection_case, heard_events, monkeypatch):
    """The cut lands after the row commits but before the save looks for it."""
    from llm_bawt.memory.heard_cut import INTERRUPTION_MARK, PENDING_CUTS
    from llm_bawt.service import turn_terminal_projection

    protocol, rows, turn, frozen, stream, run = projection_case
    save = turn_terminal_projection.save_terminal_reply

    def interrupted_save(snapshot, target):
        saved = save(snapshot, target)
        PENDING_CUTS.put(frozen["assistant_message_id"], len("immutable"))
        return saved

    monkeypatch.setattr(turn_terminal_projection, "save_terminal_reply", interrupted_save)
    run(lambda client: project_committed_terminal(protocol, turn, client))
    assert history_rows(rows)[-1]["content"] == f"immutable{INTERRUPTION_MARK}"
    assert len(heard_events) == 1


def test_undo_during_the_save_is_not_cut_again(projection_case, heard_events, monkeypatch):
    """The undo arrives while the save is applying the cut it is undoing."""
    import threading

    from llm_bawt.memory import heard_cut
    from llm_bawt.service.heard_reply import keep_full_reply

    protocol, rows, turn, frozen, stream, run = projection_case
    message_id, full = frozen["assistant_message_id"], frozen["response_text"]
    bot_id, owner = frozen["completion"]["bot_id"], frozen["completion"]["user_id"]
    heard_cut.PENDING_CUTS.put(message_id, len("immutable"))
    apply, undone = heard_cut.apply_pending_cut, []
    undo = threading.Thread(target=lambda: undone.append(
        keep_full_reply(protocol.engine, bot_id, message_id, owner)))

    def undo_after_take(*args):
        heard = apply(*args)
        undo.start()
        undo.join(timeout=0.5)
        assert undo.is_alive()  # waiting for the row, not finished underneath the cut
        return heard

    monkeypatch.setattr(heard_cut, "apply_pending_cut", undo_after_take)
    run(lambda client: project_committed_terminal(protocol, turn, client))
    undo.join(timeout=10)
    assert undone[0]["content"] == full
    assert history_rows(rows)[-1]["content"] == full
    assert heard_cut.PENDING_CUTS.take(message_id) is None


def test_a_failed_cut_still_delivers_the_whole_reply(projection_case, monkeypatch):
    from llm_bawt.service import turn_terminal_projection

    protocol, rows, turn, frozen, stream, run = projection_case
    monkeypatch.setattr(turn_terminal_projection, "cut_reply_to_heard", Mock(side_effect=OSError("no")))

    async def scenario(client):
        result = await project_committed_terminal(protocol, turn, client)
        assert result.status is TerminalPublishStatus.PUBLISHED

    run(scenario)
    assert history_rows(rows)[-1]["content"] == frozen["response_text"]
