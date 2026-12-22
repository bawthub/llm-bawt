"""A run that outlives an app restart keeps streaming and recording (TASK-3745)."""
from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace
import uuid
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import update
from sqlmodel import Session, select

from agent_bridge.events import AgentEvent, AgentEventKind as Kind
from agent_bridge.publisher import RUN_STREAM_PREFIX
from agent_bridge.subscriber import RedisSubscriber
from llm_bawt.agent_backends import agent_bridge
from llm_bawt.service import turn_terminal_recovery as recovery
from llm_bawt.service.changed_files_store import ChangedFilesStore
from llm_bawt.service.llm_response_store import LlmResponseStore
from llm_bawt.service.tool_call_store import ToolCallRecord, ToolCallStore
from llm_bawt.service.turn_execution import turn_executions
from llm_bawt.service.turn_logs import TurnLog
from llm_bawt.service.turn_terminal_follower import TerminalFollower
from llm_bawt.service.turn_terminal_pump import terminal_recovery_pass
from llm_bawt.service.turn_terminal_resume import RunResume, TurnRunResumer
from llm_bawt.service.worker_lifecycle_store import WorkerLifecycleStore
from tests.session_lifecycle_pg_fixtures import rig  # noqa: F401
from tests.test_terminal_projection import history_rows
from tests.test_terminal_publish import private_redis  # noqa: F401
from tests.test_terminal_recovery_pipeline import pipeline  # noqa: F401
from tests.test_terminal_replay import done, event
from tests.test_turn_terminal_protocol import read

DURABLE = "Looking.\n\nFound one."
FULL = "Looking.\n\nFound one.\n\nAll done."


def _final_history(calls):
    """One tool-evidence note with every call once, then one reply."""
    results = "\n\n".join(f"[Bash]\nr{i}" for i in range(1, calls + 1))
    return [("system", f"[Tool Results]\n{results}"), ("assistant", FULL)]


# ── What counts as already handled ──────────────────────────────────────────


def _tool(tool, *, ended=None):
    return SimpleNamespace(tool_use_id=tool, call_id=f"call_{tool}", ended_at=ended)


def _run_event(kind, **fields):
    return AgentEvent.from_dict(event(kind=kind, **fields))


def test_side_effects_before_the_last_recorded_tool_are_skipped_and_later_ones_run():
    before = _run_event(Kind.UPSTREAM_STATUS, raw={"state": "old"})
    steer = _run_event(Kind.STEER_LIFECYCLE, raw={"message_id": "m1"})
    text = _run_event(Kind.ASSISTANT_DELTA)
    boundary = _run_event(Kind.TOOL_START, tool_use_id="t1")
    after = _run_event(Kind.UPSTREAM_STATUS, raw={"state": "new"})
    run = [before, steer, text, boundary, after]

    class Redis:
        async def xrange(self, key, min, max, count):
            return [(f"{i}-0", {"payload": json.dumps(e.to_dict())}) for i, e in enumerate(run)]

    row = SimpleNamespace(agent_session_key="s", agent_request_id="r")
    resume = RunResume(row, [_tool("t1")])
    asyncio.run(resume.locate(Redis()))
    assert [resume.handled(e) for e in run] == [True, False, False, False, False]


def test_a_turn_with_nothing_recorded_replays_everything():
    resume = RunResume(SimpleNamespace(agent_session_key="s", agent_request_id="r"), [])
    asyncio.run(resume.locate(None))
    assert not resume.handled(_run_event(Kind.STEER_LIFECYCLE, raw={}))


# ── A restart in the middle of a run ────────────────────────────────────────


@pytest.fixture
def restart(pipeline, private_redis, monkeypatch):  # noqa: F811
    """A turn cut off after two tool calls, one of them still running."""
    h = pipeline
    engine = h.protocol.engine
    for store in (ToolCallStore, LlmResponseStore, WorkerLifecycleStore, ChangedFilesStore):
        store(engine).ensure_schema()
    row = read(engine, h.turn)
    trigger = str(uuid.uuid4())
    with engine.begin() as conn:
        conn.execute(update(TurnLog).where(TurnLog.id == h.turn).values(
            response_text=DURABLE, trigger_message_id=trigger))
    tools = ToolCallStore(engine)
    for index, offset in ((1, 8), (2, 20)):
        tools.save_start(turn_id=h.turn, bot_id=row.bot_id, user_id=row.user_id, call_id=f"call_t{index}",
                         tool_name="Bash", tool_use_id=f"t{index}", started_at=1.0, text_offset=offset)
    from agent_bridge.tool_results import payload_from_event

    tools.save_result(turn_id=h.turn, call_id="call_t1", tool_use_id="t1", tool_name="Bash",
                      bot_id=row.bot_id, user_id=row.user_id, payload=payload_from_event(None, "r1"),
                      ended_at=2.0, is_error=False, iteration=1)
    service = SimpleNamespace(_turn_log_store=h.protocol.turn_store, config=None)
    live = SimpleNamespace(value=True)

    async def status(**kwargs):
        if not live.value:
            return None, None
        return SimpleNamespace(request_id=row.agent_request_id, backend=row.agent_backend, boot_id="boot",
                               state=SimpleNamespace(value="running")), None

    monkeypatch.setattr(recovery, "BridgeRunProbe",
                        lambda *a, **kw: SimpleNamespace(status=status, abort=h.abort))
    sent = AsyncMock(side_effect=AssertionError("a resumed run is never commanded"))
    monkeypatch.setattr(RedisSubscriber, "send_command", sent)
    monkeypatch.setattr(RedisSubscriber, "send_rpc", sent)

    def run(scenario):
        async def wrapper():
            subscriber = RedisSubscriber(f"unix://{private_redis}")
            monkeypatch.setattr(agent_bridge, "get_agent_subscriber", lambda: subscriber)
            key = RUN_STREAM_PREFIX + row.agent_request_id

            async def add(kind, **fields):
                fields.setdefault("text", None)
                await subscriber._redis.xadd(key, {"payload": json.dumps(event(
                    session_key=row.agent_session_key, kind=kind, **fields))})

            async def call(index, *, start=True, end=True):
                if start:
                    await add(Kind.TOOL_START, tool_name="Bash", tool_use_id=f"t{index}",
                              tool_arguments={"command": f"c{index}"})
                if end:
                    await add(Kind.TOOL_END, tool_name="Bash", tool_use_id=f"t{index}", tool_result=f"r{index}")

            async def published():
                return [json.loads(fields["payload"])
                        for _, fields in await subscriber._redis.xrange(h.stream)]

            async def until(check):
                async with asyncio.timeout(20):
                    while not check(await published()):
                        await asyncio.sleep(0.02)

            async def finish():
                await add(Kind.ASSISTANT_DELTA, text="All done.")
                await add(Kind.ASSISTANT_DONE, text="Looking.Found one.All done.")
                live.value = False
                await subscriber._redis.xadd(key, done({"request_id": row.agent_request_id,
                                                        "backend": row.agent_backend}))

            async def resume():
                resumer = TurnRunResumer(service, h.protocol, asyncio.Event())
                result = await terminal_recovery_pass(h.protocol, subscriber, report_only=False, resume=resumer)
                assert result.errors == 0 and list(resumer.tasks) == [h.turn]
                return resumer.tasks[h.turn]

            await add(Kind.ASSISTANT_DELTA, text="Looking.")
            await call(1)
            await add(Kind.ASSISTANT_DELTA, text="Found one.")
            await call(2, end=False)
            try:
                await scenario(SimpleNamespace(add=add, call=call, published=published, until=until,
                                               finish=finish, resume=resume))
            finally:
                await subscriber.close()
        asyncio.run(wrapper())
        sent.assert_not_awaited()
        h.abort.assert_not_awaited()

    def records():
        with Session(engine) as session:
            return session.exec(select(ToolCallRecord).where(
                ToolCallRecord.turn_id == h.turn).order_by(ToolCallRecord.id)).all()

    return SimpleNamespace(h=h, run=run, records=records, trigger=trigger)


def _tool_events(events, kind):
    return [e["tool_use_id"] for e in events if e.get("event") == kind and not e.get("pending")]


def _spliced(events, text):
    for item in events:
        if item["_type"] == "text_delta":
            text = text[:item["text_offset"]] + item["delta"] + text[item["text_offset"] + len(item["delta"]):]
    return text


@pytest.mark.integration
@pytest.mark.offline_integration
def test_a_run_that_outlives_a_restart_streams_again_and_records_each_call_once(restart):
    r = restart

    async def scenario(app):
        # The app is down: t2 finishes, t3 runs, and a mid-turn message lands.
        await app.call(2, start=False)
        await app.call(3)
        await app.add(Kind.STEER_LIFECYCLE, raw={"message_id": "m1", "state": "started", "origin": "user"})
        task = await app.resume()
        await app.until(lambda events: any(e["_type"] == "steer_lifecycle" for e in events))
        # Still running: Stop must reach the bridge, not only the row.
        execution = turn_executions.get(r.h.turn)
        assert execution.request_id == read(r.h.protocol.engine, r.h.turn).agent_request_id
        assert execution._dispatched
        # Live again, with no reload.
        await app.call(4)
        await app.until(lambda events: "t4" in _tool_events(events, "tool_end"))
        assert read(r.h.protocol.engine, r.h.turn).ended_at is None
        await app.finish()
        await asyncio.wait_for(task, 20)

        events = await app.published()
        assert _tool_events(events, "tool_start") == ["t2", "t3", "t4"]
        assert _tool_events(events, "tool_end") == ["t2", "t3", "t4"]
        assert [e["message_id"] for e in events if e["_type"] == "steer_lifecycle"] == ["m1"]
        assert _spliced(events, DURABLE) == FULL
        assert [e["_type"] for e in events].count("turn_complete") == 1
        assert events[-1]["_type"] == "turn_complete"
        assert {e["trigger_message_id"] for e in events if e.get("event") == "tool_start"} == {r.trigger}

    r.run(scenario)
    records = r.records()
    assert [(row.tool_use_id, row.result_text) for row in records] == [(f"t{i}", f"r{i}") for i in range(1, 5)]
    assert [row.call_id for row in records[:2]] == ["call_t1", "call_t2"]
    # The first call's own record is untouched; later ones share its offsets.
    assert (records[0].started_at, records[0].ended_at) == (1.0, 2.0)
    assert [row.text_offset for row in records] == [8, 20, 20, 20]
    assert [(row["role"], row["content"]) for row in history_rows(r.h.rows)] == _final_history(4)
    assert read(r.h.protocol.engine, r.h.turn).status == "ok"
    assert turn_executions.get(r.h.turn) is None
    r.h.effects.assert_called_once()


@pytest.mark.integration
@pytest.mark.offline_integration
def test_a_second_restart_hands_the_run_on_again_without_repeating_calls(restart):
    r = restart

    async def scenario(app):
        await app.call(2, start=False)
        first = await app.resume()
        await app.until(lambda events: "t2" in _tool_events(events, "tool_end"))
        assert turn_executions.detach_agents()
        await asyncio.wait_for(first, 20)
        row = read(r.h.protocol.engine, r.h.turn)
        assert row.ended_at is None and row.response_text == DURABLE
        assert r.h.turn in r.h.protocol.recoverable_ids()
        await app.call(3)
        second = await app.resume()
        await app.until(lambda events: "t3" in _tool_events(events, "tool_end"))
        await app.finish()
        await asyncio.wait_for(second, 20)
        events = await app.published()
        assert _tool_events(events, "tool_end") == ["t2", "t3"]
        assert [e["_type"] for e in events].count("turn_complete") == 1

    r.run(scenario)
    assert [row.tool_use_id for row in r.records()] == ["t1", "t2", "t3"]
    assert [(row["role"], row["content"]) for row in history_rows(r.h.rows)] == _final_history(3)


@pytest.mark.integration
@pytest.mark.offline_integration
def test_a_mid_turn_message_is_settled_again_although_a_later_tool_was_recorded(restart, monkeypatch):
    r = restart
    settled = []

    async def settle(payload, execution):
        settled.append((payload["steer_rpc_id"], execution.turn_id))

    monkeypatch.setattr(agent_bridge, "_settle_bot_steer", settle)

    async def scenario(app):
        await app.call(2, start=False)
        await app.add(Kind.STEER_LIFECYCLE, raw={
            "message_id": "m1", "state": "started", "origin": "bot", "steer_rpc_id": "rpc1"})
        await app.call(3)
        first = await app.resume()
        await app.until(lambda events: "t3" in _tool_events(events, "tool_end"))
        assert turn_executions.detach_agents()
        await asyncio.wait_for(first, 20)
        second = await app.resume()
        await app.finish()
        await asyncio.wait_for(second, 20)

    r.run(scenario)
    # t3's record alone never proves the message's own write went through.
    assert settled == [("rpc1", r.h.turn)] * 2


@pytest.mark.integration
@pytest.mark.offline_integration
def test_a_cancelled_follower_keeps_the_lease_until_its_worker_has_exited(restart, monkeypatch):
    r = restart
    released_after_exit = []
    release = TerminalFollower.release

    def checked(self):
        # Every worker statement has run once its scope hands the lease back.
        released_after_exit.append(threading.current_thread() is not threading.main_thread()
                                   and self._stop.is_set())
        release(self)

    async def scenario(app):
        await app.call(2, start=False)
        first = await app.resume()
        await app.until(lambda events: "t2" in _tool_events(events, "tool_end"))
        execution = turn_executions.get(r.h.turn)
        monkeypatch.setattr(TerminalFollower, "release", checked)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        async with asyncio.timeout(20):
            while not execution.worker_exited():
                await asyncio.sleep(0.02)
        assert released_after_exit == [True]
        assert r.h.turn in r.h.protocol.recoverable_ids()
        second = await app.resume()
        await app.finish()
        await asyncio.wait_for(second, 20)

    r.run(scenario)
    assert read(r.h.protocol.engine, r.h.turn).status == "ok"
