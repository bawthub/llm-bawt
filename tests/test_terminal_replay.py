"""Retained replay proof uses disposable Redis, never live run traffic."""
from __future__ import annotations

import asyncio
import json
import random
from types import SimpleNamespace
from unittest.mock import AsyncMock
import uuid

import pytest
import redis.asyncio as aioredis
from redis.exceptions import ConnectionError, ResponseError

from agent_bridge import terminal_replay
from agent_bridge.events import AgentEvent, AgentEventKind
from agent_bridge.publisher import RUN_STREAM_PREFIX
from agent_bridge.run_contract import RunTerminal, TeardownReport
from agent_bridge.terminal_replay import ReplayDisposition, read_retained_run
from tests.support.private_redis import private_redis  # noqa: F401


@pytest.fixture
def replay_case(private_redis):  # noqa: F811
    def run(scenario, *, decode=True):
        async def wrapper():
            client = aioredis.Redis(unix_socket_path=private_redis, decode_responses=decode)
            identity = dict(request_id=uuid.uuid4().hex, session_key="fixture:user", backend="claude-code", boot_id="boot")
            key = RUN_STREAM_PREFIX + identity["request_id"]
            try:
                await scenario(client, identity, key)
            finally:
                await client.delete(key)
                await client.aclose()
        asyncio.run(wrapper())
    return run


def event(**overrides):
    values = dict(event_id=uuid.uuid4().hex, session_key="fixture:user", run_id="sdk-run",
                  kind=AgentEventKind.ASSISTANT_DELTA, origin="system", text="Hello 🙂")
    values.update(overrides)
    return AgentEvent(**values).to_dict()


def done(identity, **overrides):
    values = dict(request_id=identity["request_id"], backend=identity["backend"], boot_id="boot",
                  teardown=TeardownReport(exited=True))
    values.update(overrides)
    return RunTerminal(**values).to_fields()


# These cases launch the same private Redis process/container as
# TestAtomicRedisPublication; keep them in the local integration partition.
@pytest.mark.integration
@pytest.mark.offline_integration
@pytest.mark.parametrize("decode", [True, False])
def test_complete_replay_preserves_events_without_mutation(replay_case, decode):
    async def scenario(client, identity, key):
        original = event()
        await client.xadd(key, {"payload": json.dumps(original)})
        await client.xadd(key, done(identity))
        before = await client.xrange(key)
        result = await read_retained_run(client, **identity)
        assert result.disposition is ReplayDisposition.COMPLETE
        assert len(result.events) == 1 and result.events[0].text == original["text"]
        assert result.terminal.proves_exit
        assert await client.xrange(key) == before
        assert (await read_retained_run(client, **identity)).events == result.events
    replay_case(scenario, decode=decode)


@pytest.mark.integration
@pytest.mark.offline_integration
def test_large_pending_snapshot_is_reused_until_terminal_arrives(replay_case):
    from llm_bawt.service.turn_terminal_fold import fold_retained_run, stopped_mid_reply

    async def scenario(client, identity, key):
        async def append(**kwargs):
            await client.xadd(key, {"payload": json.dumps(event(**kwargs))})

        await append(kind=AgentEventKind.LLM_RESPONSE, raw={"response_id": "r"})
        block = "x" * (256 * 1024)
        for n in range(100):
            await append(kind=AgentEventKind.TOOL_PENDING, tool_use_id=str(n), tool_arguments={"input": block})
            await append(kind=AgentEventKind.FILE_CHANGED, raw={"before": block})
        pending = await read_retained_run(client, **identity)
        assert pending.disposition is ReplayDisposition.PENDING and stopped_mid_reply(pending.events)
        assert await read_retained_run(client, **identity, previous=pending) is pending
        await append(kind=AgentEventKind.ASSISTANT_DONE, text="Finished")
        await client.xadd(key, done(identity))
        complete = await read_retained_run(client, **identity, previous=pending)
        assert fold_retained_run(complete).response_text == "Finished"
    replay_case(scenario)


@pytest.mark.integration
@pytest.mark.offline_integration
@pytest.mark.parametrize("finished", [True, False])
def test_tens_of_thousands_of_progress_updates_do_not_hide_the_ending(replay_case, finished):
    from llm_bawt.service.turn_terminal_fold import fold_retained_run, reply_finished, stopped_mid_reply

    async def scenario(client, identity, key):
        async def append(*events):
            async with client.pipeline(transaction=False) as pipe:
                for item in events:
                    pipe.xadd(key, {"payload": json.dumps(event(**item))})
                await pipe.execute()

        await append({"kind": AgentEventKind.LLM_RESPONSE, "text": None, "raw": {"response_id": "r"}},
                     {"text": "Looking."})
        written = {"input": "x" * 900}
        stamps = {"provider": "claude-code", "model": "claude-opus-5-6", "trigger_message_id": uuid.uuid4().hex}
        for start in range(0, 32_000, 1_000):
            await append(*({"kind": AgentEventKind.TOOL_PENDING, "text": None, "tool_name": "Write",
                            "tool_use_id": f"call-{n // 100}", "tool_arguments": written, **stamps}
                           for n in range(start, start + 1_000)))
        if finished:
            await append({"kind": AgentEventKind.TOOL_END, "text": None, "tool_name": "Write",
                          "tool_use_id": "call-319", "tool_result": "saved"},
                         {"text": "Done."}, {"kind": AgentEventKind.ASSISTANT_DONE, "text": "Looking.Done."})
        await client.xadd(key, done(identity))
        result = await read_retained_run(client, **identity)
        assert result.disposition is ReplayDisposition.COMPLETE and result.terminal.proves_exit
        assert len(result.events) < 400
        assert stopped_mid_reply(result.events) is not finished
        assert reply_finished(result.events) is finished
        if finished:
            content = fold_retained_run(result)
            assert content.response_text == "Looking.\n\nDone."
            assert [tool["result"] for tool in content.tools] == ["saved"]
    replay_case(scenario)


@pytest.mark.integration
@pytest.mark.offline_integration
@pytest.mark.parametrize("fault", [{"session_key": "other:user"}, {"provider": "codex"}, {"event_id": "twice"}])
def test_an_event_that_is_not_kept_is_still_checked(replay_case, monkeypatch, fault):
    monkeypatch.setattr(terminal_replay, "REPLAY_BYTES", 2_000)

    async def scenario(client, identity, key):
        unread = dict(kind=AgentEventKind.FILE_CHANGED, text=None)
        bulk = event(kind=AgentEventKind.TOOL_PENDING, text=None, tool_use_id="t", tool_arguments={"input": "x" * 2_000})
        for item in (bulk, event(text="y", event_id="twice"), event(**unread)):
            await client.xadd(key, {"payload": json.dumps(item)})
        await client.xadd(key, {"payload": json.dumps(event(**unread, **fault))})
        await client.xadd(key, done(identity))
        result = await read_retained_run(client, **identity, max_payload_bytes=2_000)
        assert result.disposition is ReplayDisposition.INVALID
    replay_case(scenario)


@pytest.mark.parametrize("seed", range(200))
def test_compact_evidence_reads_back_the_same_as_the_full_run(seed):
    from llm_bawt.service.turn_terminal_fold import fold_retained_run, reply_finished, stopped_mid_reply

    rng = random.Random(seed)
    kinds = [AgentEventKind.TOOL_PENDING] * 4 + [
        AgentEventKind.ASSISTANT_DELTA, AgentEventKind.REASONING_DELTA, AgentEventKind.LLM_RESPONSE,
        AgentEventKind.TOOL_START, AgentEventKind.TOOL_END, AgentEventKind.TOOL_WITHDRAWN,
        AgentEventKind.TOOL_EXECUTING, AgentEventKind.FILE_CHANGED, AgentEventKind.USAGE_UPDATE,
        AgentEventKind.APPROVAL_REQUIRED, AgentEventKind.SUBAGENT_PROGRESS,
    ]
    items, reply = [], ""
    for _ in range(60):
        kind = rng.choice(kinds)
        item = dict(kind=kind, text=None, provider="claude-code")
        if kind is AgentEventKind.ASSISTANT_DELTA:
            item["text"] = rng.choice(["One.", " \n", "Two", "\n\n"])
            reply += item["text"]
        elif kind is AgentEventKind.REASONING_DELTA:
            item["text"] = "hm "
        elif kind is AgentEventKind.LLM_RESPONSE:
            item["raw"] = {"response_id": rng.choice("ab"), "usage_state": rng.choice(["partial", "final"])}
        elif kind is AgentEventKind.USAGE_UPDATE:
            item["token_usage"] = {"input_tokens": rng.randrange(1, 99)}
        else:
            item["tool_use_id"] = rng.choice(["t1", "t2", "t3", None])
        if kind is AgentEventKind.TOOL_END:
            item.update(tool_name="Read", tool_result=rng.choice([None, "", "ok"]), tool_error=rng.random() < 0.3)
        if rng.random() < 0.2:
            item["parent_tool_use_id"] = "agent"
        items.append(event(**item))
    ending = event(kind=AgentEventKind.ASSISTANT_DONE, text=reply, run_id="run", provider="claude-code",
                   raw=rng.choice([{}, {"end_reason": "aborted"}, {"new_session_ack": {"clean_start": True}},
                                   {"finish_reason": "length"}]))

    def load(rows):
        return [AgentEvent.from_dict(json.loads(json.dumps(row))) for row in rows]

    def compact(events):
        compactor = terminal_replay._Compactor()
        return [item for item in events if compactor.keep(item)]

    def seen(events):
        content = fold_retained_run(terminal_replay.RetainedRun(
            ReplayDisposition.COMPLETE, "test", tuple(events),
            RunTerminal(request_id="r", backend="claude-code", boot_id="boot",
                        teardown=TeardownReport(exited=True))))
        values = dict(vars(content))
        values["tools"] = [{k: v for k, v in tool.items() if k not in ("arguments", "tool_result_payload")}
                           for tool in content.tools]
        values["interactions"] = [(item.kind, item.tool_use_id) for item in content.interactions]
        return values

    assert stopped_mid_reply(compact(load(items))) == stopped_mid_reply(load(items))
    assert reply_finished(compact(load(items))) == reply_finished(load(items))
    assert seen(compact(load([*items, ending]))) == seen(load([*items, ending]))


@pytest.mark.integration
@pytest.mark.offline_integration
def test_missing_is_distinct_from_active_stream(replay_case):
    async def scenario(client, identity, key):
        assert (await read_retained_run(client, **identity)).disposition is ReplayDisposition.MISSING
        await client.xadd(key, {"payload": json.dumps(event())})
        pending = await read_retained_run(client, **identity)
        assert pending.disposition is ReplayDisposition.PENDING and pending.terminal is None
        assert [e.text for e in pending.events] == ["Hello 🙂"]
    replay_case(scenario)


@pytest.mark.integration
@pytest.mark.offline_integration
@pytest.mark.parametrize("deletion", ["head", "middle", "all"])
def test_trim_and_delete_never_prove_complete(replay_case, deletion):
    async def scenario(client, identity, key):
        ids = [await client.xadd(key, {"payload": json.dumps(event())}) for _ in range(3)]
        terminal = await client.xadd(key, done(identity))
        if deletion == "head":
            await client.xtrim(key, maxlen=2, approximate=False)
        elif deletion == "middle":
            await client.xdel(key, ids[1])
        else:
            await client.xdel(key, *ids, terminal)
        result = await read_retained_run(client, **identity)
        assert result.disposition is ReplayDisposition.TRIMMED
        assert result.events == () and result.terminal is None
    replay_case(scenario)


@pytest.mark.integration
@pytest.mark.offline_integration
@pytest.mark.parametrize("fault", ["bare_done", "wrong_request", "wrong_boot", "wrong_backend", "bad_done", "after_done",
                                   "unknown_kind", "wrong_session", "bad_json", "duplicate_event", "forged_terminal"])
def test_invalid_stream_falls_back_instead_of_inventing_success(replay_case, fault):
    async def scenario(client, identity, key):
        item = event()
        fields = done(identity)
        if fault == "wrong_session":
            item["session_key"] = "other:user"
        if fault == "unknown_kind":
            item["kind"] = "future_content_kind"
        if fault == "forged_terminal":
            item["kind"] = "run_terminal"
        await client.xadd(key, {"payload": "not JSON" if fault == "bad_json" else json.dumps(item)})
        if fault == "duplicate_event":
            await client.xadd(key, {"payload": json.dumps(item)})
        if fault == "bare_done":
            fields = {"done": "1"}
        elif fault == "wrong_request":
            fields["request_id"] = "other"
        elif fault == "wrong_boot":
            fields["boot_id"] = "other"
        elif fault == "wrong_backend":
            fields["backend"] = "other"
        elif fault == "bad_done":
            fields["done"] = "false"
        await client.xadd(key, fields)
        if fault == "after_done":
            await client.xadd(key, {"payload": json.dumps(event())})
        result = await read_retained_run(client, **identity)
        assert result.disposition is ReplayDisposition.INVALID
        assert result.events == ()
    replay_case(scenario)


@pytest.mark.integration
@pytest.mark.offline_integration
@pytest.mark.parametrize("limit", [{"max_entries": 1}, {"max_payload_bytes": 1}])
def test_size_limits_are_explicit_not_truncated_success(replay_case, limit):
    async def scenario(client, identity, key):
        await client.xadd(key, {"payload": json.dumps(event())})
        await client.xadd(key, done(identity))
        result = await read_retained_run(client, **identity, **limit)
        assert result.disposition is ReplayDisposition.LIMIT and result.events == ()
    replay_case(scenario)


@pytest.mark.integration
@pytest.mark.offline_integration
def test_acceptance_and_terminal_boot_must_match_even_without_pinned_boot(replay_case):
    async def scenario(client, identity, key):
        await client.xadd(key, {"payload": json.dumps(event(kind=AgentEventKind.RUN_ACCEPTED,
            raw={"request_id": identity["request_id"], "backend": "claude-code", "boot_id": "earlier"}))})
        await client.xadd(key, done(identity))
        identity["boot_id"] = None
        assert (await read_retained_run(client, **identity)).disposition is ReplayDisposition.INVALID
    replay_case(scenario)


def test_transport_failure_is_not_stream_absence():
    client = SimpleNamespace(xinfo_stream=AsyncMock(side_effect=ConnectionError("test transport unavailable")))
    with pytest.raises(ConnectionError):
        asyncio.run(read_retained_run(client, request_id="r", session_key="s", backend="b"))
    client.xinfo_stream.assert_awaited_once()


@pytest.mark.integration
@pytest.mark.offline_integration
def test_a_long_run_is_read_in_pages_and_stops_at_its_byte_budget(replay_case, monkeypatch):
    monkeypatch.setattr(terminal_replay, "PAGE_ENTRIES", 2)

    async def scenario(client, identity, key):
        size = 0
        for index in range(5):
            payload = json.dumps(event(text=str(index)))
            size += len(payload.encode())
            await client.xadd(key, {"payload": payload})
        await client.xadd(key, done(identity))
        result = await read_retained_run(client, **identity, max_payload_bytes=size)
        assert result.disposition is ReplayDisposition.COMPLETE
        assert [item.text for item in result.events] == list("01234")
        reads = []
        xrange = client.xrange

        async def counted(*args, **kwargs):
            reads.append(1)
            return await xrange(*args, **kwargs)

        client.xrange = counted
        assert (await read_retained_run(client, **identity, max_payload_bytes=1)).disposition is ReplayDisposition.LIMIT
        assert len(reads) == 1
        assert (await read_retained_run(client, **identity, max_entries=1)).disposition is ReplayDisposition.LIMIT
        assert len(reads) == 1
    replay_case(scenario)


@pytest.mark.integration
@pytest.mark.offline_integration
def test_a_trim_during_the_read_never_proves_complete(replay_case, monkeypatch):
    monkeypatch.setattr(terminal_replay, "PAGE_ENTRIES", 2)

    async def scenario(client, identity, key):
        for _ in range(3):
            await client.xadd(key, {"payload": json.dumps(event())})
        await client.xadd(key, done(identity))
        xrange = client.xrange

        async def trimming(*args, **kwargs):
            rows = await xrange(*args, **kwargs)
            await client.xtrim(key, maxlen=2, approximate=False)
            return rows

        client.xrange = trimming
        assert (await read_retained_run(client, **identity)).disposition is ReplayDisposition.TRIMMED
    replay_case(scenario)


@pytest.mark.integration
@pytest.mark.offline_integration
def test_wrong_key_type_is_not_stream_absence(replay_case):
    async def scenario(client, identity, key):
        await client.set(key, "wrong-type")
        with pytest.raises(ResponseError):
            await read_retained_run(client, **identity)
    replay_case(scenario)
