"""TASK-684: listeners recreate a Redis consumer group that disappears mid-loop."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from redis.exceptions import ResponseError

from agent_bridge.consumer_group import (
    GroupReader,
    ack_command,
    ensure_group,
    is_missing_group,
)
from agent_bridge.subscriber import RedisSubscriber


def _key(stream_id: str) -> tuple[int, int]:
    ms, _, seq = stream_id.partition("-")
    return int(ms), int(seq or 0)  # Redis accepts a bare "0"


class FakeStreams:
    """The slice of async Redis stream semantics the readers use."""

    def __init__(self) -> None:
        self.streams: dict[str, list[tuple[str, dict]]] = {}
        self.groups: dict[tuple[str, str], str] = {}
        self.read_errors = 0
        self.ttls: dict[str, int] = {}
        self._seq = 0

    def add(self, stream: str, fields: dict) -> str:
        self._seq += 1
        entry_id = f"{self._seq}-0"
        self.streams.setdefault(stream, []).append((entry_id, fields))
        return entry_id

    def delete_group(self, stream: str, group: str) -> None:
        del self.groups[(stream, group)]

    def delete_stream(self, stream: str) -> None:
        self.streams.pop(stream, None)
        for key in [k for k in self.groups if k[0] == stream]:
            del self.groups[key]

    async def exists(self, stream):
        return int(stream in self.streams)

    async def expire(self, stream, seconds):
        self.ttls[stream] = seconds

    async def xgroup_create(self, stream, group, id="$", mkstream=False):
        if stream not in self.streams:
            if not mkstream:
                raise ResponseError("The XGROUP subcommand requires the key to exist.")
            self.streams[stream] = []
        if (stream, group) in self.groups:
            raise ResponseError("BUSYGROUP Consumer Group name already exists")
        entries = self.streams[stream]
        self.groups[(stream, group)] = (entries[-1][0] if entries else "0-0") if id == "$" else id

    async def xreadgroup(self, group, consumer, streams, count=None, block=None):
        out = []
        for stream in streams:
            if (stream, group) not in self.groups:
                self.read_errors += 1
                raise ResponseError(
                    f"NOGROUP No such key '{stream}' or consumer group '{group}' "
                    "in XREADGROUP with GROUP option"
                )
            last = _key(self.groups[(stream, group)])
            fresh = [e for e in self.streams[stream] if _key(e[0]) > last][:count]
            if fresh:
                self.groups[(stream, group)] = fresh[-1][0]
                out.append((stream, fresh))
        if not out:
            await asyncio.sleep(0)  # stands in for BLOCK so loops yield
        return out

    async def xinfo_groups(self, stream):
        if stream not in self.streams:
            raise ResponseError("ERR no such key")
        return [
            {"name": g, "last-delivered-id": last}
            for (s, g), last in self.groups.items() if s == stream
        ]

    async def xack(self, stream, group, msg_id):
        return 1


def _ids(results) -> list[str]:
    return [msg_id for _stream, messages in results for msg_id, _ in messages]


def test_predicate_matches_nogroup_and_missing_key_only():
    assert is_missing_group(ResponseError("NOGROUP No such key 's' or consumer group 'g'"))
    assert is_missing_group(ResponseError("ERR no such key"))
    assert not is_missing_group(ResponseError("WRONGTYPE Operation against a key"))
    assert not is_missing_group(RuntimeError("NOGROUP"))


def test_ensure_group_tolerates_existing_and_raises_other_errors():
    async def run():
        redis = FakeStreams()
        await ensure_group(redis, "s", "g", start_id="0")
        await ensure_group(redis, "s", "g", start_id="0")  # BUSYGROUP swallowed

        class Broken(FakeStreams):
            async def xgroup_create(self, *a, **kw):
                raise ResponseError("READONLY You can't write against a read only replica.")

        with pytest.raises(ResponseError):
            await ensure_group(Broken(), "s", "g", start_id="0")

        # Retired per-window UI groups stay retired (TASK-1582).
        with pytest.raises(ValueError):
            await ensure_group(redis, "s", "ui:window", start_id="$")

    asyncio.run(run())


def test_deleted_group_is_recreated_without_replay_or_loss():
    async def run():
        redis = FakeStreams()
        first = redis.add("cmd", {"n": "1"})
        reader = GroupReader(redis, "bridge", "worker-0", ["cmd"], initial_id="0")
        await reader.ensure()
        assert _ids(await reader.read(count=10, block=1)) == [first]

        redis.delete_group("cmd", "bridge")
        assert await reader.read(count=10, block=1) == []
        assert reader.recreations == 1

        later = redis.add("cmd", {"n": "2"})
        # Resumes after the last entry seen: "1" is not replayed, "2" arrives.
        assert _ids(await reader.read(count=10, block=1)) == [later]
        assert redis.read_errors == 1

    asyncio.run(run())


def test_one_missing_stream_is_one_log_line(caplog):
    """A deleted bot's stream must not look like every chat lost its group (TASK-4181)."""
    chats = ["events:a:user", "events:b:user", "events:gone:user"]

    async def run():
        redis = FakeStreams()
        for chat in chats:
            redis.add(chat, {"n": "1"})
        reader = GroupReader(redis, "persist", "w", chats, initial_id="0", recreate_streams=False)
        await reader.ensure()
        await reader.read(count=10, block=1)

        redis.delete_stream("events:gone:user")
        assert await reader.read(count=10, block=1) == []
        assert reader.streams == chats[:2]
        deleted = list(caplog.records)
        caplog.clear()

        redis.groups.clear()  # every group really lost
        assert await reader.read(count=10, block=1) == []
        later = [redis.add(chat, {"n": "2"}) for chat in chats[:2]]
        assert _ids(await reader.read(count=10, block=1)) == later
        return deleted, list(caplog.records)

    with caplog.at_level("INFO", logger="agent_bridge.consumer_group"):
        deleted, lost = asyncio.run(run())
    assert [(r.levelname, "events:gone:user" in r.getMessage()) for r in deleted] == [("INFO", True)]
    assert "events:a:user" not in deleted[0].getMessage()
    assert [r.levelname for r in lost] == ["WARNING"]
    assert all(chat in lost[0].getMessage() for chat in chats[:2])


def test_deleted_stream_is_recreated():
    async def run():
        redis = FakeStreams()
        reader = GroupReader(redis, "bridge", "worker-0", ["cmd"], initial_id="$")
        await reader.ensure()
        redis.delete_stream("cmd")
        assert await reader.read(count=1, block=1) == []
        entry = redis.add("cmd", {"n": "1"})
        assert _ids(await reader.read(count=1, block=1)) == [entry]

    asyncio.run(run())


@pytest.mark.parametrize("loss", ["group", "stream"])
def test_idle_reader_keeps_command_published_before_recreation(loss):
    """Codex TASK-684 blocker: an ensured reader that never received anything
    must not skip the first command published while its group is gone."""

    async def run():
        redis = FakeStreams()
        redis.add("cmd", {"n": "history"})
        reader = GroupReader(redis, "bridge", "worker-0", ["cmd"], initial_id="$")
        await reader.ensure()
        assert await reader.read(count=10, block=1) == []  # idle

        if loss == "group":
            redis.delete_group("cmd", "bridge")
        else:
            redis.delete_stream("cmd")
        fresh = redis.add("cmd", {"n": "fresh"})  # published BEFORE recovery

        assert await reader.read(count=10, block=1) == []  # NOGROUP -> recreate
        assert _ids(await reader.read(count=10, block=1)) == [fresh]  # no history replay

    asyncio.run(run())


def test_recreate_before_any_read_starts_at_new_entries():
    async def run():
        redis = FakeStreams()
        redis.add("cmd", {"n": "old"})
        reader = GroupReader(redis, "bridge", "worker-0", ["cmd"], initial_id="0")
        # Group never created (e.g. startup creation failed) -> recovered at "$",
        # so a recreated group does not execute historical commands.
        assert await reader.read(count=10, block=1) == []
        new = redis.add("cmd", {"n": "new"})
        assert _ids(await reader.read(count=10, block=1)) == [new]

    asyncio.run(run())


def test_other_response_errors_still_raise():
    class Wrong(FakeStreams):
        async def xreadgroup(self, *a, **kw):
            raise ResponseError("WRONGTYPE Operation against a key holding the wrong kind of value")

    reader = GroupReader(Wrong(), "bridge", "worker-0", ["cmd"], initial_id="0")
    with pytest.raises(ResponseError):
        asyncio.run(reader.read(count=1, block=1))


def test_event_drain_scans_once_per_interval_and_reads_a_new_bot_from_its_start(monkeypatch):
    """TASK-3998: no key scan or group creation per batch, and no lost first event."""
    import json

    from agent_bridge import subscriber as subscriber_module

    monkeypatch.setattr(subscriber_module, "STREAM_DISCOVERY_SECONDS", 0.1)

    async def scenario():
        redis = FakeStreams()
        scans, creates, got = [], [], []
        create = redis.xgroup_create

        async def counted_create(stream, *args, **kwargs):
            creates.append(stream)
            return await create(stream, *args, **kwargs)

        async def list_streams():
            scans.append(True)
            return sorted(redis.streams)

        def event(n):
            return {"payload": json.dumps({"_type": "text_delta", "n": n})}

        redis.xgroup_create = counted_create
        sub = object.__new__(RedisSubscriber)
        sub._redis, sub.list_unified_streams = redis, list_streams
        redis.add("events:a:u", event(0))

        async def sink(data):
            got.append(data["n"])
            if data["n"] < 30:
                redis.add("events:a:u", event(data["n"] + 1))
            elif data["n"] == 30:
                redis.add("events:new:u", event(100))  # before any group exists on it

        task = asyncio.create_task(sub.drain_tool_events(sink))
        async with asyncio.timeout(5):
            while 100 not in got:
                await asyncio.sleep(0.01)
        task.cancel()
        return scans, creates, got

    scans, creates, got = asyncio.run(scenario())
    assert got == [*range(31), 100]
    assert creates == ["events:a:u", "events:new:u"]
    assert len(scans) < 10


@pytest.mark.parametrize("failures,attempts", [(0, 1), (1, 2), (99, 3)])
def test_ack_retries_a_redis_blip_and_never_raises(monkeypatch, failures, attempts):
    monkeypatch.setattr("agent_bridge.consumer_group.asyncio.sleep", AsyncMock())
    calls = []

    async def xack(*args):
        calls.append(args)
        if len(calls) <= failures:
            raise ConnectionError("redis blip")

    asyncio.run(ack_command(SimpleNamespace(xack=xack), "s", "g", "1-0"))
    assert calls == [("s", "g", "1-0")] * attempts
