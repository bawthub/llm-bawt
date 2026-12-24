"""TASK-2787: the tool-event drain keeps its blocking DB writes off the loop.

An async persistence callback is awaited per message, so a slow write in a
worker thread neither stalls the event loop nor reorders persistence.
"""
import asyncio
import json
import threading
import time

import pytest

from agent_bridge.subscriber import RedisSubscriber


class _FakeRedis:
    def __init__(self, messages):
        self._batches = [[("stream:a", messages)]]
        self.acked = []

    async def xgroup_create(self, *args, **kwargs):
        return True

    async def expire(self, stream, seconds):
        return True

    async def xinfo_groups(self, stream):
        return []

    async def xreadgroup(self, *args, **kwargs):
        if self._batches:
            return self._batches.pop(0)
        await asyncio.sleep(3600)

    async def xack(self, stream_key, group, msg_id):
        self.acked.append(msg_id)


@pytest.mark.asyncio
async def test_async_sink_runs_blocking_writes_off_loop_in_order():
    events = [
        {"_type": "text_delta", "turn_id": "t1", "delta": str(i)} for i in range(5)
    ]
    messages = [(f"{i}-0", {"payload": json.dumps(e)}) for i, e in enumerate(events)]
    sub = RedisSubscriber.__new__(RedisSubscriber)
    sub._redis = _FakeRedis(messages)

    async def _streams():
        return ["stream:a"]

    sub.list_unified_streams = _streams

    loop_thread = threading.get_ident()
    written = []
    write_threads = set()

    def _blocking_write(event):
        write_threads.add(threading.get_ident())
        time.sleep(0.05)  # a slow synchronous commit
        written.append(event["delta"])

    async def sink(event):
        await asyncio.to_thread(_blocking_write, event)

    ticks = 0

    async def _ticker():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.005)

    ticker = asyncio.create_task(_ticker())
    drain = asyncio.create_task(sub.drain_tool_events(sink))
    for _ in range(200):
        if len(sub._redis.acked) == len(messages):
            break
        await asyncio.sleep(0.01)
    drain.cancel()
    ticker.cancel()

    assert written == ["0", "1", "2", "3", "4"]
    assert loop_thread not in write_threads
    # Five 50 ms writes on the loop would freeze the ticker for 250 ms; off
    # the loop it keeps running throughout.
    assert ticks >= 20
    assert sub._redis.acked == [m[0] for m in messages]
