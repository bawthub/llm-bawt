"""A terminal's reply stream can also carry what the bot is doing (TASK-4938)."""

import asyncio
import json

import pytest

from llm_bawt.service.reply_stream import turn_events_stream as stream
from tests.test_chat_response_adapter import BODY, _client

BASE = {"turn_id": "t1", "trigger_message_id": "m1", "bot_id": "test-bot", "user_id": "operator", "ts": 5.0}
REPLY = [f"data: {json.dumps({'object': 'chat.completion.chunk', 'id': 'c', 'choices': [{'index': 0, 'delta': {'content': 'hi'}}]})}\n\n",
         "data: [DONE]\n\n"]


class Reader:
    def __init__(self, events, fail=False):
        self._events, self._fail = events, fail

    async def events(self):
        for event in self._events:
            yield event
        if self._fail:
            raise RuntimeError("redis went away")
        await asyncio.Event().wait()


class Subscriber:
    closed = False

    async def close(self):
        self.closed = True


async def _run(events, frames, fail=False):
    async def source():
        for frame in frames:
            await asyncio.sleep(0.01)
            yield frame

    subscriber = Subscriber()
    out = [item async for item in stream.TurnEvents(subscriber, Reader(events, fail)).beside(source())]
    assert subscriber.closed
    return out


def _events(out):
    return [json.loads(item[len(stream.EXTENSION_COMMENT):])["event"] for item in out if item.startswith(":")]


@pytest.mark.parametrize("fail", [False, True])
def test_events_come_beside_the_reply_and_never_change_it(fail):
    out = asyncio.run(_run([
        None, {**BASE, "_type": "upstream_status", "phase": "waiting_model", "text": "x"},
        {**BASE, "_type": "text_delta", "delta": "secret words"}, {**BASE, "_type": "text_delta", "delta": "more"},
        {**BASE, "_type": "turn_usage"},
    ], REPLY, fail))
    assert [item for item in out if not item.startswith(":")] == REPLY
    assert [event["_type"] for event in _events(out)] == ["upstream_status", "text_delta"]
    assert "secret words" not in "".join(out)


def test_a_reply_that_fails_still_fails():
    async def broken():
        yield REPLY[0]
        raise ValueError("no reply")

    async def run():
        return [item async for item in stream.TurnEvents(Subscriber(), Reader([])).beside(broken())]

    with pytest.raises(ValueError, match="no reply"):
        asyncio.run(run())


def test_a_tool_event_keeps_its_words_and_drops_its_contents():
    start = stream.slim_event({
        **BASE, "_type": "tool_event", "event": "tool_start", "tool_name": "Bash", "call_id": "c1", "pending": True,
        "arguments": {"command": "cat private.txt", "description": "Read the file"},
    })
    assert start["arguments"] == {"command": None, "description": "Read the file"}
    assert list(start["arguments"])[-1] == "description"
    end = {**BASE, "_type": "tool_event", "event": "tool_end", "tool_name": "x", "call_id": "c1"}
    assert stream.slim_event({**end, "result": {"status": "requested"}})["result"] == '{"status": "requested"}'
    assert "result" not in stream.slim_event({**end, "result": "y" * 5000})
    assert stream.slim_event({"_type": "tool_event"}) is None


@pytest.mark.parametrize("headers, expected", [({}, 0), ({stream.TURN_EVENTS_HEADER: "comment"}, 1)])
def test_only_a_caller_that_asks_gets_them(monkeypatch, headers, expected):
    opened = []

    async def open_(cls, redis_url, bot_id, user_id):
        opened.append((redis_url, bot_id))
        return cls(Subscriber(), Reader([{**BASE, "_type": "upstream_status", "phase": "reasoning"}]))

    monkeypatch.setattr(stream.TurnEvents, "open", classmethod(open_))
    monkeypatch.setattr("llm_bawt.service.dependencies.get_effective_bot_id", lambda bot_id: bot_id or "test-bot")
    client, service, path = _client(monkeypatch, stream_events=REPLY)
    service.config = None
    service._redis_subscriber = type("Shared", (), {"_redis_url": "redis://events"})()
    with client:
        text = client.post(path, json={**BODY, "stream": True, "user": "operator"}, headers=headers).text
    assert len(opened) == expected
    assert text.count("service.turn_event") == expected
    assert text.replace(REPLY[0], "").count("data: [DONE]") == 1


def test_the_reply_goes_on_when_the_events_cannot_be_read(monkeypatch):
    class Down(Subscriber):
        def __init__(self, _url):
            pass

        async def connect(self):
            raise ConnectionError("no redis")

    monkeypatch.setattr(stream, "RedisSubscriber", Down)
    assert asyncio.run(stream.TurnEvents.open("redis://x", "test-bot", "operator")) is None
