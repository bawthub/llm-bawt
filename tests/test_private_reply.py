"""A private reply reaches whoever asked for it, and is still saved nowhere (TASK-4010)."""
import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from llm_bawt.service import chat_response_adapter as adapter
from llm_bawt.service import delivery_reply
from llm_bawt.service.schemas import ChatCompletionRequest, ChatMessage
from llm_bawt.sessions import persistence, private_prompts

REPLY = "The private answer. With a second sentence."
RECEIPT = {"object": "chat.completion.queued", "status": "QUEUED", "delivery_id": "delivery-1",
           "user_message_id": "prompt-1", "bot_id": "test-bot", "user_id": "test-user"}


@pytest.fixture
def store(monkeypatch):
    """A finished private turn, written by the code that writes a real one."""
    held = persistence.PrivateHistoryStore()
    monkeypatch.setattr(persistence, "PRIVATE_HISTORY", held)
    monkeypatch.setattr(persistence, "is_private_session", lambda sid, lookup=None: sid == "private-1")
    persistence.bind_turn_for_session("turn-1", "private-1", "test-bot", "test-user")
    yield held
    persistence.release_turn("turn-1")


def _finish(reply=REPLY, **fields):
    sink = persistence.persistence_for_turn("turn-1")
    history = MagicMock(messages=[])
    sink.add_history_message(history, "user", "secret question", message_id="prompt-1")
    if reply:
        sink.add_history_message(history, "assistant", reply, message_id="reply-1")
    return SimpleNamespace(**sink.turn_log_fields(dict(
        id="turn-1", bot_id="test-bot", user_id="test-user", status="ok", error_text=None,
        ended_at=datetime.now(timezone.utc), trigger_message_id="prompt-1",
        assistant_message_id="reply-1", response_text=reply, animation=None) | fields))


def _service(turn, *, receipt=None, engine=None, reader=None):
    record = SimpleNamespace(
        id="delivery-1", status="DELIVERED", target_bot_id="test-bot", sender_bot_id="test-user",
        author_entity_type="user", author_entity_id="test-user", user_message_id="prompt-1",
        turn_id="turn-1", delivery_mode="turn", target_turn_id=None, last_error=None,
        metadata={"ordinary_chat": {"digest": "test"}})

    async def completion(_request):
        return dict(receipt or RECEIPT)

    async def stream(_request):
        yield f"data: {json.dumps(receipt or RECEIPT)}\n\n"
        yield "data: [DONE]\n\n"

    return SimpleNamespace(
        chat_completion=completion, chat_completion_stream=stream, _default_bot="test-bot",
        config=SimpleNamespace(DEFAULT_USER="test-user"),
        _inter_bot_dispatcher=SimpleNamespace(store=SimpleNamespace(get=lambda _id: record)),
        _turn_log_store=SimpleNamespace(get_turn=lambda _id: turn, engine=engine),
        _redis_subscriber=SimpleNamespace(ui_stream=lambda *_: reader) if reader else None)


def _request(**fields):
    return ChatCompletionRequest(model="test-model", bot_id="test-bot", user="test-user",
                                 messages=[ChatMessage(role="user", content="secret question")], **fields)


async def _stream(service, **fields):
    frames = [frame async for frame in adapter.completion_stream(service, _request(stream=True, **fields))]
    assert frames[-1] == "data: [DONE]\n\n", frames
    return "".join(choice["delta"].get("content") or "" for frame in frames[:-1] if frame.startswith("data: ")
                   for choice in json.loads(frame[6:]).get("choices", []))


IN_FLIGHT = {**RECEIPT, "object": "chat.completion.in_flight", "turn_id": "turn-1"}


@pytest.mark.parametrize("receipt", [RECEIPT, IN_FLIGHT], ids=["queued", "direct"])
def test_a_caller_receives_the_private_reply(store, receipt):
    turn = _finish()
    assert turn.response_text == ""  # The saved row still holds no words.
    service = _service(turn, receipt=receipt)
    response = asyncio.run(adapter.completion_response(service, _request()))
    assert response.choices[0].message.content == REPLY
    assert asyncio.run(_stream(service)) == REPLY


def test_a_lost_private_reply_is_an_error_not_a_blank_answer(store):
    service = _service(_finish())
    store.end("private-1")
    with pytest.raises(adapter.HTTPException) as failure:
        asyncio.run(adapter.completion_response(service, _request()))
    assert (failure.value.status_code, failure.value.detail) == (502, delivery_reply.PRIVATE_REPLY_GONE)


def test_after_a_restart_the_queue_row_tells_a_lost_reply_from_an_empty_one(store, monkeypatch):
    service = _service(_finish(), engine=object())
    persistence.release_turn("turn-1")
    monkeypatch.setattr(private_prompts, "turn_is_private", lambda _engine, _id: True)
    with pytest.raises(adapter.HTTPException):
        asyncio.run(adapter.completion_response(service, _request()))
    monkeypatch.setattr(private_prompts, "turn_is_private", lambda _engine, _id: False)
    response = asyncio.run(adapter.completion_response(service, _request()))
    assert response.choices[0].message.content == ""


def test_a_private_turn_without_text_stays_empty_and_a_stopped_one_keeps_its_partial(store):
    empty = _service(_finish(reply=""))
    assert asyncio.run(adapter.completion_response(empty, _request())).choices[0].message.content == ""
    stopped = _service(_finish(reply="Partial", status="aborted"))
    assert asyncio.run(adapter.completion_response(stopped, _request())).choices[0].message.content == "Partial"


class _Reader:
    """The call's live stream: what was heard before the turn finished."""

    def __init__(self, *deltas):
        self.deltas = deltas

    async def claim(self):
        pass

    async def close(self):
        pass

    async def events(self, *, timeout_s):
        offset = 0
        for delta in self.deltas:
            yield {"_type": "text_delta", "turn_id": "turn-1", "bot_id": "test-bot", "user_id": "test-user",
                   "text_offset": offset, "delta": delta}
            offset += len(delta)


@pytest.mark.parametrize("heard", ["", "The private answer.", REPLY], ids=["nothing", "part", "all"])
def test_a_call_speaks_the_whole_private_reply_once(store, heard):
    turn = _finish()
    finished, turn.ended_at = turn.ended_at, None  # Still running when the call starts to listen.
    service = _service(turn, receipt={**RECEIPT, "busy": False}, reader=_Reader(*filter(None, [heard])))
    seen = []

    def get_turn(_id):
        seen.append(_id)
        if len(seen) > 1:
            turn.ended_at = finished
        return turn

    service._turn_log_store.get_turn = get_turn
    assert asyncio.run(_stream(service, voice_input=True)) == REPLY


def test_speech_during_a_busy_private_turn_waits_for_its_own_reply(store):
    """Private messages never steer, so the call is told it is queued."""
    service = _service(_finish(), receipt={**RECEIPT, "busy": True, "steer_capable": False}, reader=_Reader())
    assert asyncio.run(_stream(service, voice_input=True)) == REPLY


def test_a_message_merged_into_a_private_turn_gets_that_reply(store):
    """TASK-4014: its messages have no saved rows to prove where it went."""
    service = _service(_finish(), engine=object(), receipt={**RECEIPT, "user_message_id": "prompt-2"})
    deliveries = service._inter_bot_dispatcher.store
    deliveries.engine = object()
    record = deliveries.get("delivery-1")
    record.__dict__.update(user_message_id="prompt-2", turn_id="turn-2", delivery_mode="steer",
                           target_turn_id="turn-1", transport_accepted_at=datetime.now(timezone.utc))
    with pytest.raises(adapter.HTTPException):  # not in that conversation
        asyncio.run(adapter.completion_response(service, _request()))
    persistence.persistence_for_turn("turn-1").add_memory_message(None, "user", "and this?", message_id="prompt-2")
    response = asyncio.run(adapter.completion_response(service, _request()))
    assert response.choices[0].message.content == REPLY
    store.end("private-1")
    with pytest.raises(adapter.HTTPException) as failure:
        asyncio.run(adapter.completion_response(service, _request()))
    assert (failure.value.status_code, failure.value.detail) == (502, delivery_reply.PRIVATE_REPLY_GONE)
