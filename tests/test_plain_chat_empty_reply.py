"""A tool-less chat stream that returns only reasoning retries once, then fails as an empty reply."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from llm_bawt.models.message import Message
from llm_bawt.service.schemas import ChatMessage
from tests.test_nonstream_turn_execution import _claimed, _isolate, _request, _service

__all__ = ["_isolate"]

REASONING_ONLY = ({"event": "reasoning", "text": "I should call a tool"},)


def _run(monkeypatch, attempts):
    from llm_bawt.service import chat_streaming
    from llm_bawt.service.turn_stream_finalize import TurnStreamFinalizer
    from llm_bawt.service.turn_stream_worker import TurnStreamWorker

    service = _service(Mock(), model_type="openai")
    llm = service._get_llm_bawt.return_value
    llm.history_manager = SimpleNamespace(_db_backend=SimpleNamespace(
        get_session=lambda _sid: None,
        get_active_session=lambda **_kw: {"id": "thread"},
    ))
    service._turn_log_store.get_turn = Mock(return_value=None)
    service._turn_log_store.reap_other_open_turns = Mock(return_value=[])
    llm.bot.uses_tools = False
    llm._get_generation_kwargs = Mock(return_value={})
    llm.adapter = None
    llm.client.stream_raw = Mock(side_effect=[iter(items) for items in attempts])
    llm.prepare_messages_for_query.return_value = [Message(role="user", content="hi")]
    monkeypatch.setattr(
        chat_streaming, "prepare_stream_request_attachments",
        AsyncMock(return_value=("hi", [], [], None)),
    )
    monkeypatch.setattr(chat_streaming, "ToolEventCoordinator", Mock())
    monkeypatch.setattr(TurnStreamWorker, "_publish_unified", AsyncMock())
    monkeypatch.setattr(
        "llm_bawt.entity_presentation.EntityPresentationResolver",
        lambda *_a: SimpleNamespace(resolve_many_safe=lambda refs: {
            (r.entity_type, r.entity_id): r.to_dict() for r in refs
        }),
    )
    finalized = []
    monkeypatch.setattr(
        TurnStreamFinalizer, "_finalize",
        lambda finalizer, *, prepared_messages: finalized.append(finalizer.ctx),
    )
    request = _claimed(_request().model_copy(update={
        "messages": [ChatMessage(role="user", content="hi")], "stream": True,
    }))

    async def run():
        return [chunk async for chunk in service.chat_completion_stream(request)]

    asyncio.run(run())
    return llm.client.stream_raw, finalized[0]


def test_reasoning_only_reply_retries_once_then_records_empty_response(monkeypatch):
    stream_raw, ctx = _run(monkeypatch, [REASONING_ONLY, REASONING_ONLY])
    assert stream_raw.call_count == 2
    assert ctx.empty_response is True
    assert not ctx.full_response_holder[0]


@pytest.mark.parametrize("second", [("Hello!",)])
def test_reasoning_only_first_attempt_is_retried_invisibly(monkeypatch, second):
    stream_raw, ctx = _run(monkeypatch, [REASONING_ONLY, second])
    assert stream_raw.call_count == 2
    assert ctx.empty_response is False
    assert ctx.full_response_holder[0] == "Hello!"
