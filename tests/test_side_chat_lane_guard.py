"""TASK-3887: a side send without an open side session never reaches main."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from llm_bawt.service import dependencies, side_chat
from llm_bawt.service.routes import chat, sessions
from llm_bawt.service.schemas import ChatCompletionRequest, ChatMessage


@pytest.mark.parametrize("session_id,state", [(None, None), ("main", None), ("side", "ended")])
def test_side_send_is_refused_before_anything_runs(monkeypatch, session_id, state):
    service = Mock(_turn_log_store=SimpleNamespace(engine=object()))
    monkeypatch.setattr(chat, "get_service", lambda: service)
    monkeypatch.setattr(sessions, "_owned_session_or_404", AsyncMock(return_value={"id": session_id}))
    monkeypatch.setattr(dependencies, "get_effective_bot_id", lambda bot: bot)
    monkeypatch.setattr(sessions, "_resolve_user", lambda user: user)
    monkeypatch.setattr(side_chat, "read_side_state", lambda engine, sid: state)
    request = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="hi")], stream=True, bot_id="nova",
        user="user", session_id=session_id, lane="side")
    assert "lane" not in request.model_dump()
    http = SimpleNamespace(headers=Mock(get=lambda *a: None, getlist=lambda *a: []),
                           state=SimpleNamespace())
    with pytest.raises(HTTPException) as refused:
        asyncio.run(chat.chat_completions(request, http))
    assert (refused.value.status_code, refused.value.detail) == (409, "side_ended")
    service.chat_completion_stream.assert_not_called()


@pytest.mark.parametrize("message", ["one more thing", "/compact"])
def test_steer_into_a_side_turn_is_refused_before_it_is_stored(message):
    """Stop re-queues a swept steer into main, so side must never accept one."""
    turn = SimpleNamespace(id="t", bot_id="nova", user_id="user", lane="side", ended_at=None,
                           status="streaming", agent_session_key="nova:user:side")
    store = Mock(get_turn=Mock(return_value=turn))
    request = chat.ChatSteerRequest(message_id=str(uuid4()), turn_id="t", bot_id="nova", user_id="user", message=message)
    with pytest.raises(HTTPException) as refused:
        asyncio.run(chat.steer_active_turn(SimpleNamespace(_turn_log_store=store), request))
    assert (refused.value.status_code, refused.value.detail) == (409, "side_busy")
    assert [call[0] for call in store.mock_calls] == ["get_turn"]
