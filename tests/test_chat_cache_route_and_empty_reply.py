"""TASK-3763: chat turns keep one prompt-cache route, and an empty reply is a failed turn."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

from llm_bawt.clients.base import LLMClient
from llm_bawt.clients.grok_client import GrokClient
from llm_bawt.clients.responses_client import ResponsesClient
from llm_bawt.core.base import BaseLLMBawt
from llm_bawt.models.message import Message
from llm_bawt.service.chat_response_adapter import completion_response
from llm_bawt.service.core import ServiceLLMBawt
from llm_bawt.service.turn_stream_finalize import turn_failure_suffix
from llm_bawt.service.turn_stream_context import EMPTY_RESPONSE_ERROR
from llm_bawt.utils.provider_errors import FailedModelReply
from tests.test_job_request_options import _bare
from tests.support.turn_service import (
    _claimed, _isolate, _protocol_admission, _request, _service,
)
from tests.setting_doubles import settings_reader

__all__ = ["_isolate"]

HELLO = [Message(role="user", content="hi")]


def _bot(client, bot_id="fern", user_id="sample-user"):
    bot = ServiceLLMBawt.__new__(ServiceLLMBawt)
    bot.client, bot.bot_id, bot.user_id = client, bot_id, user_id
    bot.config = SimpleNamespace(TEMPERATURE=0.5, TOP_P=1.0, get_model_max_tokens=lambda _alias: 100)
    bot._resolve_setting = settings_reader()
    return bot


def _conv_id(bot_id="fern", user_id="sample-user"):
    client = _bare(GrokClient)
    payload = client._build_base_payload(HELLO, **_bot(client, bot_id, user_id)._chat_request_options())
    return payload["extra_headers"]["x-grok-conv-id"]


def test_grok_chat_sends_one_conv_id_per_bot_and_user():
    assert _conv_id() == _conv_id()
    assert len({_conv_id(), _conv_id(bot_id="moss"), _conv_id(user_id="other")}) == 3
    assert "fern" not in _conv_id() and "sample-user" not in _conv_id()


def test_openai_chat_uses_prompt_cache_key_and_others_send_nothing():
    client = _bare(ResponsesClient)
    payload = client._build_base_payload(HELLO, **client.chat_request_options("c"))
    assert payload["prompt_cache_key"].startswith("llm-bawt:chat:")
    assert LLMClient.chat_request_options(Mock(), "c") == {}


def test_streamed_chat_options_carry_the_route():
    bot = _bot(_bare(GrokClient))
    options = BaseLLMBawt._get_generation_kwargs(bot)
    assert options["cache_routing_key"] == bot._chat_request_options()["cache_routing_key"]
    assert options["max_tokens"] == 100


@pytest.mark.parametrize("reply", ["", "  \n"])
def test_empty_nonstream_chat_reply_fails_the_turn(_isolate, reply):
    service = _service(Mock(return_value=[reply]), model_type="openai")
    with pytest.raises(FailedModelReply, match=EMPTY_RESPONSE_ERROR):
        asyncio.run(service.chat_completion(_claimed(_request())))
    [saved] = service._turn_log_store.ended
    assert (saved["status"], saved["error_text"]) == ("error", EMPTY_RESPONSE_ERROR)
    assert saved["response_text"] == turn_failure_suffix("", EMPTY_RESPONSE_ERROR)  # TASK-4347: a reload shows why
    events = [c.args[2] for c in service._redis_subscriber.publish_tool_event.await_args_list]
    done = [e for e in events if e["_type"] == "turn_complete"]
    assert [(e["status"], e["end_reason"]) for e in done] == [("error", "empty_response")]


def test_agent_turn_without_text_answers_with_an_empty_message(_isolate):
    service = _service(Mock(return_value=[""]))
    response = asyncio.run(service.chat_completion(_claimed(_request())))
    assert response.choices[0].message.content == ""


@pytest.mark.parametrize("winner", ["error", "cancelled"])
def test_protocol_turn_commits_the_empty_reply_unless_stop_won(_isolate, monkeypatch, winner):
    service = _service(Mock(return_value=[""]), model_type="openai")
    protocol, _ = _protocol_admission(service, monkeypatch)
    protocol.commit.return_value = SimpleNamespace(won=winner == "error", snapshot={
        "response_text": "", "completion": {"status": winner, "end_reason": "x"}})
    if winner == "cancelled":
        response = asyncio.run(service.chat_completion(_claimed(_request())))
        assert response.choices[0].finish_reason == "length"
        return
    with pytest.raises(FailedModelReply):
        asyncio.run(service.chat_completion(_claimed(_request())))
    commit = protocol.commit.call_args.kwargs
    assert (commit["status"], commit["end_reason"], commit["error_text"]) == (
        "error", "empty_response", EMPTY_RESPONSE_ERROR)
    protocol.commit.assert_called_once()


def test_api_clients_get_a_502_they_can_retry():
    async def chat_completion(_request):
        raise FailedModelReply(EMPTY_RESPONSE_ERROR)

    with pytest.raises(HTTPException) as caught:
        asyncio.run(completion_response(SimpleNamespace(chat_completion=chat_completion), _request()))
    assert (caught.value.status_code, caught.value.detail) == (502, EMPTY_RESPONSE_ERROR)
