"""TASK-3772: a provider error fails the chat turn, and chat uses the bot's settings."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import openai
import pytest
from fastapi import HTTPException

from llm_bawt.clients.base import LLMClient
from llm_bawt.clients.openai_client import OpenAIClient
from llm_bawt.clients.responses_client import ResponsesClient
from llm_bawt.models.message import Message
from llm_bawt.service.chat_response_adapter import completion_response
from llm_bawt.service.core import ServiceLLMBawt
from llm_bawt.service.routes import botchat
from llm_bawt.tools.loop import ToolLoop
from llm_bawt.utils.provider_errors import FailedModelReply, ProviderError
from tests.test_job_request_options import _bare
from tests.support.turn_service import (
    _claimed, _isolate, _protocol_admission, _request, _service,
)
from tests.setting_doubles import settings_reader

__all__ = ["_isolate"]

HELLO = [Message(role="user", content="hi")]


def _rate_limited(*_args, **_kwargs):
    response = httpx.Response(429, json={"error": {"message": "slow down"}},
                              request=httpx.Request("POST", "http://provider.test/v1"))
    raise openai.OpenAI(api_key="k", base_url="http://provider.test/v1")._make_status_error_from_response(response)


def _client(cls):
    client = _bare(cls)
    LLMClient.__init__(client, "m", SimpleNamespace(
        TEMPERATURE=0.5, TOP_P=1.0, SYSTEM_MESSAGE=None, VERBOSE=False, NO_STREAM=False,
        PLAIN_OUTPUT=True), {"type": "openai"})
    client.client = Mock()
    client.client.responses.create.side_effect = _rate_limited
    client._chat_create_with_fallback = _rate_limited
    client.begin_turn_usage = lambda: None
    return client


@pytest.mark.parametrize("cls", [ResponsesClient, OpenAIClient])
@pytest.mark.parametrize("stream", [False, True])
def test_a_failed_call_raises_one_error_with_its_status(cls, stream):
    client = _client(cls)
    with pytest.raises(ProviderError, match="API Error - Error code: 429 - .*slow down") as caught:
        client.query(HELLO, plaintext_output=True, stream=stream)
    assert (caught.value.status_code, caught.value.response.status_code) == (429, 429)
    with pytest.raises(openai.RateLimitError, match="slow down"):
        list(client.stream_raw(HELLO))


def test_text_format_tool_loop_fails_instead_of_answering_with_the_error():
    loop = ToolLoop.__new__(ToolLoop)
    loop.adapter, loop.generation_kwargs = None, {}
    handler = SimpleNamespace(get_stop_sequences=lambda: [])
    with pytest.raises(FailedModelReply, match="slow down"):
        loop._query_llm(_client(OpenAIClient), HELLO, handler, use_native=False)


def test_stream_that_breaks_midway_raises_instead_of_adding_error_text():
    def chunks():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hel"))])
        _rate_limited()

    client = _client(OpenAIClient)
    client._usage_chunks = lambda stream: stream
    client._chat_create_with_fallback = lambda _payload: chunks()
    got = []
    with pytest.raises(openai.RateLimitError):
        for piece in client.stream_raw(HELLO):
            got.append(piece)
    assert got == ["Hel"]
    client._chat_create_with_fallback = lambda _payload: chunks()
    with pytest.raises(ProviderError):
        client.query(HELLO, plaintext_output=True, stream=True)


def test_chat_sends_the_bots_settings():
    bot = ServiceLLMBawt.__new__(ServiceLLMBawt)
    bot.client, bot.bot_id, bot.user_id = _client(ResponsesClient), "fern", "sample-user"
    bot.config = SimpleNamespace(TEMPERATURE=0.9, TOP_P=0.9, get_model_max_tokens=lambda _alias: 333)
    settings = {"temperature": 0.11, "top_p": 0.22}
    bot._resolve_setting = settings_reader(settings)
    sent = bot._get_generation_kwargs()
    assert (sent["temperature"], sent["top_p"], sent["max_tokens"]) == (0.11, 0.22, 333)
    assert sent["cache_routing_key"]


FAILURE = FailedModelReply("Responses API Error - Error code: 429 - slow down")


def test_failed_turn_is_logged_as_an_error(_isolate):
    service = _service(Mock(side_effect=FAILURE), model_type="openai")
    with pytest.raises(FailedModelReply):
        asyncio.run(service.chat_completion(_claimed(_request())))
    assert [(turn["status"], turn["error_text"]) for turn in service._turn_log_store.ended] == [
        ("error", str(FAILURE))]


def test_protocol_turn_commits_the_provider_error(_isolate, monkeypatch):
    service = _service(Mock(side_effect=FAILURE), model_type="openai")
    protocol, _ = _protocol_admission(service, monkeypatch)
    protocol.commit.return_value = SimpleNamespace(won=True, snapshot={
        "response_text": "", "completion": {"status": "error", "end_reason": "upstream_error"}})
    with pytest.raises(FailedModelReply):
        asyncio.run(service.chat_completion(_claimed(_request())))
    commit = protocol.commit.call_args.kwargs
    assert (commit["status"], commit["end_reason"], commit["error_text"]) == (
        "error", "upstream_error", str(FAILURE))


@pytest.mark.parametrize("route", ["completions", "botchat"])
def test_callers_get_a_502_with_the_reason(monkeypatch, route):
    async def chat_completion(_request):
        raise FAILURE

    service = SimpleNamespace(chat_completion=chat_completion)
    if route == "botchat":
        monkeypatch.setattr(botchat, "get_service", lambda: service)
        call = botchat.botchat_completions("fern", "sample-user", _request())
    else:
        call = completion_response(service, _request())
    with pytest.raises(HTTPException) as caught:
        asyncio.run(call)
    assert (caught.value.status_code, caught.value.detail) == (502, str(FAILURE))
