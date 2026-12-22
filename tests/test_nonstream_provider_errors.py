"""TASK-3772: a provider error fails the chat turn, and non-streaming chat uses the bot's settings."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import openai
import pytest
from fastapi import HTTPException

from llm_bawt.clients.openai_client import OpenAIClient
from llm_bawt.clients.responses_client import ResponsesClient
from llm_bawt.models.message import Message
from llm_bawt.service.chat_response_adapter import completion_response
from llm_bawt.service.core import ServiceLLMBawt
from llm_bawt.service.routes import botchat
from llm_bawt.tools.loop import ToolLoop
from llm_bawt.utils.provider_errors import FailedModelReply, ProviderErrorText
from tests.test_job_request_options import _bare
from tests.test_nonstream_turn_execution import (
    _claimed, _isolate, _protocol_admission, _request, _service,
)

__all__ = ["_isolate"]

HELLO = [Message(role="user", content="hi")]
SETTINGS = {"temperature": 0.11, "top_p": 0.22}


def _rate_limited(*_args, **_kwargs):
    response = httpx.Response(429, json={"error": {"message": "slow down"}},
                              request=httpx.Request("POST", "http://provider.test/v1"))
    raise openai.OpenAI(api_key="k", base_url="http://provider.test/v1")._make_status_error_from_response(response)


def _client(cls):
    client = _bare(cls)
    client.config = SimpleNamespace(
        TEMPERATURE=0.5, TOP_P=1.0, SYSTEM_MESSAGE=None, VERBOSE=False, NO_STREAM=False)
    client.client = Mock()
    client.client.responses.create.side_effect = _rate_limited
    client._chat_create_with_fallback = _rate_limited
    client.model_definition = {"type": "openai"}
    client.begin_turn_usage = lambda: None
    return client


def _bot(client, uses_tools=False):
    bot = ServiceLLMBawt.__new__(ServiceLLMBawt)
    bot.client, bot.bot_id, bot.user_id = client, "fern", "sample-user"
    bot.bot = SimpleNamespace(uses_tools=uses_tools)
    bot.tool_format, bot._ha_mode = ("native" if uses_tools else "none"), False
    for name in ("search_client", "ha_native_client", "news_client", "web_fetch_client",
                 "model_lifecycle", "adapter"):
        setattr(bot, name, None)
    bot.config = SimpleNamespace(TEMPERATURE=0.9, TOP_P=0.9, get_model_max_tokens=lambda _alias: 333)
    bot._resolve_setting = lambda key, default: SETTINGS.get(key, default)
    bot._get_tool_definitions = lambda: [object()]
    return bot


@pytest.fixture
def tool_loop(monkeypatch):
    core = "llm_bawt.service.core."
    monkeypatch.setattr(core + "uses_tool_loop", lambda *_a, **_k: True)
    monkeypatch.setattr(core + "warm_mcp_catalog", lambda *_a: None)
    monkeypatch.setattr(core + "mcp_tool_kwargs", lambda *_a: {})
    monkeypatch.setattr("llm_bawt.task_turn_context.mint_mcp_turn_identity", lambda *_a, **_k: None)
    return monkeypatch


@pytest.mark.parametrize("cls", [ResponsesClient, OpenAIClient])
def test_jobs_still_get_error_text_and_chat_gets_a_failure(cls):
    client = _client(cls)
    text = client.query(HELLO, plaintext_output=True, stream=False)
    assert isinstance(text, ProviderErrorText) and text.startswith("ERROR: ") and "429" in text
    with pytest.raises(FailedModelReply, match="slow down") as caught:
        _bot(client).execute_llm_query(HELLO, plaintext_output=True, stream=False)
    assert isinstance(caught.value.__cause__, openai.RateLimitError)
    assert not str(caught.value).startswith("ERROR")


def test_a_bot_may_say_error_itself():
    client = _client(ResponsesClient)
    client.query = lambda *_a, **_k: "ERROR: that is what the log line said."
    assert _bot(client).execute_llm_query(HELLO)[0].startswith("ERROR: that")


def test_text_format_tool_loop_fails_instead_of_answering_with_the_error():
    loop = ToolLoop.__new__(ToolLoop)
    loop.adapter, loop.generation_kwargs = None, {}
    handler = SimpleNamespace(get_stop_sequences=lambda: [])
    with pytest.raises(FailedModelReply, match="slow down"):
        loop._query_llm(_client(OpenAIClient), HELLO, handler, use_native=False)


def test_native_tool_loop_sdk_error_is_the_same_failure(tool_loop):
    tool_loop.setattr("llm_bawt.service.core.query_with_tools", lambda **_kw: _rate_limited())
    with pytest.raises(FailedModelReply, match="slow down"):
        _bot(_client(ResponsesClient), uses_tools=True).execute_llm_query(HELLO)


def test_our_own_bugs_are_not_blamed_on_the_provider(tool_loop):
    def bug(**_kw):
        raise KeyError("ours")

    tool_loop.setattr("llm_bawt.service.core.query_with_tools", bug)
    with pytest.raises(KeyError):
        _bot(_client(ResponsesClient), uses_tools=True).execute_llm_query(HELLO)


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


def test_plain_chat_sends_the_bots_settings():
    client = _client(ResponsesClient)
    client.query = Mock(return_value="Hello!")
    _bot(client).execute_llm_query(HELLO)
    sent = client.query.call_args.kwargs
    assert (sent["temperature"], sent["top_p"], sent["max_tokens"]) == (0.11, 0.22, 333)
    assert sent["cache_routing_key"]


def test_tool_chat_sends_the_bots_settings(tool_loop):
    seen = {}
    tool_loop.setattr("llm_bawt.service.core.query_with_tools", lambda **kw: seen.update(kw) or ("ok", "", []))
    _bot(_client(ResponsesClient), uses_tools=True).execute_llm_query(HELLO)
    sent = seen["generation_kwargs"]
    assert (sent["temperature"], sent["top_p"], sent["max_tokens"]) == (0.11, 0.22, 333)


FAILURE = FailedModelReply("Responses API Error - Error code: 429 - slow down")


def test_failed_turn_is_logged_as_an_error_and_stores_no_reply(_isolate):
    service = _service(Mock(side_effect=FAILURE), model_type="openai")
    with pytest.raises(FailedModelReply):
        asyncio.run(service.chat_completion(_claimed(_request())))
    logged = service._update_turn_log.call_args.kwargs
    assert (logged["status"], logged["end_reason"], logged["error_text"]) == ("error", "upstream_error", str(FAILURE))
    service._finalize_turn.assert_not_called()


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
