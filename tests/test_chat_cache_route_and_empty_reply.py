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
from llm_bawt.message_authorship import AuthorReference
from llm_bawt.models.message import Message
from llm_bawt.service.chat_response_adapter import completion_response
from llm_bawt.service.core import ServiceLLMBawt
from llm_bawt.service.turn_stream_context import EMPTY_RESPONSE_ERROR, EmptyModelReply
from llm_bawt.tools.blank_reply import BLANK_REPLY_NOTICE
from tests.test_job_request_options import _bare
from tests.test_nonstream_turn_execution import (
    _claimed, _isolate, _protocol_admission, _request, _service,
)

__all__ = ["_isolate"]

HELLO = [Message(role="user", content="hi")]


def _bot(client, bot_id="fern", user_id="sample-user"):
    bot = ServiceLLMBawt.__new__(ServiceLLMBawt)
    bot.client, bot.bot_id, bot.user_id = client, bot_id, user_id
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
    bot.config = SimpleNamespace(TEMPERATURE=0.5, TOP_P=1.0, get_model_max_tokens=lambda _alias: 100)
    bot._resolve_setting = lambda _key, default: default
    options = BaseLLMBawt._get_generation_kwargs(bot)
    assert options["cache_routing_key"] == bot._chat_request_options()["cache_routing_key"]
    assert options["max_tokens"] == 100


def _plain(replies, model_type="openai"):
    client = Mock(model_definition={"type": model_type})
    client.query.side_effect = replies
    client.chat_request_options.side_effect = lambda _c: {"cache_routing_key": "k"}
    bot = _bot(client)
    bot.bot = SimpleNamespace(uses_tools=False)
    bot.tool_format = "none"
    return bot.execute_llm_query(HELLO)[0], client.query


def test_plain_nonstream_chat_carries_the_route_and_retries_an_empty_reply_once():
    reply, query = _plain(["", "Hello!"])
    assert reply == "Hello!" and query.call_count == 2
    assert all(call.kwargs["cache_routing_key"] == "k" for call in query.call_args_list)
    reply, query = _plain(["", " "])
    assert not reply.strip() and query.call_count == 2


def test_agent_backends_are_never_asked_twice():
    reply, query = _plain([""], model_type="claude-code")
    assert reply == "" and query.call_count == 1
    assert "cache_routing_key" not in query.call_args.kwargs


def test_nonstream_tool_loop_carries_the_route(monkeypatch):
    bot = _bot(_bare(GrokClient))
    bot.client.model_definition = {"type": "openai"}
    bot.client.begin_turn_usage = lambda: None
    for name in ("search_client", "ha_native_client", "news_client", "web_fetch_client",
                 "model_lifecycle", "config", "adapter"):
        setattr(bot, name, None)
    bot.tool_format, bot._ha_mode = "native", False
    bot._get_tool_definitions = lambda: [object()]
    seen = {}
    core = "llm_bawt.service.core."
    monkeypatch.setattr(core + "uses_tool_loop", lambda *_a, **_k: True)
    monkeypatch.setattr(core + "warm_mcp_catalog", lambda *_a: None)
    monkeypatch.setattr(core + "mcp_tool_kwargs", lambda *_a: {})
    monkeypatch.setattr("llm_bawt.task_turn_context.mint_mcp_turn_identity", lambda *_a, **_k: None)
    monkeypatch.setattr(core + "query_with_tools", lambda **kw: seen.update(kw) or ("ok", "", []))
    bot.execute_llm_query(HELLO)
    assert seen["generation_kwargs"] == bot._chat_request_options() != {}


@pytest.mark.parametrize("reply", ["", "  \n", BLANK_REPLY_NOTICE])
def test_empty_nonstream_chat_reply_fails_the_turn(_isolate, monkeypatch, reply):
    # Only a delivery with a named sender publishes its lifecycle to open chats.
    monkeypatch.setattr("llm_bawt.service.chat_nonstream.validate_inter_bot_claim",
                        lambda *_: AuthorReference.bot("fixture-sender"))
    service = _service(Mock(return_value=(reply, "", [])), model_type="openai")
    with pytest.raises(EmptyModelReply, match=EMPTY_RESPONSE_ERROR):
        asyncio.run(service.chat_completion(_claimed(_request())))
    final = service._finalize_turn.call_args.kwargs
    assert (final["status"], final["end_reason"], final["response_text"]) == ("error", "empty_response", "")
    assert service._update_turn_log.call_args.kwargs["error_text"] == EMPTY_RESPONSE_ERROR
    events = [c.args[2] for c in service._redis_subscriber.publish_tool_event.await_args_list]
    done = [e for e in events if e["_type"] == "turn_complete"]
    assert [(e["status"], e["end_reason"], e["error_text"]) for e in done] == [
        ("error", "empty_response", EMPTY_RESPONSE_ERROR)]


def test_agent_turn_without_text_still_completes(_isolate):
    service = _service(Mock(return_value=("", "", [])))
    response = asyncio.run(service.chat_completion(_claimed(_request())))
    assert response.choices[0].message.content == ""
    assert service._finalize_turn.call_args.kwargs.get("status", "ok") == "ok"


@pytest.mark.parametrize("winner", ["error", "cancelled"])
def test_protocol_turn_commits_the_empty_reply_unless_stop_won(_isolate, monkeypatch, winner):
    service = _service(Mock(return_value=("", "", [])), model_type="openai")
    protocol, _ = _protocol_admission(service, monkeypatch)
    protocol.commit.return_value = SimpleNamespace(won=winner == "error", snapshot={
        "response_text": "", "completion": {"status": winner, "end_reason": "x"}})
    if winner == "cancelled":
        response = asyncio.run(service.chat_completion(_claimed(_request())))
        assert response.choices[0].finish_reason == "cancelled"
        return
    with pytest.raises(EmptyModelReply):
        asyncio.run(service.chat_completion(_claimed(_request())))
    commit = protocol.commit.call_args.kwargs
    assert (commit["status"], commit["end_reason"], commit["error_text"]) == (
        "error", "empty_response", EMPTY_RESPONSE_ERROR)
    protocol.commit.assert_called_once()


def test_api_clients_get_a_502_they_can_retry():
    async def chat_completion(_request):
        raise EmptyModelReply(EMPTY_RESPONSE_ERROR)

    with pytest.raises(HTTPException) as caught:
        asyncio.run(completion_response(SimpleNamespace(chat_completion=chat_completion), _request()))
    assert (caught.value.status_code, caught.value.detail) == (502, EMPTY_RESPONSE_ERROR)
