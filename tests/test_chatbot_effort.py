"""TASK-4345: a bot's saved thinking level reaches its model, on every chat route,
and a level the model doesn't accept is neither offered nor sent."""
from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import httpx
import pytest

from llm_bawt.agent_backends.call_effort import effort_in_call
from llm_bawt.clients.grok_client import GrokClient
from llm_bawt.clients.openai_client import OpenAIClient
from llm_bawt.clients.responses_client import ResponsesClient
from llm_bawt.core.base import BaseLLMBawt
from llm_bawt.models.message import Message
from llm_bawt.service.routes import model_catalog
from llm_bawt.shared import openrouter_models
from llm_bawt.shared.reasoning_effort import AGENT_EFFORTS, agent_efforts, chat_efforts
from tests.test_anthropic_chat_client import _client as messages_client, _reply
from tests.test_chat_cache_route_and_empty_reply import _bot
from tests.test_job_request_options import _bare
from tests.test_model_consolidation import _run_init_bot

HELLO = [Message(role="system", content="Be brief."), Message(role="user", content="hi")]
CLAUDE_LEVELS = ["max", "xhigh", "high", "medium", "low"]
PUBLISHED = {
    "deepseek/deepseek-v4.1-flash": {"mandatory": False, "supported_efforts": ["max", "high", "low", "none"]},
    "anthropic/claude-opus-5.6": {"mandatory": True, "supported_efforts": CLAUDE_LEVELS},
    "anthropic/claude-haiku-5.5": {"mandatory": False, "supported_efforts": [*CLAUDE_LEVELS, "none"]},
    "openai/gpt-6-luna": {"mandatory": False, "supported_efforts": [*CLAUDE_LEVELS, "none"]},
    "x-ai/grok-4.7": {"mandatory": True, "supported_efforts": ["xhigh", "high", "medium", "low"]},
    "z-ai/glm-5.4": {"mandatory": True, "supported_efforts": ["max", "high", "low"]},
    "maker/switch-only": {"mandatory": False},
    "maker/always-on": {"mandatory": True},
    "maker/plain": None,
}


@pytest.fixture(autouse=True)
def published(monkeypatch):
    listing = {"data": [{"id": key, "reasoning": value} for key, value in PUBLISHED.items()]}
    monkeypatch.setattr(openrouter_models.httpx, "get",
                        lambda *_a, **_k: NS(raise_for_status=lambda: None, json=lambda: listing))
    monkeypatch.setattr(openrouter_models, "_models", {})
    monkeypatch.setattr(openrouter_models, "_refresh_at", float("-inf"))
    openrouter_models._known()


def route(vendor, model, protocol="chat-completions"):
    return {"access_vendor": vendor, "upstream_model_id": model, "protocol": protocol}


DEEPSEEK = route("openrouter", "deepseek/deepseek-v4.1-flash")


def options(client, model_definition, effort):
    """What the bot's saved level adds to one chat turn's request."""
    client.model_definition = model_definition
    bot = _bot(client)
    bot.bot = NS(agent_backend_config={"effort": effort} if effort else {})
    return BaseLLMBawt._get_generation_kwargs(bot)


@pytest.mark.parametrize(("where", "chat", "agent"), [
    (DEEPSEEK, ("none", "low", "high", "max"), ("low", "high", "max")),
    (route("openrouter", "deepseek/deepseek-v4.1-flash:nitro"), ("none", "low", "high", "max"), ("low", "high", "max")),
    # Opus can't stop thinking, so Off is never offered.
    (route("anthropic", "claude-opus-5-6[1m]", "anthropic-messages"), AGENT_EFFORTS, AGENT_EFFORTS),
    (route("anthropic", "claude-haiku-5-5", "anthropic-messages"), ("none", *AGENT_EFFORTS), AGENT_EFFORTS),
    (route("openai", "gpt-6-luna", "responses"), ("none", *AGENT_EFFORTS), AGENT_EFFORTS),
    (route("xai", "grok-4.7"), ("low", "medium", "high", "xhigh"), ("low", "medium", "high", "xhigh")),
    (route("openrouter", "maker/switch-only"), ("none",), ()),
    (route("openrouter", "maker/always-on"), (), ()),
    (route("openrouter", "maker/plain"), (), ()),
    # OpenAI's chat-completions API refuses an effort next to tools.
    (route("openai", "gpt-6-luna"), (), AGENT_EFFORTS),
    # Nobody publishes these: a chat bot gets no choice, an agent keeps all of its own.
    (route("openrouter", "maker/unlisted"), (), AGENT_EFFORTS),
    (route("local", "qwen4-coder"), (), AGENT_EFFORTS),
    ({}, (), AGENT_EFFORTS),
])
def test_only_levels_the_model_accepts_are_offered(where, chat, agent):
    assert chat_efforts(where) == chat
    assert agent_efforts(where) == agent


@pytest.mark.parametrize(("saved", "sent"), [
    ("none", {"reasoning": {"effort": "none"}}), ("low", {"reasoning": {"effort": "low"}}),
    ("medium", None), ("", None), ("bogus", None),
])
def test_openrouter_turn_carries_the_level(saved, sent):
    client = _bare(OpenAIClient)
    client._is_official_openai = False
    payload = client._build_query_payload(HELLO, stream=True, **options(client, DEEPSEEK, saved))
    assert payload.get("extra_body") == sent


@pytest.mark.parametrize(("model", "saved", "ceiling", "sent"), [
    # Nobody chose one: silence on the line is the only thing thinking would add.
    ("deepseek/deepseek-v4.1-flash", "", "medium", "none"),
    ("z-ai/glm-5.4", "", "medium", "low"),
    ("maker/unlisted", "", "medium", None),
    # One chosen for the bot is only ever lowered to the most a call allows.
    ("deepseek/deepseek-v4.1-flash", "low", "medium", "low"),
    ("deepseek/deepseek-v4.1-flash", "none", "medium", "none"),
    ("deepseek/deepseek-v4.1-flash", "max", "high", "high"),
    ("deepseek/deepseek-v4.1-flash", "max", "medium", "low"),
    ("deepseek/deepseek-v4.1-flash", "", "off", None),
    ("deepseek/deepseek-v4.1-flash", "max", "off", "max"),
])
def test_a_chat_bot_thinks_less_about_what_is_said_in_a_call(model, saved, ceiling, sent):
    client = _bare(OpenAIClient)
    client.model_definition = route("openrouter", model)
    bot = _bot(client)
    bot.bot, bot._in_call = NS(agent_backend_config={"effort": saved}), True
    bot._resolve_setting = {"call_max_effort": ceiling}.get
    assert BaseLLMBawt._chat_request_options(bot).get("reasoning") == (sent and {"effort": sent})


def test_a_level_the_new_model_lacks_falls_back_to_its_default():
    client = _bare(OpenAIClient)
    assert "reasoning" in options(client, DEEPSEEK, "none")
    assert "reasoning" not in options(client, route("openrouter", "z-ai/glm-5.4"), "none")


def test_the_retry_after_a_dropped_stream_keeps_the_level(monkeypatch):
    client = _bare(OpenAIClient)
    asked = []

    def create(payload):
        asked.append(payload)
        if payload["stream"]:
            raise httpx.RemoteProtocolError("incomplete chunked read")
        message = NS(content="hi", tool_calls=None)
        return NS(choices=[NS(message=message, finish_reason="stop")], usage=None)

    monkeypatch.setattr(client, "_chat_create_with_fallback", create)
    monkeypatch.setattr(client, "_is_stream_disconnect_error", lambda _error: True)
    assert list(client.stream_with_tools(HELLO, **options(client, DEEPSEEK, "low"))) == ["hi"]
    assert [payload["extra_body"] for payload in asked] == [{"reasoning": {"effort": "low"}}] * 2


@pytest.mark.parametrize(("cls", "where", "saved", "sent"), [
    (ResponsesClient, route("openai", "gpt-6-luna", "responses"), "none", {"effort": "none"}),
    (ResponsesClient, route("openai", "gpt-6-luna", "responses"), "", None),
    (GrokClient, route("xai", "grok-4.7"), "xhigh", {"effort": "xhigh"}),
    (GrokClient, route("xai", "grok-4.7"), "none", None),
])
def test_responses_turn_carries_the_level(cls, where, saved, sent):
    client = _bare(cls)
    assert client._build_base_payload(HELLO, **options(client, where, saved)).get("reasoning") == sent


@pytest.mark.parametrize(("model", "saved", "thinking", "output_config"), [
    ("claude-haiku-5-5", "none", {"type": "disabled"}, None),
    ("claude-haiku-5-5", "low", {"type": "adaptive", "display": "summarized"}, {"effort": "low"}),
    ("claude-opus-5-6", "none", {"type": "adaptive", "display": "summarized"}, None),
    ("claude-opus-5-6", "", {"type": "adaptive", "display": "summarized"}, None),
])
def test_messages_turn_carries_the_level(model, saved, thinking, output_config):
    client, sent = messages_client(_reply([{"type": "text", "text": "ok"}], "end_turn"))
    list(client.stream_with_tools(
        HELLO, **options(client, route("anthropic", model, "anthropic-messages"), saved)))
    assert sent[0]["thinking"] == thinking
    assert sent[0].get("output_config") == output_config


@pytest.mark.parametrize(("model", "saved", "kept"), [
    ("deepseek/deepseek-v4.1-flash", "high", "high"),
    ("deepseek/deepseek-v4.1-flash", "xhigh", None),
    ("maker/unlisted", "xhigh", "xhigh"),
])
def test_an_agent_bot_drops_a_level_its_model_refuses(monkeypatch, model, saved, kept):
    bot = NS(agent_backend="claude-code", agent_backend_config={"effort": saved}, default_model="m")
    client = _run_init_bot(monkeypatch, bot, {"m": {
        "type": "claude-code", "model_id": f"openrouter/{model}", **route("openrouter", model)}}).client
    assert client._bot_config.get("effort") == kept


def test_the_call_ceiling_picks_a_level_the_model_has():
    assert effort_in_call("high", "medium", "openrouter-anthropic", ("low", "high", "max")) == "low"
    assert effort_in_call("max", "low", "openrouter-anthropic", ("high", "max")) == "high"
    assert effort_in_call(None, "medium", "anthropic-oauth", ()) is None


@pytest.mark.parametrize(("query", "levels"), [
    ({"harness": "chat"}, ["none", "low", "high", "max"]),
    ({"agent_backend": "claude-code"}, ["low", "high", "max"]),
    ({}, None),
])
def test_the_endpoint_list_names_the_levels_for_the_runtime(monkeypatch, query, levels):
    row = {"id": 1, "access_path_id": 1, "access_path_key": "openrouter-chat", "base_url": None,
           "auth_mechanism": "api-key", "engine_kind": None, **DEEPSEEK}
    monkeypatch.setattr(model_catalog, "_engine", MagicMock())
    monkeypatch.setattr(model_catalog, "get_service", MagicMock())
    monkeypatch.setattr(model_catalog, "_dict_rows", lambda _result: [dict(row)])
    monkeypatch.setattr(model_catalog, "_path_filter", lambda *_a: None)
    monkeypatch.setattr(model_catalog, "access_path_connections", lambda _config, keys: dict.fromkeys(keys))
    monkeypatch.setattr(model_catalog, "route_eligibility", lambda *_a: None)
    [listed] = model_catalog.list_endpoints(**query)["endpoints"]
    assert listed.get("reasoning_efforts") == levels
