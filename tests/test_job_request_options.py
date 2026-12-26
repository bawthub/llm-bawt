"""TASK-1729: per-job prompt-cache routing and background reasoning effort."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from llm_bawt.shared import openrouter_models
from llm_bawt.clients.anthropic_messages_client import AnthropicMessagesClient
from llm_bawt.clients.base import LLMClient
from llm_bawt.clients.grok_client import GrokClient
from llm_bawt.clients.openai_client import OpenAIClient
from llm_bawt.clients.responses_client import ResponsesClient
from llm_bawt.models.message import Message
from llm_bawt.service.health.maintenance import MaintenanceHealth, MonitoredClient
from llm_bawt.setting_definitions import SETTING_DEFINITIONS, STORAGE_RUNTIME_SETTING


def _bare(cls):
    sized = type(cls.__name__, (cls,), {"effective_max_tokens": 100})
    client = sized.__new__(sized)
    client.model = "m"
    client.config = SimpleNamespace(TEMPERATURE=0.5, TOP_P=0.9)
    client._prepare_input = lambda messages, log_input=True: ([{"role": "user", "content": "x"}], "sys")
    return client


def _payload(cls, **kwargs):
    client = _bare(cls)
    options = client.job_request_options("memory_extraction", **kwargs)
    return client._build_base_payload([Message(role="user", content="x")], **options)


def test_openai_responses_routes_by_prompt_cache_key():
    payload = _payload(ResponsesClient, reasoning_effort="none")
    assert payload["prompt_cache_key"] == "llm-bawt:memory_extraction"
    assert payload["reasoning"] == {"effort": "none"}
    assert "extra_headers" not in payload
    assert "cache_routing_key" not in payload and "reasoning_effort" not in payload


def test_grok_routes_by_conv_id_header():
    payload = _payload(GrokClient)
    assert payload["extra_headers"] == {"x-grok-conv-id": "llm-bawt:memory_extraction"}
    assert "prompt_cache_key" not in payload


def test_unset_effort_is_omitted():
    assert "reasoning" not in _payload(GrokClient, reasoning_effort=None)


def test_plain_payload_has_no_routing_or_effort():
    payload = _bare(ResponsesClient)._build_base_payload([Message(role="user", content="x")])
    assert not {"reasoning", "prompt_cache_key", "extra_headers"} & payload.keys()


@pytest.mark.parametrize("cls", [ResponsesClient, GrokClient])
def test_the_callers_top_p_is_sent_and_dropped_for_a_model_that_refuses_it(cls):
    client, messages = _bare(cls), [Message(role="user", content="x")]
    assert client._build_base_payload(messages)["top_p"] == 0.9
    assert client._build_base_payload(messages, top_p=0.4)["top_p"] == 0.4
    client.model = "o3-sample"
    assert not {"temperature", "top_p"} & client._build_base_payload(messages, top_p=0.4).keys()


def test_base_client_default_is_noop():
    assert LLMClient.job_request_options(MagicMock(), "x", reasoning_effort="none") == {}


def _monitored(inner, effort=lambda: "none"):
    return MonitoredClient(inner, job="history_summarization", model="m", provider="p",
                           credential=None, health=MaintenanceHealth(), reasoning_effort=effort)


def test_monitored_query_injects_job_options_and_caller_wins():
    inner = MagicMock()
    inner.job_request_options = lambda job, reasoning_effort=None: {
        "cache_routing_key": f"llm-bawt:{job}", "reasoning_effort": reasoning_effort}
    inner.query.return_value = "ok"
    _monitored(inner).query([], max_tokens=5, reasoning_effort="low")
    kwargs = inner.query.call_args.kwargs
    assert kwargs["cache_routing_key"] == "llm-bawt:history_summarization"
    assert kwargs["reasoning_effort"] == "low"
    assert kwargs["max_tokens"] == 5


def test_monitored_effort_resolved_per_call():
    seen = []
    inner = MagicMock()
    inner.job_request_options = lambda job, reasoning_effort=None: seen.append(reasoning_effort) or {}
    inner.query.return_value = "ok"
    values = iter(["none", ""])
    client = _monitored(inner, effort=lambda: next(values))
    client.query([])
    client.query([])
    assert seen == ["none", None]


def test_monitored_effort_lookup_failure_omits_effort():
    seen = []
    inner = MagicMock()
    inner.job_request_options = lambda job, reasoning_effort=None: seen.append(reasoning_effort) or {}
    inner.query.return_value = "ok"

    def broken():
        raise RuntimeError("settings unavailable")

    assert _monitored(inner, effort=broken).query([]) == "ok"
    assert seen == [None]


def test_monitored_query_bounded_injects_job_options():
    """TASK-1795: recall's bounded call ran at the provider's default effort, so a
    reasoning model spent the whole output cap thinking and returned no text."""
    inner = MagicMock()
    inner.job_request_options = lambda job, reasoning_effort=None: {"reasoning_effort": reasoning_effort}
    inner.query_bounded.return_value = "ok"
    _monitored(inner).query_bounded([], timeout_seconds=1, max_tokens=5)
    assert inner.query_bounded.call_args.kwargs == {
        "timeout_seconds": 1, "max_tokens": 5, "reasoning_effort": "none"}


def test_monitored_query_bounded_caller_wins():
    inner = MagicMock()
    inner.job_request_options = lambda job, reasoning_effort=None: {"reasoning_effort": reasoning_effort}
    inner.query_bounded.return_value = "ok"
    _monitored(inner).query_bounded([], timeout_seconds=1, max_tokens=5, reasoning_effort="low")
    assert inner.query_bounded.call_args.kwargs["reasoning_effort"] == "low"


def test_responses_query_bounded_sends_job_options():
    client = _bare(ResponsesClient)
    sdk = MagicMock()
    client.client = sdk
    client._response_text = lambda response: "ok"
    options = client.job_request_options("recall_completion", reasoning_effort="none")
    assert client.query_bounded([Message(role="user", content="x")], timeout_seconds=1,
                                max_tokens=5, **options) == "ok"
    payload = sdk.with_options.return_value.responses.create.call_args.kwargs
    assert payload["reasoning"] == {"effort": "none"}
    assert payload["prompt_cache_key"] == "llm-bawt:recall_completion"


class _Refused(Exception):
    def __init__(self, status):
        super().__init__("refused")
        self.status_code = status


def _schema_client(kind, reply):
    """A bare client, the SDK method it calls, and the field its schema goes in."""
    client = _bare(kind)
    client.client = MagicMock()
    bounded = client.client.with_options.return_value
    if kind is ResponsesClient:
        client._response_text = lambda response: "ok"
        create, field = bounded.responses.create, "text"
    else:
        client._build_query_payload = lambda messages, **kwargs: {"model": "m"}
        create, field = bounded.chat.completions.create, "response_format"
    create.side_effect = reply(field)
    return client, create, field


def _ask(client):
    return client.query_bounded([Message(role="user", content="x")], timeout_seconds=1, max_tokens=5,
                                response_schema={"type": "object"})


def _completion():
    message = SimpleNamespace(content="ok", refusal=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)


@pytest.mark.parametrize("kind", [ResponsesClient, OpenAIClient])
def test_a_refused_schema_is_dropped_and_remembered(kind):
    def reply(field):
        def create(**payload):
            if field in payload:
                raise _Refused(400)
            return _completion()
        return create

    client, create, field = _schema_client(kind, reply)
    assert [_ask(client), _ask(client)] == ["ok", "ok"]
    assert [field in call.kwargs for call in create.call_args_list] == [True, False, False]
    first, retry, later = [call.kwargs["timeout"] for call in client.client.with_options.call_args_list]
    assert 0 < retry < first == later == 1  # the retry gets only what is left


@pytest.mark.parametrize("kind", [ResponsesClient, OpenAIClient])
@pytest.mark.parametrize("status,calls", [(400, 2), (429, 1)])
def test_another_failure_is_raised_and_keeps_the_schema(kind, status, calls):
    def reply(field):
        def create(**payload):
            raise _Refused(status)
        return create

    client, create, _ = _schema_client(kind, reply)
    with pytest.raises(Exception):
        _ask(client)
    assert create.call_count == calls and not client._schema_rejected


def test_base_query_bounded_accepts_job_options():
    import pytest
    with pytest.raises(NotImplementedError):
        LLMClient.query_bounded(MagicMock(), [], timeout_seconds=1, max_tokens=1, reasoning_effort="none")


def test_setting_is_db_runtime_and_unset_by_default():
    definition = SETTING_DEFINITIONS["maintenance_reasoning_effort"]
    assert definition.storage == STORAGE_RUNTIME_SETTING
    assert definition.default is None


@pytest.mark.parametrize(("reasoning", "lightest"), [
    ({"mandatory": False, "default_enabled": True, "supported_efforts": ["high", "low", "none"]}, "none"),
    ({"mandatory": False, "supported_efforts": []}, "none"),
    ({"mandatory": True, "supported_efforts": ["max", "high", "low"]}, "low"),
    ({"mandatory": True, "supported_efforts": ["high", "medium", "low", "minimal"]}, "minimal"),
    ({"mandatory": True, "supported_efforts": None}, None),
    (None, None),
])
def test_openrouter_job_thinks_as_little_as_the_model_allows_when_unset(monkeypatch, reasoning, lightest):
    """TASK-4080: a new install sets no effort, so a model that thinks by default
    spent a chat title's whole output cap and raised a health alert on day one."""
    response = MagicMock()
    response.json.return_value = {"data": [{"id": "vendor/model", "reasoning": reasoning}]}
    monkeypatch.setattr(openrouter_models.httpx, "get", lambda *a, **k: response)
    monkeypatch.setattr(openrouter_models, "_refresh_at", float("-inf"))
    monkeypatch.setattr(openrouter_models, "_models", {})

    def options(cls, effort=None, vendor="openrouter"):
        client = _bare(cls)
        client.model_definition = {"access_vendor": vendor, "upstream_model_id": "vendor/model"}
        return client.job_request_options("title_completion", reasoning_effort=effort)

    assert options(OpenAIClient) == ({"reasoning": {"effort": lightest}} if lightest else {})
    assert options(AnthropicMessagesClient) == ({"thinking": {"type": "disabled"}} if lightest == "none" else {})
    # The owner's choice stands, and other providers keep their default.
    assert options(OpenAIClient, "high") == {"reasoning": {"effort": "high"}}
    assert options(AnthropicMessagesClient, "high") == {}
    assert options(OpenAIClient, vendor="elsewhere") == options(AnthropicMessagesClient, vendor="elsewhere") == {}
