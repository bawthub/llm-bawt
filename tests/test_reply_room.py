"""TASK-4311: how long a reply may be, and what a client reports when it hits that limit."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import llm_bawt.runtime_setting_resolution as rsr
from llm_bawt.shared import openrouter_models
from llm_bawt.clients.openai_client import OpenAIClient
from llm_bawt.clients.responses_client import (
    CUT_OFF_ERROR, FILTERED_ERROR, PROVIDER_FAILED_ERROR, STOPPED_EARLY_ERROR, TOOL_CUT_OFF_ERROR,
    ResponsesClient,
)
from llm_bawt.clients.usage_hook import last_finish_reason, ran_out_of_room
from llm_bawt.models.message import Message
from llm_bawt.shared.openrouter_models import PublishedModel
from llm_bawt.tools import blank_reply, streaming
from llm_bawt.utils.config import Config, config
from llm_bawt.utils.provider_errors import ProviderError
from tests.test_job_request_options import _bare

HELLO = [Message(role="user", content="hi")]
SETTINGS = {"max_output_tokens": 4096, "request_output_reserve": 4096,
            "model_context_window_default": 128_000}


@pytest.fixture
def limit(monkeypatch):
    """``limit(**definition)`` -> (reply limit, prompt budget) of a model defined so."""
    monkeypatch.setattr(rsr, "resolve_global_runtime_setting", lambda _cfg, key, *a, **k: SETTINGS[key])
    monkeypatch.setattr(openrouter_models, "_warm", lambda: None)
    monkeypatch.setattr(openrouter_models, "_models", {"maker/small-reply": PublishedModel(max_output=2048)})

    def ask(**definition):
        monkeypatch.setattr(Config, "resolve_model", lambda *_a, **_k: definition)
        return config.get_model_max_tokens("m"), config.resolve_context_budget("m")[2]
    return ask


@pytest.mark.parametrize("definition, reply, prompt", [
    ({"context_window": 8_192}, 4096, 4096),              # small local models keep theirs
    ({"context_window": 32_768}, 4096, 28_672),
    ({}, 16_000, 123_904),                                # no window listed: the default one
    ({"context_window": 1_000_000}, 32_768, 995_904),     # the prompt loses only the reserve
    ({"context_window": 1_000_000, "max_tokens": 1000}, 1000, 999_000),
])
def test_a_model_without_a_limit_gets_a_share_of_its_window(limit, definition, reply, prompt):
    assert limit(**definition) == (reply, prompt)


@pytest.mark.parametrize("model, reply", [
    ("maker/small-reply", 2048), ("maker/small-reply:nitro", 2048), ("maker/unlisted", 32_768),
])
def test_an_openrouter_model_is_never_asked_for_more_than_it_publishes(limit, model, reply):
    definition = {"access_vendor": "openrouter", "upstream_model_id": model, "context_window": 1_000_000}
    assert limit(**definition)[0] == reply


def _chunk(finish=None, usage=None, **delta):
    fields = {"content": None, "tool_calls": None, "reasoning": None, **delta}
    return SimpleNamespace(usage=usage, choices=[
        SimpleNamespace(delta=SimpleNamespace(**fields), finish_reason=finish)])


@pytest.mark.parametrize("method", ["stream_raw", "stream_with_tools"])
def test_a_chat_stream_reports_why_it_stopped_past_its_usage_chunk(method):
    client = _bare(OpenAIClient)
    client.model_definition = {}
    client.config.SYSTEM_MESSAGE = ""
    client._chat_create_with_fallback = lambda _payload: iter([
        _chunk(reasoning="Hmm"), _chunk(finish="length"),
        SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2), choices=[]),
    ])
    last_finish_reason.set(None)
    assert not [i for i in getattr(client, method)(HELLO) if isinstance(i, str)]
    assert ran_out_of_room()


def _responses(*events, reason="max_output_tokens"):
    client = _bare(ResponsesClient)
    client.client = None
    done = SimpleNamespace(type="response.incomplete", response=SimpleNamespace(
        status="incomplete", incomplete_details=SimpleNamespace(reason=reason), usage=None))
    client._create = lambda _sdk, _payload: iter([*events, done])
    return client


def _text(delta):
    return SimpleNamespace(type="response.output_text.delta", delta=delta)


CALL = SimpleNamespace(type="function_call", id="item", call_id="call", name="read", arguments='{"path": "/tm')
HALF_A_CALL = SimpleNamespace(type="response.output_item.added", item=CALL)


@pytest.mark.parametrize("before", [[], [_text("\n\n")]])
def test_a_responses_stream_cut_off_before_any_answer_is_an_empty_reply(before):
    last_finish_reason.set(None)
    assert "".join(_responses(*before).stream_with_tools(HELLO)).strip() == ""
    assert ran_out_of_room()


@pytest.mark.parametrize("events, reason, message", [
    ([_text("Half an")], "max_output_tokens", CUT_OFF_ERROR),
    ([_text("Half an"), HALF_A_CALL], "max_output_tokens", TOOL_CUT_OFF_ERROR),
    ([HALF_A_CALL], "max_output_tokens", TOOL_CUT_OFF_ERROR),
    ([_text("Half an")], "content_filter", FILTERED_ERROR),
    ([], "content_filter", FILTERED_ERROR),
    ([_text("Half an")], "something_new", STOPPED_EARLY_ERROR),
])
def test_an_unfinished_responses_reply_keeps_its_text_and_says_why(events, reason, message):
    received = []
    with pytest.raises(ProviderError) as raised:
        for item in _responses(*events, reason=reason).stream_with_tools(HELLO):
            received.append(item)
    assert str(raised.value) == message
    assert received == [e.delta for e in events if e is not HALF_A_CALL]  # and no tool call


@pytest.mark.parametrize("status, output, message", [
    ("incomplete", [CALL], TOOL_CUT_OFF_ERROR),
    ("failed", [CALL], PROVIDER_FAILED_ERROR),
    ("failed", [], PROVIDER_FAILED_ERROR),
    ("completed", [CALL], None),
    ("incomplete", [], None),  # no answer: the caller asks ran_out_of_room()
])
def test_a_whole_responses_reply_that_did_not_finish_runs_no_tool(status, output, message):
    client = _bare(ResponsesClient)
    client.client = None
    details = SimpleNamespace(reason="max_output_tokens") if status == "incomplete" else None
    client._create = lambda _sdk, _payload: SimpleNamespace(
        status=status, output=output, incomplete_details=details, usage=None)
    if message is None:
        assert len(client.query_with_tools(HELLO)[0]["tool_calls"]) == len(output)
        return
    with pytest.raises(ProviderError) as raised:
        client.query_with_tools(HELLO)
    assert str(raised.value) == message


def test_the_text_tool_loop_does_not_repeat_a_cut_off():
    calls = []

    def stream_fn(_messages, stop_sequences=None):
        calls.append(1)
        yield "Thought: let me"
        last_finish_reason.set("length")

    out = list(streaming.stream_with_tools(
        messages=HELLO, stream_fn=stream_fn, tool_format="react", user_id="fixture-owner"))
    assert out == [blank_reply.OUT_OF_ROOM_NOTICE] and len(calls) == 1
