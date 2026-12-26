"""Offline terminal-error regressions for TASK-2226's client paths."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import httpx
import pytest
from openai import APIConnectionError

from llm_bawt.clients.openai_client import OpenAIClient
from llm_bawt.clients.responses_client import (
    PROVIDER_FAILED_ERROR, STOPPED_EARLY_ERROR, ResponsesClient,
)
from llm_bawt.service.model_failure import ModelFailure
from tests.support.turn_context import running_turn, stream_worker, turn_log_store


def _openai(monkeypatch, *, partial=False, wrapped=False):
    client = OpenAIClient.__new__(OpenAIClient)
    client.model = "fixture"
    client.config = NS(TEMPERATURE=0, TOP_P=1)
    monkeypatch.setattr(OpenAIClient, "effective_max_tokens", property(lambda self: 100))
    client._prepare_api_messages = Mock(return_value=[])
    client._model_supports_temperature_top_p = Mock(return_value=False)
    error = httpx.RemoteProtocolError("fixture disconnect")
    if wrapped:
        outer = APIConnectionError(request=httpx.Request("POST", "https://fixture.invalid"))
        outer.__cause__ = error
        error = outer

    def stream():
        if partial:
            yield NS(choices=[NS(delta=NS(content="Partial answer", tool_calls=None))])
        raise error

    client._chat_create_with_fallback = Mock(side_effect=lambda payload: stream())
    client.query_with_tools = Mock(return_value=({"content": "Recovered", "tool_calls": []}, None))
    return client, error


@pytest.mark.parametrize("wrapped", [False, True])
def test_tool_stream_disconnect_after_text_is_not_success(monkeypatch, wrapped):
    client, error = _openai(monkeypatch, partial=True, wrapped=wrapped)
    stream = client.stream_with_tools([])
    assert next(stream) == "Partial answer"
    with pytest.raises(type(error)) as raised:
        next(stream)
    assert raised.value is error
    client.query_with_tools.assert_not_called()


def test_tool_stream_failed_fallback_propagates(monkeypatch):
    client, _ = _openai(monkeypatch)
    failure = RuntimeError("fixture fallback failed")
    client.query_with_tools.side_effect = failure
    with pytest.raises(RuntimeError) as raised:
        list(client.stream_with_tools([]))
    assert raised.value is failure
    client.query_with_tools.assert_called_once()


def test_tool_stream_successful_fallback_still_recovers(monkeypatch):
    client, _ = _openai(monkeypatch)
    assert list(client.stream_with_tools([])) == ["Recovered"]
    client.query_with_tools.assert_called_once()


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_raw_stream_disconnect_propagates(monkeypatch, partial, wrapped):
    client, error = _openai(monkeypatch, partial=partial, wrapped=wrapped)
    stream = client.stream_raw([])
    if partial:
        assert next(stream) == "Partial answer"
    with pytest.raises(type(error)) as raised:
        next(stream)
    assert raised.value is error
    client.query_with_tools.assert_not_called()


def _responses(events):
    client = ResponsesClient.__new__(ResponsesClient)
    client.model = "fixture"
    client._build_base_payload = Mock(return_value={})
    client.client = NS(responses=NS(create=Mock(side_effect=lambda **kw: iter(events))))
    return client


def _tool_events():
    return [
        NS(type="response.output_item.added", item=NS(
            type="function_call", id="item-1", call_id="call-1", name="do_thing")),
        NS(type="response.function_call_arguments.delta", item_id="item-1", delta="{}"),
    ]


TERMINALS = [("response.failed", PROVIDER_FAILED_ERROR), ("response.incomplete", STOPPED_EARLY_ERROR),
             ("error", PROVIDER_FAILED_ERROR)]


@pytest.mark.parametrize("terminal, message", TERMINALS)
@pytest.mark.parametrize("with_tools", [False, True])
def test_responses_failed_terminal_does_not_emit_calls(terminal, message, with_tools):
    events = [NS(type="response.output_text.delta", delta="Partial answer")]
    if with_tools:
        events += _tool_events()
    events.append(NS(type=terminal, response=NS(error=NS(message="sensitive upstream payload"))))
    stream = _responses(events).stream_with_tools([])
    assert next(stream) == "Partial answer"
    with pytest.raises(RuntimeError) as raised:
        next(stream)
    assert str(raised.value) == message  # plain words, none of the provider's


@pytest.mark.parametrize("terminal, message", TERMINALS)
def test_responses_raw_empty_failure_propagates(terminal, message):
    with pytest.raises(RuntimeError, match=message):
        list(_responses([NS(type=terminal)]).stream_raw([]))


@pytest.mark.parametrize("with_tools", [False, True])
def test_responses_stream_that_closes_without_completing_is_unfinished(with_tools):
    events = [NS(type="response.output_text.delta", delta="Partial answer")]
    if with_tools:
        events += [*_tool_events(), NS(type="response.output_item.done", item=NS(
            type="function_call", id="item-1", call_id="call-1", name="do_thing", arguments="{}"))]
    stream = _responses(events).stream_with_tools([])
    assert next(stream) == "Partial answer"
    with pytest.raises(RuntimeError, match=STOPPED_EARLY_ERROR):
        next(stream)


def test_responses_completed_tool_call_control():
    events = _tool_events() + [NS(type="response.completed")]
    assert list(_responses(events).stream_with_tools([])) == [{
        "tool_calls": [{"id": "call-1", "type": "function",
                        "function": {"name": "do_thing", "arguments": "{}"}}],
        "content": "",
    }]


def test_responses_completed_text_control():
    events = [NS(type="response.output_text.delta", delta="Complete answer"),
              NS(type="response.completed")]
    assert list(_responses(events).stream_raw([])) == ["Complete answer"]


@pytest.mark.parametrize("superseded", [False, True])
def test_worker_records_partial_text_and_disconnect(monkeypatch, tmp_path, superseded):
    client, failure = _openai(monkeypatch, partial=True)
    monkeypatch.setattr("llm_bawt.service.turn_stream_worker.explain_model_failure",
                        lambda _bawt, error, **_: ModelFailure("Model", f"explained: {error}"))
    store = turn_log_store(tmp_path / "turns.db")
    owner = running_turn(store, agent=False)

    def stream(*_args, **_kwargs):
        try:
            yield from client.stream_with_tools([])
        except Exception:
            if superseded:
                owner.cancel_event.set()  # A newer message arrived while this one waited.
            raise

    worker, _ctx, chunks, _events = stream_worker(store, monkeypatch, stream, owner)
    worker._stream_to_queue()

    assert chunks == ["Partial answer", *([] if superseded else [failure]), None]
    row = store.get_turn("A")
    assert (row.status, row.end_reason) == ("error", "upstream_error")
    # TASK-3843: the saved reply keeps the partial text and names the cause either way.
    assert row.response_text.startswith("Partial answer\n\n") and f"explained: {failure}" in row.response_text
    assert row.error_text == str(failure)
