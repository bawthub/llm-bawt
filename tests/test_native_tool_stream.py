"""Behavioral contract for the native-tool loop extracted from the worker."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt.models.message import Message
from llm_bawt.service import native_tool_stream
from llm_bawt.service.native_tool_stream import NativeToolStream
from llm_bawt.service.pending_tool_calls import PendingToolCallCorrelator
from llm_bawt.service.tool_event_interceptor import ToolEventInterceptor
from llm_bawt.service.turn_stream_context import EMPTY_RESPONSE_ERROR, OUT_OF_ROOM_ERROR
from llm_bawt.utils.provider_errors import FailedModelReply
from tests.support.turn_context import turn_context


@pytest.fixture
def rig(monkeypatch):
    schema = [{"type": "function", "function": {"name": "GetLiveContext"}}]
    events, queued = [], []
    executor = SimpleNamespace(execute=Mock(return_value="<tool_result>72 degrees</tool_result>"),
                               mcp_loaded={}, mcp_tool_definitions=Mock(return_value=[]),
                               restore_loaded_tools=Mock(return_value=[]))
    factory = Mock(return_value=executor)
    monkeypatch.setattr("llm_bawt.tools.executor.ToolExecutor", factory)
    monkeypatch.setattr("llm_bawt.tools.formats.get_format_handler", lambda _format:
                        SimpleNamespace(get_tools_schema=lambda _definitions: schema))
    client = SimpleNamespace(stream_with_tools=Mock())
    llm = SimpleNamespace(
        client=client, bot=SimpleNamespace(uses_tools=True), tool_format="native",
        _get_tool_definitions=Mock(return_value=[]), _ha_mode=False,
        memory=None, profile_manager=None, search_client=None,
        ha_native_client=None, model_lifecycle=None, config=object(),
        user_id="fixture-owner", bot_id="fixture-bot",
    )
    ctx = turn_context(
        llm_bawt=llm, loop=object(), chunk_queue=object(),
        turn_log_id="fixture-turn", trigger_message_id="fixture-message",
        bot_id=llm.bot_id, user_id=llm.user_id, is_agent_backend=False, terminal_follower=Mock(),
    )
    out = SimpleNamespace(
        ctx=ctx, llm=llm, client=client, schema=schema, events=events, queued=queued,
        executor=executor, factory=factory,
        publish=lambda e: events.append(e) if e.get("_type") == "tool_event" else None,
        messages=[Message(role="user", content="Temperature?")],
    )
    out.stream = _Wired(out)
    return out


class _Wired:
    """The production wiring: NativeToolStream items pass through the shared
    ToolEventInterceptor, which publishes and records tool events."""

    def __init__(self, rig):
        self.rig = rig

    def stream(self, messages, gen_kwargs):
        rig = self.rig
        inner = NativeToolStream(rig.ctx).stream(messages, gen_kwargs)
        interceptor = ToolEventInterceptor(
            rig.ctx, svc=SimpleNamespace(config=None, _turn_log_store=SimpleNamespace()),
            publish_event_direct=lambda event: rig.publish(event),
            persist_publish_approval=Mock(), persist_publish_await=Mock(),
            changed_files=SimpleNamespace(persist=Mock(return_value=None)),
            turn_usage=SimpleNamespace(capture=Mock(), http_chunk=Mock()),
            pin_confirmer=SimpleNamespace(observe=Mock()),
            scheduled_notices=SimpleNamespace(observe=Mock()),
            tool_calls=PendingToolCallCorrelator(),
            exec_stamps=SimpleNamespace(on_executing=Mock(), on_tool_started=Mock()),
        )
        def texts():
            for item in interceptor.run(inner):
                if isinstance(item, str):
                    yield item
                else:
                    rig.queued.append(item)
        return texts()


def tool_result(arguments='{"room":"office"}'):
    return {"tool_calls": [{"id": "call-fixture", "function": {
        "name": "GetLiveContext", "arguments": arguments,
    }}]}


@pytest.mark.parametrize("arguments,expected", [('{"room":"office"}', {"room": "office"}),
                                               ("", {})])
def test_tool_execution_and_synthesis_preserve_events_and_context(rig, arguments, expected):
    requests = []
    def stream(messages, **kwargs):
        requests.append((list(messages), kwargs))
        return iter(["Checking", tool_result(arguments)] if len(requests) == 1 else ["72 degrees"])
    rig.client.stream_with_tools.side_effect = stream
    iterator = rig.stream.stream(rig.messages, {"temperature": 0.4})
    rig.factory.assert_called_once()  # Executor/schema setup remains eager.
    rig.client.stream_with_tools.assert_not_called()  # Provider execution remains lazy.
    assert list(iterator) == ["Checking", "\n\n", "72 degrees"]
    assert [request[1]["tool_choice"] for request in requests] == ["auto", "auto"]
    assert all(request[1]["tools_schema"] == rig.schema for request in requests)
    assert all(request[1]["temperature"] == 0.4 for request in requests)
    call = rig.executor.execute.call_args.args[0]
    assert call.name == "GetLiveContext" and call.arguments == expected
    assert [item["event"] for item in rig.events] == ["tool_start", "tool_end"]
    assert [item["event"] for item in rig.queued] == ["tool_call", "tool_result"]
    # The interceptor stamps the authoritative offset after the preceding text.
    assert rig.events[0]["text_offset"] == len("Checking")
    assert rig.events[0]["tool_use_id"] == rig.events[1]["tool_use_id"] == "call-fixture"
    assert all(item["turn_id"] == rig.ctx.turn_log_id for item in rig.events)
    assert all(item["trigger_message_id"] == rig.ctx.trigger_message_id for item in rig.events)
    assert all(item["bot_id"] == rig.ctx.bot_id and item["user_id"] == rig.ctx.user_id
               for item in rig.events)
    assert rig.events[-1]["result"] == "72 degrees"
    assert rig.ctx.progress.tool_context == "[GetLiveContext]\n72 degrees"
    assert rig.ctx.progress.tool_calls[0]["result"] == "72 degrees"
    continuation = requests[1][0]
    # TASK-3480: guidance is a user-role note after the results, not a system row.
    assert [message.role for message in continuation] == ["user", "assistant", "tool", "user"]
    assert continuation[1].content == ""
    assert continuation[2].tool_call_id == "call-fixture"
    assert continuation[2].content == "72 degrees"
    assert "Call additional tools if needed" in continuation[3].content
    assert len(rig.messages) == 1  # No mutation of the caller's original messages.


@pytest.mark.parametrize("cancel_after_text", [False, True])
def test_cancellation_never_executes_pending_tool(rig, cancel_after_text):
    rig.client.stream_with_tools.return_value = iter(["Checking", tool_result()])
    iterator = rig.stream.stream(rig.messages, {})
    if cancel_after_text:
        assert next(iterator) == "Checking"
    rig.ctx.cancel_event.set()
    assert list(iterator) == []
    rig.executor.execute.assert_not_called()
    assert rig.events == [] and rig.queued == []
    if not cancel_after_text:
        rig.client.stream_with_tools.assert_not_called()


def test_empty_tool_calls_ends_after_already_streamed_text(rig):
    rig.client.stream_with_tools.return_value = iter(["No tools needed", {"tool_calls": []}])
    assert list(rig.stream.stream(rig.messages, {})) == ["No tools needed"]
    rig.client.stream_with_tools.assert_called_once()
    rig.executor.execute.assert_not_called()
    assert rig.events == []


def test_tool_failure_propagates_without_false_end_event(rig):
    rig.client.stream_with_tools.return_value = iter([tool_result()])
    rig.executor.execute.side_effect = RuntimeError("tool unavailable")
    with pytest.raises(RuntimeError, match="tool unavailable"):
        list(rig.stream.stream(rig.messages, {}))
    assert [item["event"] for item in rig.events] == ["tool_start"]
    assert [d.get("result") for d in rig.ctx.progress.tool_calls] == [None]


@pytest.mark.parametrize("ha_mode,configured,limit", [
    (False, None, 20), (False, 7, 7), (False, 0, 100), (True, None, 3), (True, 7, 3),
])
def test_round_limit_runs_one_final_text_synthesis(rig, ha_mode, configured, limit):
    rig.llm._ha_mode = ha_mode
    if configured is not None:
        rig.llm.config = SimpleNamespace(MAX_TOOL_CALLS_PER_TURN=configured)
    requests = []
    def stream(messages, **kwargs):
        requests.append((list(messages), kwargs))
        return iter(["Incomplete"] if kwargs["tool_choice"] == "none" else [tool_result()])
    rig.client.stream_with_tools.side_effect = stream
    assert list(rig.stream.stream(rig.messages, {})) == ["Incomplete"]
    assert rig.client.stream_with_tools.call_count == limit + 1
    assert rig.executor.execute.call_count == limit
    assert len(rig.ctx.progress.tool_calls) == limit
    assert [kwargs["tool_choice"] for _, kwargs in requests] == ["auto"] * limit + ["none"]
    assert all(kwargs["tools_schema"] == rig.schema for _, kwargs in requests)
    assert "tool-round limit" in requests[-1][0][-1].content
    assert requests[-1][0][-1].role == "user"


@pytest.mark.parametrize("call,expected", [
    (tool_result("broken-json"), "not valid JSON"),
    (tool_result('["office"]'), "must be a JSON object"),
    ({**tool_result('{"room": "off'), "truncated": True}, "output token limit"),
])
def test_unusable_arguments_return_an_error_instead_of_running(rig, call, expected):
    requests = []
    def stream(messages, **kwargs):
        requests.append(list(messages))
        return iter([call] if len(requests) == 1 else ["Retried"])
    rig.client.stream_with_tools.side_effect = stream
    assert list(rig.stream.stream(rig.messages, {})) == ["Retried"]
    rig.executor.execute.assert_not_called()
    end = rig.events[-1]
    assert end["event"] == "tool_end" and end["is_error"] is True
    assert "Not executed" in end["result"] and expected in end["result"]
    tool_msg = requests[1][2]
    assert tool_msg.role == "tool" and expected in tool_msg.content


def test_missing_required_argument_is_named_and_not_run(rig):
    rig.schema[0]["function"]["parameters"] = {"type": "object", "required": ["room"]}
    rig.client.stream_with_tools.side_effect = [iter([tool_result("{}")]), iter(["Asked"])]
    assert list(rig.stream.stream(rig.messages, {})) == ["Asked"]
    rig.executor.execute.assert_not_called()
    assert "missing required parameter: room" in rig.events[-1]["result"]


def test_executor_filled_required_parameters_still_run(rig):
    rig.schema[0]["function"]["parameters"] = {"type": "object", "required": ["bot_id", "room"]}
    rig.client.stream_with_tools.side_effect = [iter([tool_result()]), iter(["Done"])]
    assert list(rig.stream.stream(rig.messages, {})) == ["Done"]
    rig.executor.execute.assert_called_once()


def test_dependent_second_round_receives_results_then_answers(rig):
    rig.executor.execute.side_effect = [
        "<tool_result>72 degrees</tool_result>",
        "<tool_result>Search used 72 degrees</tool_result>",
    ]
    requests = []
    def stream(messages, **kwargs):
        requests.append((list(messages), kwargs))
        if len(requests) == 1:
            return iter([tool_result()])
        if len(requests) == 2:
            assert messages[-2].role == "tool"
            assert messages[-2].content == "72 degrees"
            return iter([tool_result('{"room":"72 degrees"}')])
        assert [message.content for message in messages if message.role == "tool"] == [
            "72 degrees", "Search used 72 degrees",
        ]
        return iter(["Completed"])
    rig.client.stream_with_tools.side_effect = stream
    assert list(rig.stream.stream(rig.messages, {})) == ["Completed"]
    assert rig.executor.execute.call_count == 2
    assert [call.args[0].arguments for call in rig.executor.execute.call_args_list] == [
        {"room": "office"}, {"room": "72 degrees"},
    ]
    assert [kwargs["tool_choice"] for _, kwargs in requests] == ["auto"] * 3
    assert [event["event"] for event in rig.events] == ["tool_start", "tool_end"] * 2
    assert rig.ctx.progress.tool_context == (
        "[GetLiveContext]\n72 degrees\n\n[GetLiveContext]\nSearch used 72 degrees")
    assert [call["result"] for call in rig.ctx.progress.tool_calls] == [
        "72 degrees", "Search used 72 degrees",
    ]


def test_elapsed_budget_prevents_next_round_and_synthesizes(rig, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("llm_bawt.service.native_tool_stream.time.monotonic", lambda: clock[0])
    rig.llm._ha_mode = True  # only Home Assistant turns keep a time budget
    monkeypatch.setattr("llm_bawt.service.native_tool_stream.HA_TOOL_LOOP_BUDGET_SECONDS", 1.0)
    def execute(_call):
        clock[0] = 2.0
        return "<tool_result>72 degrees</tool_result>"
    rig.executor.execute.side_effect = execute
    requests = []
    def stream(messages, **kwargs):
        requests.append((list(messages), kwargs))
        return iter(["Partial answer"] if kwargs["tool_choice"] == "none" else [tool_result()])
    rig.client.stream_with_tools.side_effect = stream
    assert list(rig.stream.stream(rig.messages, {})) == ["Partial answer"]
    rig.executor.execute.assert_called_once()
    assert [kwargs["tool_choice"] for _, kwargs in requests] == ["auto", "none"]
    assert "tool time budget" in requests[-1][0][-1].content


def test_budget_expiring_during_model_wait_never_executes_tool(rig, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("llm_bawt.service.native_tool_stream.time.monotonic", lambda: clock[0])
    rig.llm._ha_mode = True  # only Home Assistant turns keep a time budget
    monkeypatch.setattr("llm_bawt.service.native_tool_stream.HA_TOOL_LOOP_BUDGET_SECONDS", 1.0)
    def stream(_messages, **kwargs):
        if kwargs["tool_choice"] == "none":
            return iter(["Could not finish"])
        clock[0] = 2.0
        return iter([tool_result()])
    rig.client.stream_with_tools.side_effect = stream
    assert list(rig.stream.stream(rig.messages, {})) == ["Could not finish"]
    rig.executor.execute.assert_not_called()
    assert rig.events[-1]["is_error"] is True
    assert "Not executed" in rig.events[-1]["result"]


def test_budget_is_checked_between_calls_in_same_round(rig, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("llm_bawt.service.native_tool_stream.time.monotonic", lambda: clock[0])
    rig.llm._ha_mode = True  # only Home Assistant turns keep a time budget
    monkeypatch.setattr("llm_bawt.service.native_tool_stream.HA_TOOL_LOOP_BUDGET_SECONDS", 1.0)
    def execute(_call):
        clock[0] = 2.0
        return "<tool_result>72 degrees</tool_result>"
    rig.executor.execute.side_effect = execute
    calls = tool_result()
    calls["tool_calls"].extend(tool_result()["tool_calls"])
    rig.client.stream_with_tools.side_effect = lambda _messages, **kw: iter(
        ["Partial answer"] if kw["tool_choice"] == "none" else [calls])
    assert list(rig.stream.stream(rig.messages, {})) == ["Partial answer"]
    rig.executor.execute.assert_called_once()
    assert [event["is_error"] for event in rig.events if event["event"] == "tool_end"] == [
        False, True,
    ]


def test_final_pass_cannot_execute_provider_ignored_tool_choice(rig, monkeypatch):
    rig.llm._ha_mode = True  # only Home Assistant turns keep a time budget
    monkeypatch.setattr("llm_bawt.service.native_tool_stream.HA_TOOL_LOOP_BUDGET_SECONDS", 0.0)
    rig.client.stream_with_tools.return_value = iter([tool_result()])
    assert list(rig.stream.stream(rig.messages, {})) == [
        "I reached the tool limit before completing the request.",
    ]
    rig.executor.execute.assert_not_called()
    rig.client.stream_with_tools.assert_called_once()
    assert rig.client.stream_with_tools.call_args.kwargs["tool_choice"] == "none"


def test_xai_responses_adapter_keeps_schema_and_both_round_results(rig):
    from llm_bawt.clients.responses_client import ResponsesClient

    client = ResponsesClient.__new__(ResponsesClient)
    client.model = "grok-fixture"
    client.config = SimpleNamespace(SYSTEM_MESSAGE="")
    requests = []
    def payload(messages, **_kwargs):
        items, instructions = client._prepare_input(messages, log_input=False)
        return {"input": items, "instructions": instructions}
    client._build_base_payload = payload
    def create(**kwargs):
        requests.append(kwargs)
        ordinal = len(requests)
        if ordinal <= 2:
            return iter([
                SimpleNamespace(type="response.output_item.added", item=SimpleNamespace(
                    type="function_call", id=f"item-{ordinal}",
                    call_id=f"call-{ordinal}", name="GetLiveContext")),
                SimpleNamespace(type="response.function_call_arguments.delta",
                                item_id=f"item-{ordinal}", delta='{"room":"office"}'),
                SimpleNamespace(type="response.completed"),
            ])
        return iter([
            SimpleNamespace(type="response.output_text.delta", delta="Completed"),
            SimpleNamespace(type="response.completed"),
        ])
    client.client = SimpleNamespace(responses=SimpleNamespace(create=create))
    rig.llm.client = client
    assert list(rig.stream.stream(rig.messages, {})) == ["Completed"]
    assert [request["tool_choice"] for request in requests] == ["auto"] * 3
    assert all(request["tools"][0]["name"] == "GetLiveContext" for request in requests)
    outputs = [item for item in requests[-1]["input"]
               if item.get("type") == "function_call_output"]
    assert [(item["call_id"], item["output"]) for item in outputs] == [
        ("call-1", "72 degrees"), ("call-2", "72 degrees"),
    ]


@pytest.mark.parametrize("model", ["gpt-5-fixture", "deepseek-chat-fixture"])
def test_chat_completions_adapters_preserve_dependent_rounds(rig, monkeypatch, model):
    from llm_bawt.clients.openai_client import OpenAIClient

    client = OpenAIClient.__new__(OpenAIClient)
    client.model = model
    client.config = SimpleNamespace(SYSTEM_MESSAGE="", TEMPERATURE=0, TOP_P=1)
    monkeypatch.setattr(OpenAIClient, "effective_max_tokens", property(lambda _self: 100))
    client._model_supports_temperature_top_p = lambda: False
    client._usage_chunks = lambda stream: stream
    requests = []
    def create(payload):
        requests.append(payload)
        ordinal = len(requests)
        if ordinal <= 2:
            calls = [SimpleNamespace(
                index=0, id=f"call-{ordinal}",
                function=SimpleNamespace(name="GetLiveContext", arguments='{"room":"office"}'),
            )]
            delta = SimpleNamespace(content=None, tool_calls=calls)
        else:
            delta = SimpleNamespace(content="Completed", tool_calls=None)
        return iter([SimpleNamespace(choices=[SimpleNamespace(delta=delta)])])
    client._chat_create_with_fallback = create
    rig.llm.client = client
    assert list(rig.stream.stream(rig.messages, {})) == ["Completed"]
    assert [request["tool_choice"] for request in requests] == ["auto"] * 3
    assert all(request["tools"] == rig.schema for request in requests)
    outputs = [item for item in requests[-1]["messages"] if item["role"] == "tool"]
    assert [(item["tool_call_id"], item["content"]) for item in outputs] == [
        ("call-1", "72 degrees"), ("call-2", "72 degrees"),
    ]


def test_stop_during_tool_execution_keeps_its_result_then_stops(rig):
    rig.client.stream_with_tools.return_value = iter(["Checking", tool_result()])
    def execute(_call):
        rig.ctx.cancel_event.set()  # Stop pressed while the tool runs.
        return "<tool_result>light on</tool_result>"
    rig.executor.execute.side_effect = execute
    assert list(rig.stream.stream(rig.messages, {})) == ["Checking"]
    assert [event["event"] for event in rig.events] == ["tool_start", "tool_end"]
    assert rig.events[-1]["result"] == "light on"
    assert rig.ctx.progress.tool_calls[0]["result"] == "light on"
    rig.client.stream_with_tools.assert_called_once()  # No follow-up round.


def test_schemas_loaded_by_tool_search_join_later_rounds(rig):
    def execute(_call):
        rig.executor.mcp_loaded["memory_search"] = object()  # tool_search loaded one
        return "<tool_result>loaded</tool_result>"
    rig.executor.execute.side_effect = execute
    requests = []
    def stream(messages, **kwargs):
        requests.append(kwargs["tools_schema"])
        return iter([tool_result()] if len(requests) == 1 else ["Done"])
    rig.client.stream_with_tools.side_effect = stream
    assert list(rig.stream.stream(rig.messages, {})) == ["Done"]
    assert requests[0] == rig.schema
    assert requests[1] == rig.schema + rig.schema  # base + loaded definitions
    # Told what the turn already has, so no tool is defined twice (TASK-3762).
    rig.executor.mcp_tool_definitions.assert_called_with(rig.llm._get_tool_definitions.return_value)


@pytest.mark.parametrize("call_id, expected", [("call-fixture", "call-fixture"), (None, "")])
def test_only_the_provider_call_id_reaches_the_executor(rig, call_id, expected):
    call = {"function": {"name": "GetLiveContext", "arguments": "{}"}}
    if call_id:
        call["id"] = call_id
    rounds = iter([["", {"tool_calls": [call]}], ["done"]])
    rig.client.stream_with_tools.side_effect = lambda messages, **kwargs: iter(next(rounds))
    list(rig.stream.stream(rig.messages, {}))
    assert rig.executor.execute.call_args.args[0].tool_use_id == expected


def _reasoning_only_then(client_text):
    """OpenAI-compatible client whose first reply is reasoning-only (TASK-2872)."""
    from llm_bawt.clients.openai_client import OpenAIClient

    client = OpenAIClient.__new__(OpenAIClient)
    client.model = "deepseek-fixture"
    client.config = SimpleNamespace(SYSTEM_MESSAGE="", TEMPERATURE=0, TOP_P=1)
    client._model_supports_temperature_top_p = lambda: False
    client._usage_chunks = lambda stream: stream
    requests = []

    def chunk(**delta):
        fields = {"content": None, "tool_calls": None, "reasoning": None, **delta}
        return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(**fields))])

    def create(payload):
        requests.append(payload)
        reasoning = [chunk(reasoning="Thinking about the question."), chunk(content="")]
        text = client_text(len(requests))
        return iter(reasoning + ([chunk(content=text)] if text else []))
    client._chat_create_with_fallback = create
    return client, requests


def test_reasoning_only_reply_is_retried_once_invisibly(rig, monkeypatch):
    from llm_bawt.clients.openai_client import OpenAIClient

    monkeypatch.setattr(OpenAIClient, "effective_max_tokens", property(lambda _self: 100))
    client, requests = _reasoning_only_then(lambda ordinal: "" if ordinal == 1 else "Hello")
    rig.llm.client = client
    assert list(rig.stream.stream(rig.messages, {})) == ["Hello"]
    assert len(requests) == 2
    assert requests[0]["messages"] == requests[1]["messages"]
    assert not getattr(rig.ctx, "empty_response", False)


def test_second_empty_reply_stops_and_flags_empty_response(rig, monkeypatch):
    from llm_bawt.clients.openai_client import OpenAIClient

    monkeypatch.setattr(OpenAIClient, "effective_max_tokens", property(lambda _self: 100))
    client, requests = _reasoning_only_then(lambda _ordinal: "")
    rig.llm.client = client
    assert list(rig.stream.stream(rig.messages, {})) == []
    assert len(requests) == 2  # one retry, never more
    assert rig.ctx.progress.empty_response is True


def test_whitespace_only_reply_is_held_back_and_retried(rig):
    replies = iter([iter(["\n\n", {"tool_calls": []}]), iter(["Answer"])])
    rig.client.stream_with_tools.side_effect = lambda *_a, **_k: next(replies)
    assert list(rig.stream.stream(rig.messages, {})) == ["Answer"]
    assert rig.client.stream_with_tools.call_count == 2


@pytest.mark.parametrize("last, answered", [(["72 degrees"], True), ([], False)])
def test_empty_reply_after_tools_is_asked_again_without_running_them_again(rig, last, answered):
    seen = []
    replies = iter([[tool_result()], [], last])

    def stream(messages, **_k):
        seen.append([(m.role, m.content) for m in messages])
        return iter(next(replies))
    rig.client.stream_with_tools.side_effect = stream
    text = "".join(i for i in rig.stream.stream(rig.messages, {}) if isinstance(i, str))
    assert text.strip() == "".join(last)
    assert len(seen) == 3 and seen[1] == seen[2]  # the retry carries the same results
    assert ("tool", "72 degrees") in seen[2]
    rig.executor.execute.assert_called_once()
    assert rig.ctx.progress.empty_response is not answered


def _length_stop(rig, *before):
    """A client whose last call hits the reply limit while thinking."""
    from llm_bawt.clients.usage_hook import report_usage

    replies = iter([*before, None])

    def stream(*_a, **_k):
        items = next(replies)
        if items is not None:
            yield from items
            return
        yield {"event": "reasoning", "text": "Still thinking"}
        report_usage(rig.client, {"usage": {}}, stopped="length")
    rig.client.stream_with_tools.side_effect = stream


@pytest.mark.parametrize("before", [[], [[tool_result()]]])
def test_a_reply_cut_off_while_thinking_is_not_repeated_and_says_why(rig, monkeypatch, before):
    logged = []
    monkeypatch.setattr(native_tool_stream.log, "warning", lambda text, *args: logged.append(text % args))
    _length_stop(rig, *before)
    assert "".join(i for i in rig.stream.stream(rig.messages, {}) if isinstance(i, str)) == ""
    assert rig.client.stream_with_tools.call_count == len(before) + 1
    assert rig.ctx.progress.empty_response is True
    assert rig.ctx.progress.empty_error == OUT_OF_ROOM_ERROR
    assert "finish_reason=length" in logged[-1]


def test_a_cut_off_after_earlier_text_fails_the_turn_instead_of_ending_quietly(rig):
    _length_stop(rig, ["Let me check.", tool_result()])
    with pytest.raises(FailedModelReply, match=OUT_OF_ROOM_ERROR):
        for item in rig.stream.stream(rig.messages, {}):
            if isinstance(item, str):
                rig.ctx.progress.text += item  # as the worker's consumer does
    assert rig.ctx.progress.text.strip() == "Let me check."


def test_the_last_call_after_the_tool_limit_also_says_it_ran_out_of_room(rig):
    rig.llm.config = SimpleNamespace(MAX_TOOL_CALLS_PER_TURN=1)
    _length_stop(rig, [tool_result()])
    assert "".join(i for i in rig.stream.stream(rig.messages, {}) if isinstance(i, str)).strip() == ""
    assert rig.client.stream_with_tools.call_args.kwargs["tool_choice"] == "none"
    assert rig.client.stream_with_tools.call_count == 2  # not asked again
    assert rig.ctx.progress.empty_response is True
    assert rig.ctx.progress.empty_error == OUT_OF_ROOM_ERROR


@pytest.mark.parametrize("last, answer", [
    (["72 degrees"], "72 degrees"),
    ([], "I reached the tool limit before completing the request."),
])
def test_a_blank_last_call_after_the_tool_limit_is_asked_once_more(rig, last, answer):
    rig.llm.config = SimpleNamespace(MAX_TOOL_CALLS_PER_TURN=1)
    replies = iter([[tool_result()], [], last])
    rig.client.stream_with_tools.side_effect = lambda *_a, **_k: iter(next(replies))
    text = "".join(i for i in rig.stream.stream(rig.messages, {}) if isinstance(i, str))
    assert text.strip() == answer
    choices = [c.kwargs["tool_choice"] for c in rig.client.stream_with_tools.call_args_list]
    assert choices == ["auto", "none", "none"]
    rig.executor.execute.assert_called_once()
    assert rig.ctx.progress.empty_response is False


def test_an_old_length_stop_does_not_blame_a_later_empty_reply(rig):
    from llm_bawt.clients.usage_hook import report_usage

    report_usage(rig.client, {"usage": {}}, stopped="length")
    rig.client.stream_with_tools.side_effect = lambda *_a, **_k: iter([])
    list(rig.stream.stream(rig.messages, {}))
    assert rig.client.stream_with_tools.call_count == 2
    assert rig.ctx.progress.empty_error == EMPTY_RESPONSE_ERROR


def test_cancelled_turn_is_not_retried(rig):
    def stream(*_a, **_k):
        rig.ctx.cancel_event.set()
        return iter([])
    rig.client.stream_with_tools.side_effect = stream
    assert list(rig.stream.stream(rig.messages, {})) == []
    rig.client.stream_with_tools.assert_called_once()


def test_each_round_stamps_its_own_response_id_and_record(rig):
    """TASK-3477: chat-bot tool calls carry one response id per model call, so
    the UI draws a divider before each round like it does for agents."""
    observed = []
    publish = rig.publish
    def capture(event):
        if event.get("_type") == "llm_response_observed":
            observed.append(event)
        publish(event)
    rig.publish = capture
    calls = []
    def stream(messages, **kwargs):
        calls.append(1)
        return iter([tool_result()] if len(calls) < 3 else ["Done"])
    rig.client.stream_with_tools.side_effect = stream
    assert list(rig.stream.stream(rig.messages, {})) == ["Done"]
    starts = [event for event in rig.events if event["event"] == "tool_start"]
    ids = [event["response_id"] for event in starts]
    assert len(ids) == 2 and all(ids) and ids[0] != ids[1]
    calls_out = [item for item in rig.queued if item["event"] in ("tool_call", "tool_result")]
    assert [item["response_id"] for item in calls_out] == [ids[0], ids[0], ids[1], ids[1]]
    # One response record per tool round, ordered by round, none for the text-only answer.
    assert [(event["response_id"], event["first_seen_seq"]) for event in observed] == [
        (ids[0], 0), (ids[1], 1),
    ]


def test_reads_in_one_response_run_together_and_reasoning_goes_back(rig):
    """TASK-3483: read-only calls start together; results keep call order; the
    model's words and reasoning go back on the continuation's assistant message."""
    import threading
    barrier = threading.Barrier(2, timeout=5)

    def execute(call):
        barrier.wait()  # deadlocks unless both run at once
        return f"<tool_result>{call.name} done</tool_result>"
    rig.executor.execute = Mock(side_effect=execute)
    rig.executor.is_read_only = lambda name: True
    calls = {"content": "Looking", "reasoning_fields": {"reasoning_content": "Need both."},
             "tool_calls": [
                 {"id": "call-a", "function": {"name": "web_search", "arguments": '{"query":"a"}'}},
                 {"function": {"name": "tasks_board", "arguments": "{}"}},  # no provider id
             ]}
    requests = []
    def stream(messages, **kwargs):
        requests.append(list(messages))
        return iter([calls] if len(requests) == 1 else ["Both done"])
    rig.client.stream_with_tools.side_effect = stream
    assert list(rig.stream.stream(rig.messages, {})) == ["Both done"]
    assert [(e["event"], e["name"]) for e in rig.queued] == [
        ("tool_call", "web_search"), ("tool_call", "tasks_board"),
        ("tool_result", "web_search"), ("tool_result", "tasks_board")]
    assistant, first, second = requests[1][1:4]
    assert assistant.content == "Looking"
    assert assistant.reasoning_fields == {"reasoning_content": "Need both."}
    generated = assistant.tool_calls[1]["id"]
    assert generated.startswith("call_")
    # The generated id is the same in the display events and the tool message.
    assert [first.tool_call_id, second.tool_call_id] == ["call-a", generated]
    assert rig.queued[1]["tool_use_id"] == generated
    assert [first.content, second.content] == ["web_search done", "tasks_board done"]
    # The MCP signer only ever sees the provider's own id.
    signed = {c.args[0].name: c.args[0].tool_use_id for c in rig.executor.execute.call_args_list}
    assert signed == {"web_search": "call-a", "tasks_board": ""}


def test_a_write_in_the_batch_keeps_calls_in_order(rig):
    order = []
    rig.executor.execute = Mock(side_effect=lambda call: order.append(call.name) or "<tool_result>ok</tool_result>")
    rig.executor.is_read_only = lambda name: name == "web_search"
    calls = {"tool_calls": [
        {"id": "call-a", "function": {"name": "tasks_update", "arguments": "{}"}},
        {"id": "call-b", "function": {"name": "web_search", "arguments": "{}"}},
    ]}
    replies = iter([[calls], ["Done"]])
    rig.client.stream_with_tools.side_effect = lambda messages, **kwargs: iter(next(replies))
    assert list(rig.stream.stream(rig.messages, {})) == ["Done"]
    assert order == ["tasks_update", "web_search"]
    assert [(e["event"], e["name"]) for e in rig.queued] == [
        ("tool_call", "tasks_update"), ("tool_result", "tasks_update"),
        ("tool_call", "web_search"), ("tool_result", "web_search")]
