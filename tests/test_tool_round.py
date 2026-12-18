"""The shared tool round every chat-bot loop runs (TASK-3488)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

from llm_bawt.tools.tool_round import drain, native_call, run_round, text_call

SCHEMA = [{"type": "function", "function": {
    "name": "search", "parameters": {"required": ["query"]}}}]


def _executor(read_only=False):
    executor = Mock()
    executor.execute.side_effect = lambda call: f"<tool_result>{call.name} ok</tool_result>"
    executor.is_read_only.return_value = read_only
    executor.restore_loaded_tools.return_value = []
    return executor


def test_refused_call_never_runs_and_gets_an_error_result():
    executor = _executor()
    calls = [native_call({"id": "c1", "function": {"name": "search", "arguments": "{}"}},
                         tools_schema=SCHEMA)]
    events = list(run_round(executor, calls))
    executor.execute.assert_not_called()
    assert [e["event"] for e in events] == ["tool_call", "tool_result"]
    assert events[1]["is_error"] and "query" in events[1]["result"]


def test_missing_provider_id_gets_a_display_id_but_never_signs():
    rc = native_call({"function": {"name": "search", "arguments": '{"query": "x"}'}})
    assert rc.call_id.startswith("call_") and rc.call.tool_use_id == ""


def test_stop_before_a_serial_call_returns_none():
    executor = _executor()
    calls = [text_call(SimpleNamespace(name="remember", arguments={}, raw_text=""), "t1")]
    assert drain(run_round(executor, calls, cancelled=lambda: True)) is None
    executor.execute.assert_not_called()


def test_reads_run_together_and_report_in_call_order():
    executor = _executor(read_only=True)
    calls = [text_call(SimpleNamespace(name=n, arguments={}, raw_text=""), f"t{i}")
             for i, n in enumerate(["a", "b", "c"])]
    events = list(run_round(executor, calls, response_id="r1"))
    assert [e["event"] for e in events] == ["tool_call"] * 3 + ["tool_result"] * 3
    assert [e["tool_use_id"] for e in events[3:]] == ["t0", "t1", "t2"]
    assert all(e["response_id"] == "r1" for e in events)


def test_gate_refuses_a_call_at_start():
    executor = _executor()
    calls = [text_call(SimpleNamespace(name="remember", arguments={}, raw_text=""), "t1")]
    results = drain(run_round(executor, calls, gate=lambda _rc: "Not executed: budget expired."))
    executor.execute.assert_not_called()
    assert 'status="error"' in results[0]


def test_non_stream_loop_checks_required_arguments_like_native_streaming():
    from llm_bawt.tools.loop import ToolLoop
    from llm_bawt.tools.formats import ToolFormat

    loop = ToolLoop(user_id="test_user", tool_format=ToolFormat.NATIVE_OPENAI)
    loop.executor = _executor()
    loop.executor.mcp_tool_definitions.return_value = []
    replies = iter([("", [{"id": "c1", "function": {"name": "search", "arguments": "{}"}}]),
                    ("done", [])])
    client = Mock()
    client.supports_native_tools.return_value = True
    client.query_with_tools.side_effect = lambda *a, **k: next(replies)
    loop.format_handler = Mock(wraps=loop.format_handler)
    loop.format_handler.get_tools_schema.return_value = SCHEMA
    assert loop.run([SimpleNamespace(role="user", content="find x")], client) == "done"
    loop.executor.execute.assert_not_called()
    assert loop.get_tool_call_details()[0]["is_error"]
