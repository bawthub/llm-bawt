"""TASK-3483: parallel read-only calls, reasoning pass-back, read-only detection."""
from __future__ import annotations

import threading
from types import SimpleNamespace

from llm_bawt.clients.reasoning_stream import StreamedReasoning
from llm_bawt.models.message import Message
from llm_bawt.tools.call_batch import can_run_in_parallel, run_parallel, timed_call
from llm_bawt.tools.executor import ToolExecutor


def test_reads_run_at_once_and_results_keep_call_order():
    barrier = threading.Barrier(3, timeout=5)

    def call(value):
        def run():
            barrier.wait()  # deadlocks unless all three run together
            return f"<tool_result>{value}</tool_result>"
        return run
    results = run_parallel([("a", call("a")), ("b", call("b")), ("c", call("c"))])
    assert results == ["<tool_result>a</tool_result>", "<tool_result>b</tool_result>",
                       "<tool_result>c</tool_result>"]


def test_parallel_only_when_several_calls_are_all_reads():
    reads = SimpleNamespace(is_read_only=lambda name: name != "remember")
    assert can_run_in_parallel(reads, ["web_search", "time"])
    assert not can_run_in_parallel(reads, ["web_search"])
    assert not can_run_in_parallel(reads, ["web_search", "remember"])
    assert not can_run_in_parallel(SimpleNamespace(), ["web_search", "time"])


def test_timed_call_logs_one_line_with_size_and_status(caplog):
    caplog.set_level("INFO", logger="llm_bawt.tools.call_batch")
    assert timed_call("web_fetch", lambda: "<tool_result>body</tool_result>") == "<tool_result>body</tool_result>"
    line = caplog.records[-1].getMessage()
    assert "web_fetch" in line and "ms" in line and "chars" in line and line.endswith("ok")


def _delta(**fields):
    return SimpleNamespace(**{"reasoning_content": None, "reasoning": None,
                              "reasoning_details": None, **fields})


def test_streamed_reasoning_is_shown_and_returned_as_sent():
    deepseek = StreamedReasoning()
    assert deepseek.add(_delta(reasoning_content="Let me ")) == "Let me "
    deepseek.add(_delta(reasoning_content="check."))
    assert deepseek.fields() == {"reasoning_content": "Let me check."}

    openrouter = StreamedReasoning()
    assert openrouter.add(_delta(reasoning="Think", reasoning_details=[
        {"type": "reasoning.text", "index": 0, "text": "Think"}])) == "Think"
    openrouter.add(_delta(reasoning="ing", reasoning_details=[
        {"type": "reasoning.text", "index": 0, "text": "ing", "signature": "sig"}]))
    assert openrouter.fields() == {"reasoning_details": [
        {"type": "reasoning.text", "index": 0, "text": "Thinking", "signature": "sig"}]}

    plain = StreamedReasoning()
    plain.add(_delta(reasoning="Only text"))
    assert plain.fields() == {"reasoning": "Only text"}
    assert StreamedReasoning().fields() == {}


def test_reasoning_goes_back_only_on_the_assistant_message():
    fields = {"reasoning_content": "Because."}
    assistant = Message(role="assistant", content="", reasoning_fields=fields,
                        tool_calls=[{"id": "call_1", "name": "time", "arguments": "{}"}])
    assert assistant.to_api_format()["reasoning_content"] == "Because."
    assert "reasoning_content" not in Message(role="user", content="hi").to_api_format()


def _executor(catalog=(), loaded=None):
    executor = ToolExecutor.__new__(ToolExecutor)
    executor._handlers = {"remember": object()}
    executor.remote_mcp = None
    executor.ha_native_client = None
    executor.mcp_loaded = loaded or {}
    executor.bawthub_mcp = SimpleNamespace(cached_catalog=lambda: list(catalog))
    return executor


def test_read_only_comes_from_local_lookups_and_the_mcp_hint():
    board = SimpleNamespace(name="tasks_board", read_only=True)
    update = SimpleNamespace(name="tasks_update", read_only=False)
    executor = _executor(catalog=[board, update])
    assert executor.is_read_only("web_search") and executor.is_read_only("tasks_board")
    assert not executor.is_read_only("tasks_update")
    assert not executor.is_read_only("remember")  # a local write
    assert not executor.is_read_only("tool_search")  # changes what is loaded
    assert not executor.is_read_only("unknown_tool")
    loaded = _executor(loaded={"tasks_get": SimpleNamespace(name="tasks_get", read_only=True)})
    assert loaded.is_read_only("tasks_get")
