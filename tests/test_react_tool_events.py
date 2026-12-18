"""Text/ReAct tool streaming emits the same tool-event items as native tools."""
from __future__ import annotations

import re
from types import SimpleNamespace
from unittest.mock import Mock

from llm_bawt.models.message import Message
from llm_bawt.tools import streaming


def _run(monkeypatch, result, **kwargs):
    executor = SimpleNamespace(execute=Mock(return_value=result))
    monkeypatch.setattr(streaming, "ToolExecutor", Mock(return_value=executor))
    replies = iter([['Action: time\nAction Input: {"zone": "UTC"}'], ["It is noon."]])
    details: list[dict] = []
    items = list(streaming.stream_with_tools(
        messages=[Message(role="user", content="Time?")],
        stream_fn=lambda _msgs, stop_sequences=None: iter(next(replies)),
        tool_format="react", tool_call_details=details, user_id="fixture-owner",
        trigger_message_id="fixture-message", **kwargs,
    ))
    return items, details, executor


def test_react_yields_tool_events_for_the_interceptor(monkeypatch):
    items, details, executor = _run(
        monkeypatch, "<tool_result>12:00</tool_result>", emit_tool_events=True)
    executor.execute.assert_called_once()
    call, result = [item for item in items if isinstance(item, dict)]
    call_id = call.pop("tool_use_id")
    response_id = call.pop("response_id")
    assert call == {"event": "tool_call", "name": "time", "arguments": {"zone": "UTC"},
                    "trigger_message_id": "fixture-message"}
    assert re.fullmatch(r"resp_[0-9a-f]{12}_1", response_id)
    assert re.fullmatch(r"react_[0-9a-f]{12}_1", call_id)
    assert result["event"] == "tool_result" and result["tool_use_id"] == call_id
    assert result["result"] == "12:00" and result["is_error"] is False
    assert details == []  # The interceptor records details from the events.
    assert "It is noon." in "".join(i for i in items if isinstance(i, str))


def test_react_call_ids_differ_between_turns(monkeypatch):
    """The UI keys tool rows by this id; reusing react_1 in the next turn left that
    turn's rows pending, so they rendered Interrupted (TASK-2818)."""
    ids = []
    for _ in range(2):
        items, _details, _executor = _run(monkeypatch, "<tool_result>12:00</tool_result>", emit_tool_events=True)
        ids.append(next(i["tool_use_id"] for i in items if isinstance(i, dict)))
    assert ids[0] != ids[1]


def test_react_without_events_keeps_plain_text_and_details(monkeypatch):
    items, details, _ = _run(monkeypatch, "<tool_result>12:00</tool_result>")
    assert all(isinstance(item, str) for item in items)
    assert [d["tool"] for d in details] == ["time"]


def _react_handler_with_calls(monkeypatch, calls):
    """The real ReAct handler, except its first parse returns ``calls``."""
    from llm_bawt.tools.formats.react import ReActFormatHandler
    from llm_bawt.tools.formats.base import ToolCallRequest

    handler = ReActFormatHandler()
    parse = handler.parse_response
    seen = []

    def parse_response(response):
        seen.append(response)
        if len(seen) == 1:
            return [ToolCallRequest(name=n, arguments=a, raw_text=f"Action: {n}") for n, a in calls], ""
        return parse(response)
    handler.parse_response = parse_response
    monkeypatch.setattr(streaming, "get_format_handler", lambda _format: handler)


def test_react_runs_every_parsed_call_in_order(monkeypatch):
    """TASK-3483: a response with several calls runs all of them, not just the first."""
    _react_handler_with_calls(monkeypatch, [("time", {"zone": "UTC"}), ("remember", {"text": "x"})])
    results = {"time": "<tool_result>12:00</tool_result>", "remember": "<tool_result>saved</tool_result>"}
    executor = SimpleNamespace(execute=Mock(side_effect=lambda call: results[call.name]),
                               is_read_only=lambda name: name == "time")
    monkeypatch.setattr(streaming, "ToolExecutor", Mock(return_value=executor))
    requests = []

    def stream_fn(msgs, stop_sequences=None):
        requests.append(list(msgs))
        return iter(["calls"] if len(requests) == 1 else ["Done."])
    items = list(streaming.stream_with_tools(
        messages=[Message(role="user", content="Go")], stream_fn=stream_fn,
        tool_format="react", user_id="fixture-owner", emit_tool_events=True,
        trigger_message_id="fixture-message"))
    assert [c.args[0].name for c in executor.execute.call_args_list] == ["time", "remember"]
    events = [(i["event"], i["name"]) for i in items if isinstance(i, dict)]
    assert events == [("tool_call", "time"), ("tool_result", "time"),
                      ("tool_call", "remember"), ("tool_result", "remember")]
    ids = [i["tool_use_id"] for i in items if isinstance(i, dict) and i["event"] == "tool_call"]
    assert len(set(ids)) == 2
    observation = requests[1][-1].content
    assert "12:00" in observation and "saved" in observation
    assert "provide your answer" not in observation  # no early-answer nudge
    assert "Done." in "".join(i for i in items if isinstance(i, str))


def test_react_reads_run_side_by_side(monkeypatch):
    _react_handler_with_calls(monkeypatch, [("time", {"zone": "UTC"}), ("web_search", {"query": "q"})])
    import threading
    barrier = threading.Barrier(2, timeout=5)

    def execute(call):
        barrier.wait()  # both calls must be running at once
        return f"<tool_result>{call.name} ok</tool_result>"
    executor = SimpleNamespace(execute=Mock(side_effect=execute), is_read_only=lambda name: True)
    monkeypatch.setattr(streaming, "ToolExecutor", Mock(return_value=executor))
    replies = iter([["calls"], ["Done."]])
    items = list(streaming.stream_with_tools(
        messages=[Message(role="user", content="Go")],
        stream_fn=lambda _msgs, stop_sequences=None: iter(next(replies)),
        tool_format="react", user_id="fixture-owner", emit_tool_events=True))
    events = [(i["event"], i["name"]) for i in items if isinstance(i, dict)]
    assert events == [("tool_call", "time"), ("tool_call", "web_search"),
                      ("tool_result", "time"), ("tool_result", "web_search")]


def test_react_round_limit_says_so_instead_of_an_empty_reply(monkeypatch):
    from llm_bawt.tools.loop import TOOL_LIMIT_REPLY
    executor = SimpleNamespace(execute=Mock(return_value="<tool_result>12:00</tool_result>"))
    monkeypatch.setattr(streaming, "ToolExecutor", Mock(return_value=executor))
    items = list(streaming.stream_with_tools(
        messages=[Message(role="user", content="Time?")],
        stream_fn=lambda _msgs, stop_sequences=None: iter(['Action: time\nAction Input: {"zone": "UTC"}']),
        tool_format="react", user_id="fixture-owner", max_iterations=2))
    assert executor.execute.call_count == 2
    assert items[-1] == TOOL_LIMIT_REPLY


def test_react_stop_ends_the_turn_before_the_next_call(monkeypatch):
    from threading import Event
    cancel = Event()
    executor = SimpleNamespace(execute=Mock(return_value="<tool_result>12:00</tool_result>"))
    monkeypatch.setattr(streaming, "ToolExecutor", Mock(return_value=executor))

    def stream_fn(_msgs, stop_sequences=None):
        yield 'Action: time\nAction Input: {"zone": "UTC"}'
        cancel.set()
    items = list(streaming.stream_with_tools(
        messages=[Message(role="user", content="Time?")], stream_fn=stream_fn,
        tool_format="react", user_id="fixture-owner", cancel_event=cancel, emit_tool_events=True))
    executor.execute.assert_not_called()
    assert not any(isinstance(item, dict) for item in items)
