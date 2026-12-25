"""A blank model reply is retried once, then shown as a notice, never silence (TASK-2841)."""
from __future__ import annotations

from llm_bawt.models.message import Message
from llm_bawt.tools import streaming
from llm_bawt.prompts.synced_defaults import shipped_body
from llm_bawt.tools.blank_reply import BLANK_REPLY_NOTICE
from llm_bawt.tools.loop import ToolLoop


class ScriptedClient:
    """Returns scripted replies and records the messages of every call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[list] = []

    def query(self, messages, **_kwargs):
        self.calls.append(list(messages))
        return self.replies.pop(0)

    def supports_native_tools(self):
        return False


def _loop_run(replies):
    client = ScriptedClient(replies)
    result = ToolLoop(user_id="fixture-owner", tool_format="react").run(
        [Message(role="user", content="What's on the board?")], client)
    return result, client


def test_empty_reply_is_retried_once():
    result, client = _loop_run(["", "Three cards are in progress."])
    assert result == "Three cards are in progress."
    assert len(client.calls) == 2
    assert client.calls[1][-1].content == shipped_body("tools.blank_reply_nudge")


def test_scaffolding_only_reply_is_retried_with_the_raw_reply_kept():
    raw = "Thought: I should load the board tool first."
    result, client = _loop_run([raw, "Here's the board."])
    assert result == "Here's the board."
    retry = client.calls[1]
    assert [m.role for m in retry[-2:]] == ["assistant", "user"]
    assert retry[-2].content == raw and retry[-1].content == shipped_body("tools.blank_reply_nudge")


def test_second_blank_reply_becomes_a_visible_notice():
    result, client = _loop_run(["", "Thought: hmm"])
    assert result == BLANK_REPLY_NOTICE
    assert len(client.calls) == 2


def test_visible_reply_is_not_retried():
    result, client = _loop_run(["Hello."])
    assert result == "Hello." and len(client.calls) == 1


def _stream(replies):
    calls: list[list] = []
    pending = list(replies)

    def stream_fn(msgs, stop_sequences=None):
        calls.append(list(msgs))
        return iter([pending.pop(0)])

    items = list(streaming.stream_with_tools(
        messages=[Message(role="user", content="What's on the board?")],
        stream_fn=stream_fn, tool_format="react", user_id="fixture-owner",
    ))
    return "".join(i for i in items if isinstance(i, str)), calls


def test_stream_retries_a_blank_reply_once():
    text, calls = _stream(["Thought: let me check.", "Two cards are open."])
    assert text == "Two cards are open."
    assert len(calls) == 2 and calls[1][-1].content == shipped_body("tools.blank_reply_nudge")


def test_stream_second_blank_reply_becomes_a_visible_notice():
    text, calls = _stream(["", ""])
    assert text == BLANK_REPLY_NOTICE and len(calls) == 2


def test_stream_second_blank_reply_goes_to_on_empty_instead_of_the_notice():
    """The service fails that turn rather than saving the notice as an answer (TASK-3763)."""
    empties = []
    items = list(streaming.stream_with_tools(
        messages=[Message(role="user", content="What's on the board?")],
        stream_fn=lambda _msgs, stop_sequences=None: iter([""]),
        tool_format="react", user_id="fixture-owner", on_empty=lambda: empties.append(True),
    ))
    assert items == [] and empties == [True]
