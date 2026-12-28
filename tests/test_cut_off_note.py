"""TASK-4323: a reply with text that stopped at its limit is finished, with a note."""
from __future__ import annotations

import json

import pytest

from llm_bawt.clients.openai_client import OpenAIClient
from llm_bawt.clients.usage_hook import last_finish_reason
from llm_bawt.service import turn_stream_worker
from llm_bawt.service.model_failure import ModelFailure
from llm_bawt.tools.blank_reply import OUT_OF_ROOM_NOTICE
from llm_bawt.tools.cut_off_note import CUT_OFF_NOTE, with_cut_off_note
from llm_bawt.tools.tool_round import TOOL_LIMIT_REPLY
from llm_bawt.utils.provider_errors import TOOL_CUT_OFF_ERROR, ProviderError
from tests.support.turn_context import running_turn, stream_worker, turn_log_store
from tests.test_anthropic_chat_client import CALL, TOOLS, _client, _reply
from tests.test_job_request_options import _bare
from tests.test_reply_room import HELLO, _chunk, _responses, _text


def _chat_completions(text, finish):
    client = _bare(OpenAIClient)
    client.model_definition = {}
    client.config.SYSTEM_MESSAGE = ""
    client._chat_create_with_fallback = lambda _payload: iter([_chunk(content=text), _chunk(finish=finish)])
    return client


def _claude(text, stop):
    return _client(_reply([{"type": "text", "text": text}], stop))[0]


@pytest.fixture
def run(monkeypatch, tmp_path):
    """``run(stream)`` -> what the reader got, and the saved turn."""
    monkeypatch.setattr(turn_stream_worker, "explain_model_failure",
                        lambda _bawt, error, **_: ModelFailure("Model", f"explained: {error}"))
    store = turn_log_store(tmp_path / "turns.db")

    def go(stream):
        owner = running_turn(store, agent=False)
        worker, _ctx, chunks, _events = stream_worker(
            store, monkeypatch, lambda *_a, **_k: stream(), owner)
        worker._stream_to_queue()
        return chunks, store.get_turn("A")
    return go


CUT_OFF = {
    "chat completions": lambda: _chat_completions("Half an", "length"),
    "responses": lambda: _responses(_text("Half an")),
    "claude": lambda: _claude("Half an", "max_tokens"),
    "claude, window full": lambda: _claude("Half an", "model_context_window_exceeded"),
}


@pytest.mark.parametrize("client", CUT_OFF.values(), ids=CUT_OFF)
@pytest.mark.parametrize("method", ["stream_raw", "stream_with_tools"])
def test_every_client_ends_a_cut_off_reply_with_the_note_live_and_saved(run, client, method):
    chunks, row = run(lambda: getattr(client(), method)(HELLO))
    assert chunks[-1] is None and not any(isinstance(c, Exception) for c in chunks)
    live = "".join(c for c in chunks if isinstance(c, str))
    assert live == row.response_text == f"Half an\n\n{CUT_OFF_NOTE}"
    assert row.status == "ok" and not row.error_text


@pytest.mark.parametrize("client", [
    lambda: _chat_completions("All of it.", "stop"), lambda: _claude("All of it.", "end_turn"),
], ids=["chat completions", "claude"])
def test_a_finished_reply_gets_no_note(run, client):
    last_finish_reason.set("length")  # left over from an earlier call
    _chunks, row = run(lambda: client().stream_raw(HELLO))
    assert (row.status, row.response_text) == ("ok", "All of it.")
    # A crash from here on doesn't make it a reply cut off partway (TASK-4646).
    assert json.loads(row.request_json)["in_process_run"] == {"state": "ended"}


def test_a_cut_off_reply_without_text_is_still_an_empty_reply(run):
    _chunks, row = run(lambda: _responses(_text("\n")).stream_raw(HELLO))
    assert row.status == "error" and CUT_OFF_NOTE not in (row.response_text or "")


def test_a_filtered_reply_is_still_a_failure(run):
    _chunks, row = run(lambda: _responses(_text("Half an"), reason="content_filter").stream_raw(HELLO))
    assert row.status == "error" and CUT_OFF_NOTE not in row.response_text


def test_a_claude_tool_call_cut_off_at_the_limit_is_an_error():
    client, _sent = _client(_reply([{"type": "text", "text": "Checking."}, CALL], "max_tokens"))
    received = []
    with pytest.raises(ProviderError, match=TOOL_CUT_OFF_ERROR):
        for item in client.stream_with_tools(HELLO, tools_schema=TOOLS):
            received.append(item)
    assert received == ["Checking."]


def _noted(*items, reason="length"):
    def stream():
        yield from items
        last_finish_reason.set(reason)
    return "".join(i for i in with_cut_off_note(stream()) if isinstance(i, str))


@pytest.mark.parametrize("text, closing", [
    ("```py\nx = 1", "\n```"),
    ("~~~~\n```\n~~~", "\n~~~~"),
    ("```py\nx = 1\n```\nand", ""),
    ("- step\n    ```sh\n    ls", "\n```"),
    ("use ```x``` here\n```x``` too", ""),
])
def test_the_note_never_lands_inside_a_code_block(text, closing):
    assert _noted(text) == f"{text}{closing}\n\n{CUT_OFF_NOTE}"


@pytest.mark.parametrize("items", [
    (), ("  \n",), (OUT_OF_ROOM_NOTICE,), ("Let me look.", {"event": "x"}, TOOL_LIMIT_REPLY),
])
def test_replies_that_already_say_why_they_stopped_get_no_note(items):
    assert _noted(*items) == "".join(i for i in items if isinstance(i, str))


def test_the_text_may_come_before_a_tool_round():
    assert _noted("Look", {"event": "tool_call"}, "ing at") == f"Looking at\n\n{CUT_OFF_NOTE}"


def test_stopping_the_turn_closes_the_model_stream():
    closed = []

    def stream():
        try:
            yield "Half"
            yield "more"
        finally:
            closed.append(True)

    noted = with_cut_off_note(stream())
    assert next(noted) == "Half"
    noted.close()
    assert closed == [True]
