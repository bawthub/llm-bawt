"""TASK-4347: the person sees why a turn failed; the model never reads it as its own words."""
from __future__ import annotations

import pytest

from llm_bawt.calls.live_voice import recent_lines
from llm_bawt.memory.cut_off_text import as_model_reads
from llm_bawt.memory.heard_cut import heard_text
from llm_bawt.memory.summarization import Session, format_session_for_summarization
from llm_bawt.models.message import Message
from llm_bawt.service.model_failure import TITLES, ModelFailure
from llm_bawt.service.turn_stream_context import OUT_OF_ROOM_ERROR
from llm_bawt.service.turn_stream_finalize import turn_failure_suffix
from tests.context_rows import context_rows
from tests.test_history_summary_expansion import _Backend, _history

HALF = "One, two,"
NOTE = turn_failure_suffix("", OUT_OF_ROOM_ERROR)


def _failed(partial, error=OUT_OF_ROOM_ERROR, failure=None):
    return partial + turn_failure_suffix(partial, error, failure)


@pytest.mark.parametrize("partial", ["", HALF, "One.\n\nTwo."])
@pytest.mark.parametrize("error, failure", [
    (OUT_OF_ROOM_ERROR, None), ("HTTP 500\n\nbody", None), (None, None),
    *((None, ModelFailure(title, "Pick another model.")) for title in TITLES),
])
def test_the_failure_note_goes_and_the_reply_stays(partial, error, failure):
    assert as_model_reads("assistant", _failed(partial, error, failure)) == partial


@pytest.mark.parametrize("role, content", [
    ("user", _failed(HALF)),
    ("assistant", _failed(HALF) + "\n\nThat is what the app says."),
    ("assistant", "⚠️ **Careful** — this deletes things."),
    ("assistant", "It said ⚠️ **Turn failed** — and stopped."),
])
def test_anything_else_stays(role, content):
    assert as_model_reads(role, content) == content


def test_an_earlier_quoted_note_stays():
    quoted = _failed(HALF) + "\n\nThat is what the app says."
    assert as_model_reads("assistant", _failed(quoted)) == quoted


def test_a_note_the_user_spoke_over_goes():
    saved = _failed(HALF)
    assert as_model_reads("assistant", heard_text(saved, saved.index("while"))) == HALF


@pytest.mark.parametrize("delivery", ["inline", "seed"])
def test_history_leaves_out_a_failed_turn_that_said_nothing(delivery):
    history = _history({"history_tokens": 1000, "summary_count": 5}, _Backend({}))
    history.messages = [
        Message("user", "count", timestamp=1.0), Message("assistant", NOTE, timestamp=2.0),
        Message("user", "again", timestamp=3.0), Message("assistant", _failed(HALF), timestamp=4.0),
        Message("user", "continue", timestamp=5.0)]
    rows = context_rows(history, max_tokens=10_000, delivery=delivery)
    assert [(m.content, m.cut_off) for m in rows[-4:]] == [
        ("count", False), ("again", False), (HALF, True), ("continue", False)]
    assert history.messages[1].content == NOTE  # what is saved, and shown, stays


def test_summaries_and_a_live_voice_leave_it_out():
    session = Session(start_timestamp=1.0, end_timestamp=2.0, message_ids=["a", "b"], messages=[
        {"id": "a", "role": "user", "content": "count", "timestamp": 1.0},
        {"id": "b", "role": "assistant", "content": NOTE, "timestamp": 2.0}])
    assert format_session_for_summarization(session) == "User: count"
    assert recent_lines([{"role": "assistant", "content": NOTE}]) == []
