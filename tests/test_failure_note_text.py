"""TASK-4347: the person sees why a turn failed; the model never reads it as its own words."""
from __future__ import annotations

import pytest

from llm_bawt.calls.live_voice import recent_lines
from llm_bawt.memory.cut_off_text import (
    FAILED_TITLE, OLD_OUT_OF_ROOM_TAIL, OUT_OF_ROOM_NO_EFFORT_TAIL, OUT_OF_ROOM_TAIL, as_model_reads, failure_note,
)
from llm_bawt.memory.heard_cut import heard_text
from llm_bawt.memory.summarization import Session, format_session_for_summarization
from llm_bawt.models.message import Message
from llm_bawt.service import model_failure
from llm_bawt.service.model_failure import classify
from llm_bawt.service.turn_stream_context import OUT_OF_ROOM_ERROR
from llm_bawt.service.turn_stream_finalize import turn_failure_suffix
from tests.context_rows import context_rows
from tests.test_history_summary_expansion import _Backend, _history

HALF = "One, two,"
NOTE = turn_failure_suffix("", OUT_OF_ROOM_ERROR)




def _model_failures():
    """Every message a model failure can end a turn with, as the app words it."""
    ollama = {"access_vendor": "local", "engine_kind": "ollama", "upstream_model_id": "small"}
    silent = "No SDK messages for 300s"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model_failure, "_server", lambda *_: ("http://model.test", "http://model.test/v", {}))
        for answers, route, error in ((False, ollama, "refused"), (True, ollama, silent),
                                      (True, {}, silent), (True, {}, "HTTP 503"),
                                      (True, ollama, "Prompt is too long")):
            patch.setattr(model_failure, "_answers", lambda *_, up=answers: up)
            yield classify(None, route, "Al", error)


FAILURES = list(_model_failures())


def _failed(partial, error=OUT_OF_ROOM_ERROR, failure=None):
    return partial + turn_failure_suffix(partial, error, failure)


@pytest.mark.parametrize("partial", ["", HALF, "One.\n\nTwo."])
@pytest.mark.parametrize("error, failure", [
    (OUT_OF_ROOM_ERROR, None), ("HTTP 500\n\nbody", None), (None, None),
    *((None, failure) for failure in FAILURES),
])
def test_the_failure_note_goes_and_the_reply_stays(partial, error, failure):
    assert as_model_reads("assistant", _failed(partial, error, failure)) == partial


@pytest.mark.parametrize("tail", [OUT_OF_ROOM_TAIL, OUT_OF_ROOM_NO_EFFORT_TAIL, OLD_OUT_OF_ROOM_TAIL])
def test_every_out_of_room_wording_ever_saved_goes(tail):
    note = failure_note(FAILED_TITLE, OUT_OF_ROOM_ERROR)
    assert as_model_reads("assistant", f"{HALF}\n\n{note}\n\n{tail}") == HALF


@pytest.mark.parametrize("role, content", [
    ("user", _failed(HALF)),
    ("assistant", _failed(HALF) + "\n\nThat is what the app says."),
    ("assistant", "⚠️ **Careful** — this deletes things."),
    ("assistant", "⚠️ **Model too slow** — Try a smaller model."),
    ("assistant", "⚠️ **Model not answering** — Restart it, or pick another model."),
    ("assistant", "⚠️ **Model too slow** — Try a smaller— (interrupted by user)"),
    ("assistant", "⚠️— (interrupted by user)"),
    ("assistant", "⚠️ **Model— (interrupted by user)"),
    ("assistant", "⚠️ **Model too slow** — Try— (interrupted by user)"),
    ("assistant", "It said ⚠️ **Turn failed** — and stopped."),
])
def test_anything_else_stays(role, content):
    assert as_model_reads(role, content) == content


def test_an_earlier_quoted_note_stays():
    quoted = _failed(HALF) + "\n\nThat is what the app says."
    assert as_model_reads("assistant", _failed(quoted)) == quoted


@pytest.mark.parametrize("partial", ["", HALF])
@pytest.mark.parametrize("failure", [None, *FAILURES])
def test_a_note_the_user_spoke_over_goes_once_it_can_be_told_apart(partial, failure):
    saved = _failed(partial, failure=failure)
    known = "Al's" if failure else "failed**"
    for at in range(saved.index(known) + len(known), len(saved)):
        heard = heard_text(saved, at)
        assert as_model_reads("assistant", heard) == partial, heard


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
    assert recent_lines([{"role": "assistant", "content": NOTE}], "Rowan") == []
