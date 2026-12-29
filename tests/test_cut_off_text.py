"""TASK-4339: the person sees the cut-off note; the model never reads it as its own words."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_bawt.calls.live_voice import recent_lines
from llm_bawt.core.base import BaseLLMBawt
from llm_bawt.memory.cut_off_text import STOPPED_NOTE, without_cut_off_note
from llm_bawt.memory.heard_cut import heard_text
from llm_bawt.memory.summarization import Session, format_session_for_summarization, summarize_session_heuristic
from llm_bawt.models.message import Message
from llm_bawt.prompts.text import prompt_text
from llm_bawt.service.quota_fallback_digest import build_digest
from llm_bawt.tools.cut_off_note import CUT_OFF_NOTE, cut_off_ending
from tests.context_rows import context_rows
from tests.test_delivery_context_prefix import _chat_bot
from tests.test_history_summary_expansion import _Backend, _history
from tests.test_local_model_conversation import _bot

HALF = "One, two,"
SAVED = HALF + cut_off_ending(HALF)
STOPPED = HALF + cut_off_ending(HALF, STOPPED_NOTE)
MARKER = prompt_text("chat.cut_off_marker")


@pytest.mark.parametrize(("role", "content", "read"), [
    ("assistant", SAVED, HALF),
    ("assistant", SAVED + "\n", HALF),
    ("assistant", STOPPED, HALF),
    ("assistant", heard_text(STOPPED, STOPPED.index("before it")), HALF),
    ("assistant", STOPPED_NOTE, ""),  # cut off before it said anything
    ("user", STOPPED, None),
    ("assistant", "```py\nx = 1" + cut_off_ending("```py\nx = 1"), "```py\nx = 1\n```"),
    ("assistant", f"The note says:{cut_off_ending('x')} Then more.", None),
    ("assistant", HALF, None),
    ("assistant", SAVED.removeprefix(HALF + "\n\n"), None),  # a whole reply, not a note under one
    ("assistant", heard_text("_This one is quoted", len("_This one")), None),
    ("assistant", heard_text("_This is emphasis_", len("_This")), None),
    ("user", SAVED, None),
])
def test_only_the_note_ending_a_bots_own_message_goes(role, content, read):
    assert without_cut_off_note(role, content) == (content if read is None else read)


def test_the_note_goes_wherever_in_it_the_user_spoke_over_it():
    read = {without_cut_off_note("assistant", heard_text(SAVED, at))
            for at in range(SAVED.index("_This") + len("_This"), len(SAVED))}
    assert read == {HALF}
    # Spoken over before the note: nothing of it was kept.
    before = heard_text(SAVED, len(HALF))
    assert without_cut_off_note("assistant", before) == before


def _rows():
    return [Message("user", "count", timestamp=1.0), Message("assistant", SAVED, timestamp=2.0),
            Message("user", "continue", timestamp=3.0)]


@pytest.mark.parametrize("delivery", ["inline", "seed"])
@pytest.mark.parametrize("max_tokens", [0, 10_000])
def test_history_and_recap_carry_the_reply_without_the_note(delivery, max_tokens):
    history = _history({"history_tokens": 1000, "summary_count": 5}, _Backend({}))
    history.messages = _rows()
    rows = context_rows(history, max_tokens=max_tokens, delivery=delivery)
    assert [(m.content, m.cut_off) for m in rows[-3:]] == [("count", False), (HALF, True), ("continue", False)]
    assert history.messages[1].content == SAVED  # what is saved, and shown, stays


def test_a_summary_opened_back_up_carries_the_reply_without_the_note():
    history = _history({"history_tokens": 1000, "summary_count": 5}, _Backend({"s": _rows()}))
    history.messages = [Message("summary", "they counted", timestamp=3.0, db_id="s"),
                        Message("user", "hi", timestamp=9.0)]
    rows = context_rows(history, max_tokens=10_000, delivery="seed")
    assert [m.content for m in rows[-4:]] == ["count", HALF, "continue", "hi"]


@pytest.mark.parametrize("kind", ["chat", "local"])
def test_the_model_is_told_outside_its_own_message(monkeypatch, kind):
    history = _history({"history_tokens": 1000, "summary_count": 5}, _Backend({}))
    history.messages = _rows()
    rows = history.build_context_payload().inline_history
    if kind == "chat":
        bot = _chat_bot(monkeypatch)
        bot.history_manager = SimpleNamespace(
            build_context_payload=lambda **_: SimpleNamespace(inline_history=list(rows)))
    else:
        bot = _bot(monkeypatch, "local")
        bot._history_messages = lambda: list(rows)
    sent = BaseLLMBawt._build_context_messages(bot, "continue")
    assert [(m.role, m.content) for m in sent[-4:]] == [
        ("user", "count"), ("assistant", HALF), ("user", MARKER), ("user", "continue")]


def test_summaries_are_made_without_the_note():
    session = Session(start_timestamp=1.0, end_timestamp=2.0, message_ids=["a", "b"], messages=[
        {"id": "a", "role": "user", "content": "count", "timestamp": 1.0},
        {"id": "b", "role": "assistant", "content": SAVED, "timestamp": 2.0}])
    assert format_session_for_summarization(session) == f"User: count\nAssistant: {HALF}"
    assert "cut off" not in summarize_session_heuristic(session)


def test_a_live_voice_and_a_usage_limit_digest_leave_it_out():
    assert recent_lines([{"role": "assistant", "content": SAVED}], "Rowan") == [
        {"role": "user", "content": f"[Rowan wrote in the chat] {HALF}"}]
    assert build_digest(user_prompt="count", reply=SAVED, tool_details=None)["reply"] == HALF
