"""A canonical write destination must not become an explicit history read."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt.models.message import Message
from llm_bawt.service import first_run
from llm_bawt.service.core import ServiceLLMBawt


@pytest.fixture(autouse=True)
def no_settings_database(monkeypatch):
    # Every turn looks up the first week's guidance; without a database there is none.
    monkeypatch.setattr(first_run, "get_runtime_settings_store", lambda _config: SimpleNamespace(engine=None))


def service(*, explicit=None):
    bawt = ServiceLLMBawt.__new__(ServiceLLMBawt)
    bawt.config, bawt.bot_id, bawt.user_id = SimpleNamespace(), "helper", "operator"
    bawt._session_id_override = explicit
    bawt.model_definition = {"type": "openai"}
    history = [
        Message(role="user", content="unsummarized prior-session context"),
        Message(role="assistant", content="current-session context"),
    ]
    bawt.history_manager = SimpleNamespace(load_history=Mock(), add_message=Mock(), messages=list(history))
    bawt._refresh_history_if_stale = Mock()
    bawt.invalidate_history_cache = Mock()
    bawt._build_context_messages = Mock(return_value=history)
    return bawt, history


def test_continuous_protocol_turn_reads_continuous_pool_and_only_pins_user_write():
    bawt, history = service()
    result = bawt.prepare_messages_for_query("continue", history_write_session_id="bound-session")
    assert result is history
    assert result[0].content == "unsummarized prior-session context"
    bawt._refresh_history_if_stale.assert_called_once()
    bawt.history_manager.load_history.assert_not_called()
    bawt.invalidate_history_cache.assert_not_called()
    assert bawt.history_manager.add_message.call_args.kwargs["session_id"] == "bound-session"
    assert bawt._session_id_override is None


@pytest.mark.parametrize("model_type", ["agent_backend", "claude-code"])
def test_an_agent_turn_reads_no_history_and_still_saves_the_message(model_type):
    # TASK-4671: it is sent none of it, and the read held up every reply.
    bawt, _ = service()
    bawt.model_definition = {"type": model_type}
    bawt.prepare_messages_for_query("continue", history_write_session_id="bound-session")
    bawt._refresh_history_if_stale.assert_not_called()
    bawt.history_manager.load_history.assert_not_called()
    assert bawt.history_manager.add_message.call_args.kwargs["session_id"] == "bound-session"


def test_explicit_selection_keeps_its_scoped_read_and_the_same_pinned_write():
    bawt, _ = service(explicit="selected-session")
    bawt.prepare_messages_for_query("continue", history_write_session_id="selected-session")
    bawt.history_manager.load_history.assert_called_once_with(session_id="selected-session")
    bawt.invalidate_history_cache.assert_called_once()
    bawt._refresh_history_if_stale.assert_not_called()
    assert bawt.history_manager.add_message.call_args.kwargs["session_id"] == "selected-session"


def test_reset_successor_pins_writes_but_reads_the_continuous_seed():
    # TASK-3394: the first turn of a fresh session carries the bounded seed of
    # the predecessor's raw rows, not the empty successor's scoped pool.
    bawt, history = service(explicit="successor")
    bawt._session_override_seeds = True
    result = bawt.prepare_messages_for_query("hello again")
    assert result is history
    bawt.history_manager.load_history.assert_not_called()
    bawt.invalidate_history_cache.assert_called_once()
    bawt._refresh_history_if_stale.assert_called_once()
    assert bawt.history_manager.add_message.call_args.kwargs["session_id"] == "successor"


def test_conflicting_explicit_read_and_write_pin_fail_before_history_side_effects():
    bawt, _ = service(explicit="selected-session")
    with pytest.raises(ValueError, match="match explicit selection"):
        bawt.prepare_messages_for_query("continue", history_write_session_id="different-session")
    bawt.history_manager.load_history.assert_not_called()
    bawt._refresh_history_if_stale.assert_not_called()
    bawt.history_manager.add_message.assert_not_called()


@pytest.mark.parametrize("explicit", [None, "selected-session"])
def test_legacy_prepare_keeps_its_existing_read_and_write_behavior(explicit):
    bawt, _ = service(explicit=explicit)
    bawt.prepare_messages_for_query("legacy")
    assert bawt.history_manager.add_message.call_args.kwargs["session_id"] == explicit
    if explicit:
        bawt.history_manager.load_history.assert_called_once_with(session_id=explicit)
    else:
        bawt._refresh_history_if_stale.assert_called_once()


@pytest.mark.parametrize("pin", ["", " session ", "x" * 37, 123])
def test_invalid_write_pin_does_not_read_or_write_history(pin):
    bawt, _ = service()
    with pytest.raises(ValueError, match="history write pin"):
        bawt.prepare_messages_for_query("continue", history_write_session_id=pin)
    bawt.history_manager.load_history.assert_not_called()
    bawt._refresh_history_if_stale.assert_not_called()
    bawt.history_manager.add_message.assert_not_called()


@pytest.mark.parametrize("week, suffix, sent", [
    ("guidance", None, "note"), ("guidance", "files", "files\n\nnote"), (None, "files", "files")])
def test_the_phone_note_follows_a_first_week_message_and_is_never_saved(monkeypatch, week, suffix, sent):
    monkeypatch.setattr(first_run, "week_prompt", lambda *args, **kwargs: week)
    monkeypatch.setattr(first_run, "phone_note", lambda *args, **kwargs: "note")
    bawt, _ = service()
    bawt.prepare_messages_for_query("on my phone", context_suffix=suffix)
    assert bawt._build_context_messages.call_args.kwargs["context_suffix"] == sent
    assert "note" not in str(bawt.history_manager.add_message.call_args)


@pytest.mark.parametrize("model_type, first, then", [("agent_backend", "tour", None), ("openai", "tour", "tour")])
def test_the_tour_follows_the_message_that_asks_and_stays_while_a_bot_without_a_transcript_needs_it(
        monkeypatch, model_type, first, then):
    monkeypatch.setattr(first_run, "tour", lambda *args: "tour")
    bawt, _ = service()
    bawt.model_definition = {"type": model_type}

    def sent(prompt):
        bawt.prepare_messages_for_query(prompt)
        assert "tour'" not in str(bawt.history_manager.add_message.call_args)
        return bawt._build_context_messages.call_args.kwargs["context_suffix"]

    assert sent("hello") is None
    assert sent("Show me around") == first
    bawt.history_manager.messages = [Message(role="user", content="Show me around")]
    assert sent("I'm a baker") == then
    bawt.history_manager.messages[0].timestamp -= 2 * 24 * 3600
    assert sent("Any news?") is None


@pytest.mark.parametrize("message, asks", [
    ("Show me around", True), ("okay, can you show me around BawtHub please?", True), ("Nova, show me around!", True),
    ("Carry on with the tour", True), ("start the tour again", True), ("Take the tour now.", True), ("/tour", True),
    ("Give me the tour, one stop at a time", True), ("Give me the tour - one step at a time, please. I’m new here!", True),
    ("start the tour from the beginning and take it slow", True), ("Show me around, step by step", True),
    ("Give me the tour of the app when you're ready", True),
    ("Give me the tour dates for Taylor Swift", False), ("What does the tour do?", False), ("Give me the tour of Rome", False),
    ("Start the tour page with a photo, one step at a time", False), ("Don’t give me the tour again", False),
    ("Did you give me the tour, or was that Nova?", False), ("Give me the tour, one stop at a timer", False),
    ("Show me around the castle", False), ("Write a page called show me around for my hotel", False),
    ("Plan a tour of Rome", False), ("", False)])
def test_only_a_message_that_asks_for_the_tour_gets_it(monkeypatch, message, asks):
    monkeypatch.setattr(first_run, "tour", lambda *args: "tour")
    assert first_run.tour_note(None, "helper", "sam", [Message(role="user", content=message)]) == ("tour" if asks else None)
