"""Shared lifecycle intent validation, independent of delivery transport."""

import pytest

from llm_bawt.message_authorship import AuthorReference
from llm_bawt.service.session_lifecycle.intent import (
    Admission, Continuity, NewSessionIntent, NewSessionResult, Origin, Outcome, Stage,
)
from llm_bawt.service.session_lifecycle.lifecycle import NewSessionLifecycle


def _intent(**overrides):
    options = dict(
        bot_id="byte", user_id="operator", author=AuthorReference.user("operator"),
        continuity=Continuity.CONFIGURED, admission=Admission.WAIT,
        origin=Origin.CHAT_COMMAND, idempotency_key="delivery-one",
    )
    options.update(overrides)
    return NewSessionIntent(**options)


def test_system_is_bot_author_but_not_conversation_owner():
    intent = _intent(
        author=AuthorReference.bot("system"), origin=Origin.SESSION_API,
        admission=Admission.SKIP, expected_session_id="s1",
    )
    assert intent.bot_id == "byte" and intent.user_id == "operator"
    assert intent.author.to_dict()["entity_id"] == "system"
    assert intent.continuity is Continuity.CONFIGURED


@pytest.mark.parametrize("changes", [
    {"bot_id": ""}, {"user_id": " "}, {"idempotency_key": ""},
    {"author": AuthorReference.unknown()},
    {"admission": Admission.SKIP},
    {"follow_up": "  "},
])
def test_invalid_or_unfenced_intents_fail(changes):
    with pytest.raises(ValueError):
        _intent(**changes)


@pytest.mark.parametrize("mode", list(Continuity))
def test_standalone_and_follow_up_are_distinct(mode):
    assert _intent(continuity=mode).follow_up is None
    assert _intent(continuity=mode, follow_up="do this").follow_up == "do this"


def test_durable_json_enum_strings_do_not_bypass_guards():
    with pytest.raises(ValueError, match="expected_session_id"):
        _intent(admission="skip")
    with pytest.raises(ValueError, match="'unknown' is not a valid"):
        _intent(continuity="unknown")
    decoded = _intent(continuity="retain", admission="skip", origin="bot_delivery",
                      expected_session_id="s1")
    assert decoded.continuity is Continuity.RETAIN
    assert decoded.admission is Admission.SKIP
    assert decoded.origin is Origin.BOT_DELIVERY
    with pytest.raises(ValueError, match="new session"):
        NewSessionResult(outcome="completed", stage="receipt")


def test_success_requires_actual_receipt_and_successor():
    with pytest.raises(ValueError, match="new session"):
        NewSessionResult(outcome=Outcome.COMPLETED, stage=Stage.RECEIPT)
    with pytest.raises(ValueError, match="persisted receipt"):
        NewSessionResult(outcome=Outcome.COMPLETED, stage=Stage.ROTATION,
                         new_session_id="successor")
    assert NewSessionResult(outcome=Outcome.SKIPPED, stage=Stage.ADMISSION).new_session_id is None


def test_a_stored_reset_still_matches_after_a_field_is_retired():
    """A keyed retry compares what the reset asks for, not the stored shape."""
    stored = {**NewSessionLifecycle._encode(_intent()), "scheduler_parameters": {"idle_minutes_gt": 5}, "job_id": None}
    assert NewSessionLifecycle._decode(stored) == _intent()
    assert NewSessionLifecycle._same_intent(stored, _intent())
    assert not NewSessionLifecycle._same_intent(stored, _intent(continuity=Continuity.CLEAN))
    assert not NewSessionLifecycle._same_intent({**stored, "origin": "scheduler"}, _intent())
    assert not NewSessionLifecycle._same_intent(None, _intent())
