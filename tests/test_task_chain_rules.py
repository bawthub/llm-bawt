"""TASK-2700: which open cards lack a next event (the pure half of the chain check)."""
from __future__ import annotations

from llm_bawt.task_chain.rules import Evidence, card_refs, is_checked, missing, next_event, running


def _card(**over):
    card = {"id": "cuid-card", "shortId": "TASK-41", "status": "IN_PROGRESS",
            "agentBotId": "Sample-Bot", "archivedAt": None, "waitingOn": None, "waitingReason": None}
    card.update(over)
    return card


def test_only_owned_open_in_progress_or_waiting_cards_are_checked():
    assert is_checked(_card())
    assert is_checked(_card(status="WAITING"))
    for over in ({"status": "REVIEW"}, {"status": "QUEUED"}, {"status": "BLOCKED"},
                 {"agentBotId": None}, {"agentBotId": "  "}, {"archivedAt": "2026-01-01T00:00:00Z"}):
        assert not is_checked(_card(**over)), over


def test_a_card_is_found_by_its_short_id_or_its_cuid():
    assert card_refs(_card()) == ["TASK-41", "cuid-card"]
    evidence = Evidence()
    evidence.add_card("cuid-card", "a wake-up for sample-bot")
    assert next_event(_card(), evidence) == "a wake-up for sample-bot"
    evidence = Evidence()
    evidence.add_card("task-41", "a delivery to sample-bot is queued or running")
    assert next_event(_card(), evidence) == "a delivery to sample-bot is queued or running"


def test_an_in_progress_card_with_nothing_scheduled_has_no_next_event():
    assert next_event(_card(), Evidence()) is None
    assert "IN_PROGRESS" in missing(_card())


def test_tracked_waits_chain_by_themselves_and_named_waits_need_a_reason():
    for kind in ("RELEASE", "restart"):
        assert next_event(_card(status="WAITING", waitingOn=kind), Evidence())
    for kind in ("DECISION", "EXTERNAL"):
        assert next_event(_card(status="WAITING", waitingOn=kind, waitingReason="   "), Evidence()) is None
        assert next_event(_card(status="WAITING", waitingOn=kind, waitingReason="the vendor replies"),
                          Evidence()) == f"waiting on {kind.lower()}: the vendor replies"
    assert next_event(_card(status="WAITING", waitingOn=None), Evidence()) is None
    assert "reason" in missing(_card(status="WAITING", waitingOn="DECISION"))


def test_a_running_turn_is_not_a_next_event_but_defers_the_judgement():
    evidence = Evidence()
    evidence.add_running("TASK-41", "sample-bot has a turn running on it")
    assert next_event(_card(), evidence) is None
    assert running(_card(), evidence)
    assert not running(_card(shortId="TASK-42", id="other"), evidence)


def test_busy_bots_are_keyed_lowercase():
    evidence = Evidence()
    evidence.add_busy("Sample-Bot ", "a turn is running")
    evidence.add_busy(None, "ignored")
    assert evidence.busy_bots == {"sample-bot": "a turn is running"}
