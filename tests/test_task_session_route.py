"""TASK-3261 stage 2b: which session a delivered card turn runs in."""
from __future__ import annotations

import pytest

from llm_bawt.service import task_session_route as route
from llm_bawt.service.task_session_route import Delivery, choose, is_card_event, requested_mode, usable

FRESH = "fresh-session"


@pytest.fixture
def card(monkeypatch):
    state = {"row": None, "fresh": 0}

    def _card_session(conn, **_):
        return state["row"]

    def fresh_session(conn, **_):
        state["fresh"] += 1
        return FRESH

    monkeypatch.setattr(route, "_card_session", _card_session)
    monkeypatch.setattr(route, "fresh_session", fresh_session)
    return state


def _choose(delivery):
    return choose(None, delivery, bot_id="b", user_id="u", threshold=1000, percent=80)


def _row(**kw):
    return {"session_id": "card-session", "resident": 100, "status": "archived", "origin": "task",
            "recent": True, "started_at": 2, "main_started": 1, "model": "opus", **kw}


def test_mode_defaults_to_auto_and_rejects_unknown():
    assert requested_mode(None) == "auto"
    assert requested_mode({"session": "TASK"}) == "task"
    assert requested_mode({"session": "elsewhere"}) == "auto"


def test_card_events():
    assert is_card_event(Delivery("TASK-1", "OPS_RECEIPT", "bot", {}))
    assert is_card_event(Delivery("TASK-1", None, "user", {"card_event": "handoff"}))
    assert is_card_event(Delivery("TASK-1", None, "bot", {"review_callback": {"review_id": "r"}}))
    assert is_card_event(Delivery("TASK-1", None, "bot", {"prompt_schedule": {"schedule_id": "s"}}))
    assert not is_card_event(Delivery("TASK-1", None, "bot", {}))


def test_usable_only_a_live_card_session_under_the_limit():
    ok = dict(threshold=1000, percent=80)
    assert usable(_row(), **ok)
    assert usable(_row(status="active"), **ok)
    # The bot's main session is never a card session.
    assert not usable(_row(origin=""), **ok)
    assert not usable(_row(status="deleted"), **ok)
    assert not usable(_row(resident=900), **ok)
    assert not usable(_row(recent=False), **ok)
    assert not usable(None, **ok)


def test_new_or_model_change_retires_the_card_session():
    ok = dict(threshold=1000, percent=80)
    # /new: the main session started after the card session.
    assert not usable(_row(main_started=3), **ok)
    # A model change; the access path alone is no change.
    assert not usable(_row(), model="sonnet", **ok)
    assert usable(_row(), model="opus@anthropic-oauth", **ok)


def test_auto_routes_card_events_only(card):
    card["row"] = _row()
    assert _choose(Delivery("TASK-1", "OPS_RECEIPT", "bot", {})) == "card-session"
    assert _choose(Delivery("TASK-1", None, "bot", {})) is None
    assert _choose(Delivery(None, "OPS_RECEIPT", "bot", {})) is None
    assert card["fresh"] == 0


def test_a_card_event_with_no_usable_card_session_starts_one(card):
    card["row"] = None
    assert _choose(Delivery("TASK-1", None, "user", {"card_event": "handoff"})) == FRESH
    card["row"] = _row(resident=990)
    assert _choose(Delivery("TASK-1", "OPS_RECEIPT", "bot", {})) == FRESH
    assert card["fresh"] == 2


def test_task_mode_starts_fresh_when_stale_or_big(card):
    card["row"] = None
    assert _choose(Delivery("TASK-1", None, "bot", {"session": "task"})) == FRESH
    card["row"] = _row()
    assert _choose(Delivery("TASK-1", None, "bot", {"session": "task"})) == "card-session"


def test_fresh_and_current_modes(card):
    card["row"] = _row()
    assert _choose(Delivery("TASK-1", "OPS_RECEIPT", "bot", {"session": "current"})) is None
    assert _choose(Delivery("TASK-1", None, "bot", {"session": "fresh"})) == FRESH


def test_a_pinned_session_always_wins():
    from llm_bawt.service.task_session_route import route_delivery

    assert route_delivery(object(), delivery_id="d", bot_id="b", user_id="u",
                          threshold=1000, percent=80, pinned="chosen") is None


def test_bots_send_message_publishes_session():
    from llm_bawt.mcp_server.catalog import PUBLISHED_FIELDS

    assert "session" in PUBLISHED_FIELDS["bots_send_message"]
