"""TASK-3261 stage 2b: which session a delivered card turn runs in."""
from __future__ import annotations

import pytest

from llm_bawt.service import task_session_route as route
from llm_bawt.service.task_session_route import Delivery, choose, is_card_event, requested_mode, usable

FRESH = "fresh-session"


@pytest.fixture
def card(monkeypatch):
    state = {"row": None, "fresh": 0, "last": "card"}

    def _card_session(conn, **_):
        return state["row"]

    def fresh_session(conn, **_):
        state["fresh"] += 1
        return FRESH

    def _last_worked(conn, **_):
        last = state["last"]
        if last == "card":
            return {"session_id": "card-session", "status": "archived", "origin": "task"}
        return last

    monkeypatch.setattr(route, "_card_session", _card_session)
    monkeypatch.setattr(route, "_last_worked", _last_worked)
    monkeypatch.setattr(route, "card_aliases", lambda conn, ref: [ref.upper()])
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
    from types import SimpleNamespace

    paths = {"opus@anthropic-oauth": "opus", "opus@anthropic-oauth-2": "opus"}
    config = SimpleNamespace(resolve_model=lambda ref, default=None: {"model_key": paths[ref]})
    for ref in paths:
        assert usable(_row(), model=route.model_key(config, ref), **ok)


def test_auto_routes_card_events_only(card):
    card["row"] = _row()
    assert _choose(Delivery("TASK-1", "OPS_RECEIPT", "bot", {})) == "card-session"
    assert _choose(Delivery("TASK-1", None, "bot", {})) is None
    assert _choose(Delivery(None, "OPS_RECEIPT", "bot", {})) is None
    assert card["fresh"] == 0


HANDOFF_TEXT = ('TASK-1 "Fix it" is assigned to you by coord, and it\'s yours now. '
                'Read it with tasks_get_context(task_id="TASK-1"), link this turn to it and start.')


def test_only_a_handoff_starts_a_fresh_card_session(card):
    card["row"] = None
    assert _choose(Delivery("TASK-1", None, "user", {"card_event": "handoff"})) == FRESH
    assert _choose(Delivery("TASK-1", None, "bot", {"_text": HANDOFF_TEXT})) == FRESH
    card["row"] = _row(resident=990)
    # Not a handoff: no usable card session keeps the current session.
    assert _choose(Delivery("TASK-1", "OPS_RECEIPT", "bot", {})) is None
    assert card["fresh"] == 2


def test_handoff_text_is_recognised_without_a_marker():
    assert route.is_handoff(Delivery("TASK-1", None, "bot", {"_text": HANDOFF_TEXT}))
    assert is_card_event(Delivery("TASK-1", None, "bot", {"_text": HANDOFF_TEXT}))
    assert not route.is_handoff(Delivery("TASK-1", None, "bot", {"_text": "TASK-1 is done"}))
    assert route.routes_to_card("TASK-1", None, {}, HANDOFF_TEXT)
    assert not route.routes_to_card("TASK-1", None, {}, "a note")


def test_card_events_stay_in_main_when_main_last_worked_the_card(card):
    card["row"] = _row()
    card["last"] = {"session_id": "main", "status": "active", "origin": None}
    # Named explicitly so the wake path marks the run card_session.
    assert _choose(Delivery("TASK-1", "OPS_RECEIPT", "bot", {})) == "main"
    assert _choose(Delivery("TASK-1", None, "bot", {"review_callback": {"r": 1}})) == "main"
    # An explicit session=task never borrows main: the card session, else fresh.
    assert _choose(Delivery("TASK-1", None, "bot", {"session": "task"})) == "card-session"
    card["row"] = None
    assert _choose(Delivery("TASK-1", None, "bot", {"session": "task"})) == FRESH
    card["row"] = _row()
    # A handoff still starts the card's own session.
    assert _choose(Delivery("TASK-1", None, "bot", {"_text": HANDOFF_TEXT})) == FRESH
    # An old main (after /new) is not resumed; the event runs in the current session.
    card["last"] = {"session_id": "old", "status": "archived", "origin": None}
    assert _choose(Delivery("TASK-1", "OPS_RECEIPT", "bot", {})) is None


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


def test_routes_to_card_matches_what_choose_routes():
    from llm_bawt.service.task_session_route import routes_to_card

    assert routes_to_card("TASK-1", None, {"card_event": "handoff"})
    assert routes_to_card("TASK-1", "OPS_RECEIPT", {})
    assert routes_to_card("TASK-1", None, {"session": "task"})
    assert routes_to_card("TASK-1", None, {"session": "fresh"})
    assert not routes_to_card("TASK-1", None, {})
    assert not routes_to_card("TASK-1", "OPS_RECEIPT", {"session": "current"})
    assert not routes_to_card(None, "OPS_RECEIPT", {"card_event": "handoff"})
    assert not routes_to_card("TASK-1", None, {"card_event": "handoff", "ordinary_chat": {}})


def test_model_key_is_the_catalog_key_on_both_paths():
    from types import SimpleNamespace

    from llm_bawt.service.task_session_route import model_key

    keys = {7: "gpt-5.6-sol", "gpt-5.6-sol@openai-oauth": "gpt-5.6-sol"}
    config = SimpleNamespace(resolve_model=lambda ref, default=None: {"model_key": keys[ref]}
                             if ref in keys else default)
    assert model_key(config, 7) == model_key(config, "gpt-5.6-sol@openai-oauth") == "gpt-5.6-sol"
    assert model_key(config, "unknown") is None
    assert model_key(None, 7) is None


def test_card_events_never_batch(monkeypatch):
    import json

    from llm_bawt import inter_bot_batch

    monkeypatch.setattr("llm_bawt.inter_bot_delivery_user.resolve_delivery_user",
                        lambda *a, **k: "u", raising=False)
    row = {"session_policy": "continue", "task_id": "TASK-1", "message_kind": None,
           "payload_json": json.dumps({"messages": [{"role": "user", "content": "hi"}]}),
           "metadata_json": json.dumps({"card_event": "handoff"})}
    assert inter_bot_batch.plain(row, user_id="u", config=None) is False
