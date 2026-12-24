"""TASK-3261: which session a delivered card turn runs in.

Default is the bot's current session; another session only while its cache
is warm, or when the sender asks (task/fresh).
"""
from __future__ import annotations

import pytest

from llm_bawt.delivery.session_choice import requested_mode, routes_to_card
from llm_bawt.service import task_session_route as route
from llm_bawt.service.task_session_route import Delivery, choose, resumable

FRESH = "fresh-session"


@pytest.fixture
def card(monkeypatch):
    state = {"last": None, "fresh": 0}

    def fresh_session(conn, **_):
        state["fresh"] += 1
        return FRESH

    monkeypatch.setattr(route, "_last_worked", lambda conn, **_: state["last"])
    monkeypatch.setattr(route, "card_aliases", lambda conn, ref: [ref.upper()])
    monkeypatch.setattr(route, "fresh_session", fresh_session)
    return state


def _choose(delivery, **kw):
    return choose(None, delivery, bot_id="b", user_id="u", threshold=1000, percent=80, **kw)


def _last(**kw):
    return {"session_id": "other", "status": "archived", "model": "opus", "warm": False,
            "resident": 100, "after_new": False, **kw}


HANDOFF = Delivery("TASK-1", None, "bot", {"card_event": "handoff"})
RECEIPT = Delivery("TASK-1", "OPS_RECEIPT", "bot", {})


def test_mode_defaults_to_auto_and_rejects_unknown():
    assert requested_mode(None) == "auto"
    assert requested_mode({"session": "TASK"}) == "task"
    assert requested_mode({"session": "elsewhere"}) == "auto"


def test_auto_stays_in_the_current_session_by_default(card):
    # Never worked, or last worked in a cold session: current, no new session.
    for last in (None, _last()):
        card["last"] = last
        assert _choose(HANDOFF) is None
        assert _choose(RECEIPT) is None
        assert _choose(Delivery("TASK-1", None, "bot", {})) is None
    assert card["fresh"] == 0


def test_auto_resumes_only_a_warm_session(card):
    card["last"] = _last(warm=True)
    assert _choose(HANDOFF) == "other"
    assert _choose(RECEIPT) == "other"
    # Already the active one: nothing to switch.
    card["last"] = _last(warm=True, status="active")
    assert _choose(RECEIPT) is None
    # Not back into a session a /new left, too big, or another model.
    for last in (_last(warm=True, after_new=True), _last(warm=True, resident=900)):
        card["last"] = last
        assert _choose(RECEIPT) is None
    card["last"] = _last(warm=True)
    assert _choose(RECEIPT, model="sonnet") is None
    assert card["fresh"] == 0


def test_task_resumes_the_last_session_even_when_cold(card):
    card["last"] = _last(after_new=True)
    assert _choose(Delivery("TASK-1", None, "bot", {"session": "task"})) == "other"
    # Nothing usable: current, never a new session.
    for last in (None, _last(resident=990), _last(status="active")):
        card["last"] = last
        assert _choose(Delivery("TASK-1", None, "bot", {"session": "task"})) is None
    assert card["fresh"] == 0


def test_fresh_and_current_modes(card):
    card["last"] = _last(warm=True)
    assert _choose(Delivery("TASK-1", "OPS_RECEIPT", "bot", {"session": "current"})) is None
    assert _choose(Delivery("TASK-1", None, "bot", {"session": "fresh"})) == FRESH
    assert _choose(Delivery(None, None, "bot", {"session": "fresh"})) is None


def test_resumable():
    ok = dict(threshold=1000, percent=80)
    assert resumable(_last(), **ok)
    assert not resumable(_last(status="deleted"), **ok)
    assert not resumable(_last(resident=900), **ok)
    assert not resumable(None, **ok)
    assert not resumable(_last(), model="sonnet", **ok)
    from types import SimpleNamespace

    paths = {"opus@anthropic-oauth": "opus", "opus@anthropic-oauth-2": "opus"}
    config = SimpleNamespace(resolve_model=lambda ref, default=None: {"model_key": paths[ref]})
    for ref in paths:
        assert resumable(_last(), model=route.model_key(config, ref), **ok)


def test_a_pinned_session_always_wins():
    assert route.route_delivery(object(), delivery_id="d", bot_id="b", user_id="u",
                                threshold=1000, percent=80, pinned="chosen") is None


def test_bots_send_message_publishes_session():
    from llm_bawt.mcp_server.catalog import PUBLISHED_FIELDS

    assert "session" in PUBLISHED_FIELDS["bots_send_message"]


def test_only_task_and_fresh_ask_for_their_own_turn():
    assert routes_to_card("TASK-1", None, {"session": "task"})
    assert routes_to_card("TASK-1", None, {"session": "fresh"})
    # Auto (handoffs and receipts included) batches and resets like any delivery.
    assert not routes_to_card("TASK-1", None, {"card_event": "handoff"})
    assert not routes_to_card("TASK-1", "OPS_RECEIPT", {})
    assert not routes_to_card("TASK-1", None, {"session": "current"})
    assert not routes_to_card(None, None, {"session": "task"})
    assert not routes_to_card("TASK-1", None, {"session": "task", "ordinary_chat": {}})


def test_model_key_is_the_catalog_key_on_both_paths():
    from types import SimpleNamespace

    keys = {7: "gpt-5.6-sol", "gpt-5.6-sol@openai-oauth": "gpt-5.6-sol"}
    config = SimpleNamespace(resolve_model=lambda ref, default=None: {"model_key": keys[ref]}
                             if ref in keys else default)
    assert route.model_key(config, 7) == route.model_key(config, "gpt-5.6-sol@openai-oauth") == "gpt-5.6-sol"
    assert route.model_key(config, "unknown") is None
    assert route.model_key(None, 7) is None


def test_task_sends_never_batch(monkeypatch):
    import json

    from llm_bawt.delivery import batch as inter_bot_batch

    monkeypatch.setattr("llm_bawt.delivery.user.resolve_delivery_user",
                        lambda *a, **k: "u", raising=False)
    row = {"session_policy": "continue", "task_id": "TASK-1", "message_kind": None,
           "payload_json": json.dumps({"messages": [{"role": "user", "content": "hi"}]}),
           "metadata_json": json.dumps({"session": "task"})}
    assert inter_bot_batch.plain(row, user_id="u", config=None) is False


class _Backend:
    def __init__(self, status):
        self.status, self.switched = status, []

    def get_session(self, sid):
        return {"id": sid, "status": self.status}

    def activate_session(self, sid, bot_id=None, user_id=None):
        self.switched.append((sid, bot_id, user_id))
        return True


def test_a_routed_session_becomes_the_active_one():
    archived = _Backend("archived")
    assert route.activate(archived, session_id="s", bot_id="b", user_id="u")
    assert archived.switched == [("s", "b", "u")]
    active = _Backend("active")
    assert not route.activate(active, session_id="s", bot_id="b", user_id="u")
    assert active.switched == []
    assert not route.activate(None, session_id="s", bot_id="b", user_id="u")
