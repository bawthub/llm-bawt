"""TASK-1074: upstream_status relay contract + in-memory live phase."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from llm_bawt.agent_backends.upstream_status import (
    LiveTurnPhases,
    upstream_status_queue_item,
    upstream_status_sse_payload,
)


def _event(status: dict, **kw) -> SimpleNamespace:
    return SimpleNamespace(
        raw={"upstream_status": status},
        text=kw.get("text", "Thinking"),
        provider=kw.get("provider", "zai"),
        trigger_message_id=kw.get("trigger_message_id", "msg_1"),
    )


def test_phase_fields_survive_both_relay_hops():
    status = {
        "phase": "reasoning", "state": "reasoning", "since": 1000.0,
        "model": "glm-5", "context_tokens": 4200, "compaction_outcome": "success",
    }
    item = upstream_status_queue_item(_event(status))
    payload = upstream_status_sse_payload(
        item, turn_id="turn_1", trigger_message_id=None, bot_id="caid", user_id="operator",
    )

    assert payload["_type"] == "upstream_status"
    assert payload["turn_id"] == "turn_1"
    assert payload["trigger_message_id"] == "msg_1"
    assert payload["text"] == "Thinking"
    for field, value in status.items():
        assert payload[field] == value
    assert payload["provider"] == "zai"  # falls back to the event's provider


def test_legacy_proxy_fields_still_relay():
    item = upstream_status_queue_item(_event({
        "state": "reconnecting", "attempt": 1, "fallback_transport": "sse",
        "provider": "openai_chatgpt",
    }))
    assert item["state"] == "reconnecting"
    assert item["fallback_transport"] == "sse"
    assert item["provider"] == "openai_chatgpt"
    assert item["phase"] is None


def _status(turn_id: str, phase: str, **kw) -> dict:
    return {
        "_type": "upstream_status", "turn_id": turn_id, "phase": phase,
        "since": kw.get("since", 1.0), "text": kw.get("text", phase),
        "model": "glm-5", "context_tokens": 10, "attempt": 3,
    }


def test_live_phase_keeps_latest_and_clears_on_turn_complete():
    phases = LiveTurnPhases()
    phases.observe(_status("t1", "waiting_model"))
    phases.observe(_status("t1", "reasoning", since=5.0, text="Thinking"))

    assert phases.get("t1") == {
        "phase": "reasoning", "since": 5.0, "text": "Thinking",
        "model": "glm-5", "context_tokens": 10, "self_hosted": None,
    }
    phases.observe({"_type": "turn_complete", "turn_id": "t1"})
    assert phases.get("t1") is None


def test_a_mid_turn_joiner_gets_the_turns_compactions():
    phases = LiveTurnPhases()
    marks = [{"started_at": 1.0, "ended_at": 2.0, "outcome": "success", "text_offset": 0}]
    phases.observe({**_status("t1", "streaming"), "compactions": marks})
    assert phases.get("t1")["compactions"] == marks


def test_live_phase_ignores_phaseless_and_unrelated_events():
    phases = LiveTurnPhases()
    phases.observe({"_type": "upstream_status", "turn_id": "t1", "state": "reconnecting"})
    phases.observe({"_type": "text_delta", "turn_id": "t1", "delta": "x"})
    phases.observe(_status("", "reasoning"))
    assert phases.get("t1") is None


def test_a_turn_list_names_the_sender_before_the_message_is_saved():
    from llm_bawt.service.routes.turn_logs import _trigger_authors

    author = {"entity_type": "user", "entity_id": "pat", "display_name": "Pat", "status": "canonical"}
    phases = LiveTurnPhases()
    phases.observe({"_type": "turn_start", "turn_id": "t1", "author": author})
    phases.observe({"_type": "turn_start", "turn_id": "t2"})
    phases.observe(_status("t1", "reasoning"))
    turns = [SimpleNamespace(id=t, bot_id="b", trigger_message_id=f"m-{t}", ended_at=None) for t in ("t1", "t2")]

    # The messages lookup being unavailable must not lose the live author.
    assert _trigger_authors(SimpleNamespace(engine=None), turns, phases) == {"t1": author}
    phases.observe({"_type": "turn_complete", "turn_id": "t1"})
    assert phases.author("t1") is None


def test_a_saved_sender_carries_the_same_card_as_history(monkeypatch):
    from contextlib import nullcontext

    from llm_bawt.service.routes import turn_logs

    card = {"entity_type": "user", "entity_id": "pat", "display_name": "Pat", "status": "canonical"}
    monkeypatch.setattr(turn_logs, "trigger_authors", lambda _conn, pairs: {
        pair: {"entity_type": "user", "entity_id": "pat"} for pair in pairs if pair[1] == "m1"})
    monkeypatch.setattr(turn_logs.EntityPresentationResolver, "resolve_many_safe",
                        lambda _self, refs: {(r.entity_type, r.entity_id): card for r in refs})
    turns = [SimpleNamespace(id=f"t{n}", bot_id="b", trigger_message_id=f"m{n}", ended_at=None) for n in (1, 2)]
    store = SimpleNamespace(engine=SimpleNamespace(connect=nullcontext))
    assert turn_logs._trigger_authors(store, turns) == {"t1": card}


def test_live_phase_expires_after_ttl():
    now = [100.0]
    phases = LiveTurnPhases(ttl=10, clock=lambda: now[0])
    phases.observe(_status("t1", "stalled"))
    now[0] = 109.0
    assert phases.get("t1")["phase"] == "stalled"
    now[0] = 111.0
    assert phases.get("t1") is None


def _steer(message_id: str, state: str, **kw) -> dict:
    return {"_type": "steer_lifecycle", "turn_id": "t1", "message_id": message_id, "state": state, **kw}


def test_a_page_opened_mid_turn_gets_the_users_unread_messages():
    """TASK-5042: a reload keeps a waiting message's Edit, Cancel and Interrupt."""
    phases = LiveTurnPhases()
    mine = {"user_authored": True, "can_escalate": True, "can_cancel": True, "origin": "user"}
    phases.observe(_steer("m1", "queued", **mine))
    phases.observe(_steer("m2", "queued", **mine))
    phases.observe(_steer("bot-msg", "queued", origin="bot"))
    assert phases.waiting_steers("t1") == [
        {"message_id": m, "origin": "user", "can_escalate": True, "can_cancel": True} for m in ("m1", "m2")]
    phases.observe(_steer("m1", "started"))
    phases.observe(_steer("bot-msg", "started"))
    assert [s["message_id"] for s in phases.waiting_steers("t1")] == ["m2"]
    phases.observe({"_type": "turn_complete", "turn_id": "t1"})
    assert phases.waiting_steers("t1") == []


def test_latest_activity_says_when_a_finished_answer_waits_on_a_command(monkeypatch):
    """TASK-5104: a client can show the answer before the command ends."""
    from unittest.mock import AsyncMock

    from llm_bawt.service.routes import turn_logs

    phases = LiveTurnPhases()
    phases.observe({
        "_type": "upstream_status", "turn_id": "turn_1", "phase": "waiting_background",
        "since": 1000.0, "text": "Waiting on npm run dev",
    })
    snap = {"turn_id": "turn_1", "streaming": True, "full_text": "It is up."}
    service = SimpleNamespace(
        _live_turn_phases=phases,
        _redis_subscriber=SimpleNamespace(latest_activity=AsyncMock(side_effect=lambda *_: dict(snap))),
    )
    monkeypatch.setattr(turn_logs, "get_service", lambda: service)

    def latest():
        return asyncio.run(turn_logs.bot_latest_activity("caid", user_id="operator"))

    assert latest()["live_phase"]["phase"] == "waiting_background"
    assert latest()["live_phase"]["text"] == "Waiting on npm run dev"
    snap["streaming"] = False
    assert latest()["live_phase"] is None
