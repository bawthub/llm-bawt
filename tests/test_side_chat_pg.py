"""TASK-3887: a bot's one side chat runs beside main and never touches it."""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from llm_bawt.service import side_chat
from llm_bawt.service.session_lifecycle.admission import accept_session_binding
from llm_bawt.service.turn_admission import (
    MAIN_LANE, SIDE_LANE, AdmissionFenceLost, TargetBusy, classify_target,
)
from llm_bawt.service.turn_logs import TurnLogStore

pytest_plugins = ["tests.session_lifecycle_pg_fixtures"]
pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def turns(rig):
    return TurnLogStore(rig.config)


def start(turns, rig, lane=MAIN_LANE):
    turn_id = f"turn-{uuid.uuid4().hex}"
    extensions = {"admission": "idle_only"}
    if lane == SIDE_LANE:
        extensions["lane"] = SIDE_LANE
    turns.save_turn(
        turn_id=turn_id, request_id=None, path="/test", stream=True, model="m",
        bot_id=rig.bot, user_id=rig.user, status="streaming", latency_ms=None,
        user_prompt="hi", request_payload=extensions, response_text="", tool_calls=[],
    )
    return turn_id


def test_open_is_idempotent_and_leaves_main_active(rig):
    side, created = side_chat.open_side(rig.engine, rig.bot, rig.user)
    again, created_again = side_chat.open_side(rig.engine, rig.bot, rig.user)
    assert (created, created_again) == (True, False)
    assert again["session_id"] == side["session_id"]
    assert side["parent_session_id"] == rig.session_id
    assert side["status"] == "open" and not side["running"]
    with rig.engine.connect() as conn:
        active = conn.execute(text(
            "SELECT id FROM sessions WHERE bot_id=:b AND status='active'"), {"b": rig.bot}).scalars().all()
    assert active == [rig.session_id]


def test_lanes_are_busy_independently(rig, turns):
    main = start(turns, rig)
    side = start(turns, rig, SIDE_LANE)
    for lane in (MAIN_LANE, SIDE_LANE):
        with pytest.raises(TargetBusy):
            start(turns, rig, lane)
    with rig.engine.connect() as conn:
        assert classify_target(conn, rig.bot, exclude_turn_id=main).idle
        assert classify_target(conn, rig.bot, exclude_turn_id=side, lane=SIDE_LANE).idle
        assert not classify_target(conn, rig.bot, exclude_turn_id=side).idle


def test_reap_closes_nothing_in_the_other_lane(rig, turns):
    main = start(turns, rig)
    side = start(turns, rig, SIDE_LANE)
    for turn in (side, main):
        turns.reap_other_open_turns(bot_id=rig.bot, current_turn_id=turn)
    with rig.engine.connect() as conn:
        open_ids = conn.execute(text(
            "SELECT id FROM turn_logs WHERE bot_id=:b AND ended_at IS NULL"), {"b": rig.bot}).scalars().all()
    assert set(open_ids) == {main, side}


def test_running_side_refuses_end_then_ends_and_reopens_fresh(rig, turns):
    side, _ = side_chat.open_side(rig.engine, rig.bot, rig.user)
    turn = start(turns, rig, SIDE_LANE)
    assert side_chat.get_side(rig.engine, rig.bot, rig.user)["running"]
    with pytest.raises(side_chat.SideChatRefused, match="side_running"):
        side_chat.end_side(rig.engine, rig.bot, rig.user)
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET status='ok', ended_at=now() WHERE id=:id"), {"id": turn})
    ended = side_chat.end_side(rig.engine, rig.bot, rig.user)
    assert ended["status"] == "ended" and ended["ended_at"]
    assert side_chat.get_side(rig.engine, rig.bot, rig.user) is None
    assert [row["session_id"] for row in side_chat.recent_sides(
        rig.engine, rig.bot, rig.user)] == [side["session_id"]]
    assert side_chat.read_side_state(rig.engine, side["session_id"]) == "ended"
    assert side_chat.read_side_state(rig.engine, rig.session_id) is None
    fresh, created = side_chat.open_side(rig.engine, rig.bot, rig.user)
    assert created and fresh["session_id"] != side["session_id"]


def test_binding_keeps_lane_and_session_together(rig, turns):
    side, _ = side_chat.open_side(rig.engine, rig.bot, rig.user)
    sid = side["session_id"]
    main_turn, side_turn = start(turns, rig), start(turns, rig, SIDE_LANE)

    def bind(turn, session):
        return accept_session_binding(
            rig.engine, turn_id=turn, bot_id=rig.bot, user_id=rig.user, session_id=session)

    # The side turn is newer, and must not supersede main's.
    bind(main_turn, rig.session_id)
    bind(side_turn, sid)
    for turn, session in ((main_turn, sid), (side_turn, rig.session_id)):
        with pytest.raises(AdmissionFenceLost, match="lane"):
            bind(turn, session)
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT last_session_id FROM bot_profiles WHERE slug=:b"),
                            {"b": rig.bot}).scalar_one() == rig.session_id


def test_requests_pinned_to_a_side_chat(rig):
    side, _ = side_chat.open_side(rig.engine, rig.bot, rig.user)

    def ask(prompt="hi", claimed=False, session=side["session_id"]):
        request = SimpleNamespace(session_id=session)
        return side_chat.request_side(
            rig.engine, request, claimed=claimed, user_prompt=prompt), request.session_id

    assert ask() == (True, side["session_id"])
    assert ask(claimed=True) == (False, None)
    assert ask(session=rig.session_id) == (False, rig.session_id)
    with pytest.raises(side_chat.SideChatRefused, match="side_new_unsupported"):
        ask("/new")
    side_chat.end_side(rig.engine, rig.bot, rig.user)
    with pytest.raises(side_chat.SideChatRefused, match="side_ended"):
        ask()


def test_side_adopts_mains_prompt_pin_once(rig):
    pin = {"text": "main prompt"}
    with rig.engine.begin() as conn:
        side_chat._merge(conn, rig.session_id, {"system_prompt_pin": pin})
    side, _ = side_chat.open_side(rig.engine, rig.bot, rig.user)
    side_chat.adopt_parent_pin(rig.engine, side["session_id"])
    with rig.engine.connect() as conn:
        meta = conn.execute(text("SELECT session_metadata FROM sessions WHERE id=:id"),
                            {"id": side["session_id"]}).scalar_one()
    meta = json.loads(meta) if isinstance(meta, str) else meta
    assert meta["system_prompt_pin"] == pin and meta["side_of"] == rig.session_id


def test_fork_binding_then_own_session():
    parent = {"session_metadata": {"agent_session_keys": {"claude_code": "main-sdk"}}}
    first = {"thread_session_id": "s"}
    side_chat.fork_binding(first, "claude-code", parent, None)
    later = {"thread_session_id": "s", "thread_resume_id": "side-sdk"}
    side_chat.fork_binding(later, "claude-code", parent, None)
    assert (first["thread_resume_id"], first["fork_session"]) == ("main-sdk", True)
    assert later["thread_resume_id"] == "side-sdk" and "fork_session" not in later
    assert first["lane"] == later["lane"] == SIDE_LANE
    codex = {"thread_session_id": "s"}
    side_chat.fork_binding(codex, "codex", parent, None)
    assert "thread_resume_id" not in codex
    assert side_chat.with_side_notice("n", later, None) == "n"
    assert side_chat.with_side_notice(None, {"lane": MAIN_LANE}, None) is None
    for bound in (first, codex):
        noted = side_chat.with_side_notice("n", bound, None)
        assert noted.endswith("\n\nn") and len(noted) > 10


def test_seed_folds_the_side_chat_into_one_labelled_block():
    def row(role, content, session):
        return SimpleNamespace(role=role, content=content, session_id=session), content

    rows = [row("user", "m1", "main"), row("user", "s1", "side"), row("assistant", "m2", "main"),
            row("assistant", "s2", "side"), row("user", "m3", "main")]
    folded = side_chat.side_blocks(rows, {"side"})
    texts = [content for _, content in folded]
    assert [texts[0], texts[1], texts[3]] == ["m1", "m2", "m3"] and len(texts) == 4
    assert "User: s1\n\nYou: s2" in texts[2] and texts[2].startswith("[Side chat")
    assert side_chat.side_blocks(rows, set()) is rows
