"""Who asked: only the user's own message in a turn lets a bot ring them (TASK-4242)."""

from __future__ import annotations

import pytest
from sqlalchemy import text

from llm_bawt.delivery.user_request import user_request_id
from tests.sqlite_support import fast_sqlite_engine

TURN = "turn-delivery-" + "a" * 32
DIRECT = "turn-" + "b" * 32
AFTER_APPROVAL = ["turn-approval-cont-" + letter * 32 for letter in "cd"]


@pytest.fixture
def engine(tmp_path):
    engine = fast_sqlite_engine(tmp_path / "asked.db")
    with engine.begin() as conn:
        conn.execute(text("""CREATE TABLE inter_bot_deliveries (id TEXT, turn_id TEXT, target_turn_id TEXT,
            delivery_mode TEXT, status TEXT, author_entity_type TEXT, author_entity_id TEXT, created_at TEXT)"""))
        conn.execute(text("CREATE TABLE prompt_occurrences (delivery_id TEXT)"))
        conn.execute(text("CREATE TABLE turn_logs (id TEXT, bot_id TEXT, trigger_message_id TEXT, parent_turn_id TEXT)"))
        conn.execute(text("CREATE TABLE messages (bot_id TEXT, id TEXT, role TEXT, author_entity_type TEXT, author_entity_id TEXT)"))
        for turn, parent in zip(AFTER_APPROVAL, [TURN, AFTER_APPROVAL[0]]):
            conn.execute(text("INSERT INTO turn_logs VALUES (:t, 'helper', NULL, :p)"), {"t": turn, "p": parent})
    yield engine
    engine.dispose()


def deliver(engine, name, kind="user", who="sam", *, turn=TURN, target=TURN, mode="turn", status="PROCESSING", at="1"):
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO inter_bot_deliveries VALUES (:n, :turn, :target, :mode, :status, :kind, :who, :at)"),
                     {"n": name, "turn": turn, "target": target, "mode": mode, "status": status, "kind": kind,
                      "who": who, "at": at})


def direct(engine, kind="user", who="sam"):
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO turn_logs VALUES (:t, 'Night-Helper', 'm1', NULL)"), {"t": DIRECT})
        conn.execute(text("INSERT INTO messages VALUES ('nighthelper', 'm1', 'user', :kind, :who)"), {"kind": kind, "who": who})


def test_a_turn_the_user_started_is_theirs_and_stays_so_after_approvals(engine):
    deliver(engine, "d1", who="Sam")
    for turn in (TURN, *AFTER_APPROVAL):
        assert user_request_id(engine, turn, "sam") == "d1"
    assert user_request_id(engine, TURN, "alex") is None


@pytest.mark.parametrize("kind,who", [("bot", "sam"), ("system", "sam"), ("user", "alex")])
def test_a_turn_someone_else_started_is_not(engine, kind, who):
    deliver(engine, "d1", kind, who)
    direct(engine, kind, who)
    assert [user_request_id(engine, turn, "sam") for turn in (TURN, *AFTER_APPROVAL, DIRECT, "turn-none")] == [None] * 5


def test_a_message_the_user_added_to_a_bots_turn_counts_and_the_latest_wins(engine):
    deliver(engine, "from-a-bot", "bot", "other")
    assert user_request_id(engine, TURN, "sam") is None
    deliver(engine, "refused", turn="t2", mode="steer_rejected", at="2")
    deliver(engine, "cancelled", turn="t3", mode="steer", status="CANCELLED", at="3")
    assert user_request_id(engine, TURN, "sam") is None
    deliver(engine, "call-me", turn="t4", mode="steer", at="4")
    deliver(engine, "call-me-again", turn="t5", mode="steer", at="5")
    assert user_request_id(engine, TURN, "sam") == "call-me-again"


def test_a_schedule_the_user_made_by_hand_is_not_them_asking_now(engine):
    deliver(engine, "d1")
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO prompt_occurrences VALUES ('d1')"))
        conn.execute(text("INSERT INTO turn_logs VALUES (:t, 'helper', 'm1', NULL)"), {"t": TURN})
        conn.execute(text("INSERT INTO messages VALUES ('helper', 'm1', 'user', 'user', 'sam')"))
    assert user_request_id(engine, TURN, "sam") is None


def test_a_turn_run_straight_from_the_users_request_is_theirs(engine):
    # The turn has the bot's own name, its messages the storage form of it.
    direct(engine)
    assert user_request_id(engine, DIRECT, "sam") == "m1"
