"""TASK-4904: main learns what an ended side chat said, once, without a fresh start."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from llm_bawt.models.message import Message
from llm_bawt.service import side_chat
from llm_bawt.service.session_lifecycle import side_chat_carry
from llm_bawt.service.turn_logs import TurnLogStore
from llm_bawt.utils.bot_partition import sanitize_table_name

pytest_plugins = ["tests.session_lifecycle_pg_fixtures"]
pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


class Chat:
    """One bot with a main conversation and a side chat, both on real tables."""

    def __init__(self, rig):
        self.rig, self.engine = rig, rig.engine
        self.clock = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=30)
        self.settings = {"history_tokens": 12000, "seed_message_max_chars": 3000}
        self.service = SimpleNamespace(
            _turn_log_store=TurnLogStore(rig.config), config=rig.config,
            dispatcher=SimpleNamespace(store=SimpleNamespace(get=lambda _id: None)))
        self.llm = SimpleNamespace(user_id=rig.user, config_resolver=SimpleNamespace(
            resolve_scalar=lambda key: SimpleNamespace(value=self.settings[key])))
        self.side = side_chat.open_side(self.engine, rig.bot, rig.user)[0]["session_id"]

    def say(self, role, content, *, author=None):
        self.clock += timedelta(seconds=1)
        message_id = str(uuid.uuid4())
        with self.engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO messages (bot_id, id, role, content, timestamp, created_at, session_id,
                                      author_entity_type, author_entity_id)
                VALUES (:bot, :id, :role, :content, :ts, :at, :sid, :kind, :author)
            """), {"bot": sanitize_table_name(self.rig.bot), "id": message_id, "role": role, "content": content,
                   "ts": self.clock.replace(tzinfo=timezone.utc).timestamp(), "at": self.clock,
                   "sid": self.side, "kind": "system" if author else None, "author": author})
        return message_id

    def turn(self, status="streaming", *, reply="", trigger=None):
        turn_id = f"turn-{uuid.uuid4().hex}"
        with self.engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status,
                                       user_prompt, response_text, trigger_message_id)
                VALUES (:id, now(), '/test', true, :bot, :user, :status, 'hi', :reply, :trigger)
            """), {"id": turn_id, "bot": self.rig.bot, "user": self.rig.user, "status": status,
                   "reply": reply, "trigger": trigger})
        return turn_id

    def finish(self, turn_id, status="ok", reply=""):
        with self.engine.begin() as conn:
            conn.execute(text("UPDATE turn_logs SET status=:s, response_text=:r, ended_at=now() WHERE id=:id"),
                         {"s": status, "r": reply, "id": turn_id})

    def end(self):
        return side_chat.end_side(self.engine, self.rig.bot, self.rig.user)

    def main(self, *, prompt="and now?", session=None, turn_id=None, status="ok", reply="done", **binding):
        """What the model is sent for one main turn, which then ends with ``status``."""
        turn_id = turn_id or self.turn()
        ctx = SimpleNamespace(
            svc=self.service, bot_id=self.rig.bot, user_id=self.rig.user, turn_log_id=turn_id,
            user_prompt=prompt, request=SimpleNamespace(inter_bot_delivery_id=None),
            thread_binding={"thread_session_id": session or self.rig.session_id, **binding})
        original = Message(role="user", content=prompt)
        sent = side_chat_carry.apply_ended_sides(ctx, self.llm, [original])
        assert original.content == prompt  # what history saves and the chat shows
        self.finish(turn_id, status, reply)
        return sent[-1].content

    def into(self, turn_id, *, session=None, message=None):
        """``(message id, what a message sent into the running turn also carries)``."""
        message = message or str(uuid.uuid4())
        return message, side_chat_carry.carry_into_running_turn(
            self.service, bot_id=self.rig.bot, user_id=self.rig.user, turn_id=turn_id,
            session_id=session or self.rig.session_id, message_id=message)

    def settle(self, message, *, started):
        side_chat_carry.settle_running_message(
            self.engine, bot_id=self.rig.bot, user_id=self.rig.user, message_id=message, started=started)

    def fresh_start(self, *seeded, clean=False):
        side_chat_carry.started_fresh(self.service, self.llm, self.rig.bot, {},
                                      None if clean else [{"source_id": i} for i in seeded])


@pytest.fixture
def chat(rig):
    return Chat(rig)


def test_the_next_main_turn_knows_once_and_only_what_was_said(chat):
    asked = chat.say("user", "is the oven on?")
    chat.say("user", "TOOL OUTPUT", author="approval")
    chat.say("system", "SYSTEM ROW")
    chat.say("assistant", "Yes, at 200.")
    turn = chat.turn("ok", trigger=asked)
    with chat.engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO tool_call_records (turn_id, bot_id, user_id, tool_name, arguments_json, result_text,
                                           created_at, call_id, iteration)
            VALUES (:turn, :bot, :user, 'oven', '{"secret_arg": 1}', 'RESULT', now(), 'c1', 1)
        """), {"turn": turn, "bot": chat.rig.bot, "user": chat.rig.user})
    assert chat.main() == "and now?"  # still open: nothing yet
    chat.end()
    sent = chat.main()
    assert sent.startswith("and now?\n\n[System notice: a side chat")
    assert "User: is the oven on?\n\nYou: Yes, at 200." in sent
    assert chat.side in sent and f"{turn} (1 calls)" in sent
    for hidden in ("TOOL OUTPUT", "SYSTEM ROW", "RESULT", "secret_arg"):
        assert hidden not in sent
    assert chat.main() == "and now?" == chat.main()


def test_only_a_turn_that_never_took_its_input_repeats_the_block(chat):
    chat.say("user", "side words")
    chat.end()
    assert "side words" in chat.main(status="error", reply="")
    assert "side words" in chat.main(status="aborted", reply="I was saying")
    assert "side words" not in chat.main()


def test_a_message_into_the_running_turn_carries_it_once(chat):
    running = chat.turn()
    assert chat.into(running)[1] is None  # still open
    chat.say("user", "side words")
    chat.end()
    message, carried = chat.into(running)
    assert carried.startswith("[System notice: a side chat") and "User: side words" in carried
    assert chat.into(running)[1] is None  # the one still waiting has it
    chat.settle(message, started=True)
    assert chat.into(running)[1] is None
    chat.settle(message, started=True)  # ``completed`` follows ``started``
    chat.finish(running)
    assert chat.main() == "and now?" == chat.main()


@pytest.mark.parametrize("fate", ["never heard of again", "cancelled"])
def test_a_message_the_running_turn_never_took_leaves_it_to_the_next(chat, fate):
    running = chat.turn()
    chat.say("user", "side words")
    chat.end()
    message, carried = chat.into(running)
    assert "side words" in carried
    if fate == "cancelled":
        chat.settle(message, started=False)
        message, carried = chat.into(running)  # the next message into the same turn
        assert "side words" in carried
    chat.finish(running, reply="the turn did other things")
    assert "side words" in chat.main()
    chat.settle(message, started=True)  # too late to matter
    assert chat.main() == "and now?"


def test_what_the_running_turn_itself_carried_is_not_sent_into_it(chat):
    chat.say("user", "first side")
    chat.end()
    running = chat.turn()
    ctx = SimpleNamespace(
        svc=chat.service, bot_id=chat.rig.bot, user_id=chat.rig.user, turn_log_id=running, user_prompt="hi",
        request=SimpleNamespace(inter_bot_delivery_id=None), thread_binding={"thread_session_id": chat.rig.session_id})
    assert "first side" in side_chat_carry.apply_ended_sides(ctx, chat.llm, [Message(role="user", content="hi")])[-1].content
    assert chat.into(running)[1] is None
    chat.side = side_chat.open_side(chat.engine, chat.rig.bot, chat.rig.user)[0]["session_id"]
    chat.say("user", "second side")
    chat.end()
    message, carried = chat.into(running)
    assert "second side" in carried and "first side" not in carried
    chat.settle(message, started=True)
    chat.finish(running)
    assert chat.main() == "and now?"


def test_a_message_into_another_conversation_carries_nothing(chat):
    chat.say("user", "side words")
    chat.end()
    assert chat.into(chat.turn(), session=str(uuid.uuid4()))[1] is None
    assert "side words" in chat.main()


def test_only_the_active_main_conversation_gets_it(chat):
    chat.say("user", "side words")
    chat.end()
    other = str(uuid.uuid4())
    with chat.engine.begin() as conn:
        conn.execute(text("INSERT INTO sessions (id, bot_id, user_id, status, started_at)"
                          " VALUES (:id, :bot, :user, 'archived', now())"),
                     {"id": other, "bot": chat.rig.bot, "user": chat.rig.user})
    assert "side words" not in chat.main(session=other)
    assert "side words" not in chat.main(lane="side")
    assert "side words" not in chat.main(prompt="/compact")
    assert "side words" in chat.main()


def test_a_main_that_started_fresh_midway_gets_only_the_rest(chat):
    chat.say("user", "early question")
    # The seed keeps the newest messages, so what it cut before this one is as gone as old main talk.
    seeded = chat.say("assistant", "early answer")
    chat.say("assistant", "late answer")
    chat.fresh_start(seeded)
    chat.end()
    sent = chat.main()
    assert "late answer" in sent
    assert "early" not in sent
    assert "late answer" not in chat.main()


@pytest.mark.parametrize("ended", [False, True])
def test_a_side_chat_the_seed_had_no_room_for_is_still_owed(chat, ended):
    chat.say("user", "side words")
    if ended:
        chat.end()
    chat.fresh_start(str(uuid.uuid4()))  # only a long main message fit
    if not ended:
        chat.end()
    assert "side words" in chat.main()
    assert chat.main() == "and now?"


def test_a_block_main_already_had_is_not_repeated_by_a_later_fresh_start(chat):
    chat.say("user", "side words")
    chat.end()
    assert "side words" in chat.main()
    chat.fresh_start()
    assert chat.main() == "and now?"


@pytest.mark.parametrize("role", ["assistant", "summary"])
def test_a_fresh_start_that_carries_the_side_chat_owes_nothing(chat, role):
    chat.say("user", "side words")
    seeded = chat.say(role, "all of it")
    chat.end()
    chat.fresh_start(seeded)
    assert chat.main() == "and now?"


def test_a_clean_start_leaves_the_side_chat_behind(chat):
    chat.say("user", "side words")
    chat.end()
    chat.fresh_start(clean=True)
    assert chat.main() == "and now?"


def test_side_chats_that_ended_before_this_existed_stay_quiet(chat):
    chat.say("user", "old words")
    with chat.engine.begin() as conn:
        side_chat._merge(conn, chat.side, {side_chat.SIDE_ENDED_AT: "2026-01-01T00:00:00+00:00"})
    assert chat.main() == "and now?"


def test_a_long_side_chat_is_summarized_with_its_latest_messages(chat, monkeypatch):
    summarized = []
    monkeypatch.setattr(side_chat_carry, "_summary", lambda _s, _b, _sid, rows: (
        summarized.extend(row.content for row in rows) or "SUMMARY " + "s" * 9000))
    chat.settings = {"history_tokens": 1000, "seed_message_max_chars": 600}
    for number in range(20):
        chat.say("user", f"message {number:02d} " + "x" * 300)
    long_id = chat.say("assistant", "START" + "y" * 5000 + "END")
    chat.end()
    sent = chat.main()
    assert "SUMMARY" in sent and "message 19" in sent and "message 00" not in sent
    assert f'messages_get_by_id "{long_id}"' in sent and "START" in sent and "END" in sent
    assert len(summarized) + sent.count("User: message") == 20
    assert len(sent) < 1000 * 4 + 1500  # the budget plus the fixed wording


def test_the_summary_survives_a_missing_model(chat, monkeypatch):
    monkeypatch.setattr("llm_bawt.service.history_summarizer.build_history_summarizer",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no model")))
    chat.settings["history_tokens"] = 800
    for number in range(16):
        chat.say("user", f"could you check item {number}? " + "x" * 300)
    chat.end()
    assert "Intent:" in chat.main()


def test_the_seeds_block_says_where_to_look(chat):
    asked = chat.say("user", "side question")
    row = SimpleNamespace(role="user", content="side question", session_id=chat.side, id=asked)
    (_, block), = side_chat.side_blocks([(row, row.content)], {chat.side}, {chat.side: "turn-1 (2 calls)"})
    assert chat.side in block and "turn-1 (2 calls)" in block and "messages_get" in block


def test_metadata_stays_json(chat):
    chat.say("user", "x")
    chat.end()
    chat.main()
    chat.main()
    with chat.engine.connect() as conn:
        meta = conn.execute(text("SELECT session_metadata FROM sessions WHERE id=:id"),
                            {"id": chat.side}).scalar_one()
    meta = json.loads(meta) if isinstance(meta, str) else meta
    assert meta["side_owed"] is False and meta["side_of"] == chat.rig.session_id
