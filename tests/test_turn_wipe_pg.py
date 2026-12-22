"""TASK-3808: wiping a turn also removes the input sent while it was running."""

from __future__ import annotations

import time
import uuid

import pytest
from sqlalchemy import text

from llm_bawt.memory.postgresql import PostgreSQLMemoryBackend
from llm_bawt.runtime_settings import BotProfileStore
from llm_bawt.service.tool_call_store import ToolCallStore
from llm_bawt.service.turn_wipe import wipe_turn
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration


class Chat:
    """One bot's rows. The hyphenated slug makes its partition key differ."""

    def __init__(self, config):
        self.bot = f"wipe-{uuid.uuid4().hex[:12]}"
        BotProfileStore(config).upsert({"slug": self.bot, "name": self.bot, "system_prompt": "fixture"})
        self.backend = PostgreSQLMemoryBackend(config, bot_id=self.bot)
        self.engine = self.backend.engine
        ToolCallStore(self.engine).ensure_schema()
        self.clock = time.time()

    def say(self, name, role="user", into=None):
        mid = f"{name}-{uuid.uuid4().hex[:8]}"
        self.clock += 1
        self.backend.add_message(mid, role, name, self.clock)
        if into:
            assert self.backend.set_interrupt_anchor(mid, into, 3)
        return mid

    def turn(self, trigger, reply=None):
        tid = f"turn-{uuid.uuid4().hex[:12]}"
        with self.engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO turn_logs (id, created_at, path, stream, status, bot_id, "
                "trigger_message_id, assistant_message_id) "
                "VALUES (:id, NOW(), '/test', TRUE, 'ok', :bot, :trigger, :reply)"),
                {"id": tid, "bot": self.bot, "trigger": trigger, "reply": reply})
        return tid

    def ids(self, table="messages"):
        with self.engine.connect() as conn:
            return set(conn.execute(text(f"SELECT id FROM {table} WHERE bot_id = :bot"),
                                    {"bot": self.backend.bot_id_sanitized}).scalars())


@pytest.fixture
def chat(private_app_pg):  # noqa: F811
    return Chat(private_app_pg)


def test_wipe_takes_mid_turn_input_and_leaves_neighbours(chat):
    q1, a1 = chat.say("q1"), chat.say("a1", "assistant")
    s1 = chat.say("s1", into=q1)
    q2 = chat.say("q2")
    s2, s3 = chat.say("s2", into=q2), chat.say("s3", into=q2)
    a2 = chat.say("a2", "assistant")
    q3, a3 = chat.say("q3"), chat.say("a3", "assistant")
    chat.turn(q1, a1)
    middle = chat.turn(q2, a2)
    chat.turn(q3, a3)

    result = wipe_turn(chat.engine, middle)

    assert set(result["message_ids"]) == {q2, s2, s3, a2}
    assert chat.ids() == {q1, s1, a1, q3, a3}


def test_wipe_takes_archived_mid_turn_input(chat):
    q, a = chat.say("q"), chat.say("a", "assistant")
    s = chat.say("s", into=q)
    with chat.engine.begin() as conn:
        conn.execute(text(
            "WITH gone AS (DELETE FROM messages WHERE bot_id = :bot AND id = :id RETURNING *) "
            "INSERT INTO forgotten_messages (bot_id, id, role, content, timestamp, interrupt_source_message_id) "
            "SELECT bot_id, id, role, content, timestamp, interrupt_source_message_id FROM gone"),
            {"bot": chat.backend.bot_id_sanitized,"id": s})

    assert wipe_turn(chat.engine, chat.turn(q, a))["archived_copies_deleted"] == 1
    assert chat.ids() == chat.ids("forgotten_messages") == set()


def test_shared_trigger_keeps_its_mid_turn_input(chat):
    q = chat.say("q")
    s, first, second = chat.say("s", into=q), chat.say("a1", "assistant"), chat.say("a2", "assistant")
    failed = chat.turn(q, first)
    chat.turn(q, second)

    assert wipe_turn(chat.engine, failed)["message_ids"] == [first]
    assert chat.ids() == {q, s, second}


def test_mid_turn_input_that_started_its_own_turn_stays(chat):
    q = chat.say("q")
    own, folded = chat.say("own", into=q), chat.say("folded", into=q)
    a, own_reply = chat.say("a", "assistant"), chat.say("own-reply", "assistant")
    first = chat.turn(q, a)
    chat.turn(own, own_reply)

    assert set(wipe_turn(chat.engine, first)["message_ids"]) == {q, folded, a}
    assert chat.ids() == {own, own_reply}


def test_wipe_drops_summary_derived_from_mid_turn_input(chat):
    q, a = chat.say("q"), chat.say("a", "assistant")
    s, other = chat.say("s", into=q), chat.say("other")
    summary = chat.say("summary", "summary")
    with chat.engine.begin() as conn:
        conn.execute(text(
            "UPDATE messages SET summary_metadata = jsonb_build_object('message_ids', "
            "jsonb_build_array(CAST(:s AS text), CAST(:other AS text))) WHERE bot_id = :bot AND id = :id"),
            {"s": s, "other": other, "bot": chat.backend.bot_id_sanitized,"id": summary})

    result = wipe_turn(chat.engine, chat.turn(q, a))

    assert result["summaries_deleted"] == 1 and result["messages_resummarize"] == 1
    assert chat.ids() == {other}
