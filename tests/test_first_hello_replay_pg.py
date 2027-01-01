"""TASK-5043: BawtHub's request for the first hello is never replayed as the person's words."""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from llm_bawt.delivery.notice import send_system_notice
from llm_bawt.delivery.store import InterBotDeliveryStore
from llm_bawt.memory.history import HistoryManager
from llm_bawt.memory.postgresql import PostgreSQLShortTermManager
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)
from tests.setting_doubles import settings_reader

pytestmark = pytest.mark.integration
USER = "sam"
ASK, HELLO = "[First hello]\nSay hello and offer the tour.", "Hi Sam! I'm Rowan."
QUESTION, ANSWER = "What can you do?", "Plenty."


@pytest.fixture
def chat(private_app_pg):  # noqa: F811
    """A first chat: the stored request and its hello, then one real exchange."""
    bot = "hello_" + uuid.uuid4().hex[:12]
    backend = PostgreSQLShortTermManager(private_app_pg, bot_id=bot)
    session = backend.get_or_create_active_session(bot_id=bot, user_id=USER)
    sent, _ = send_system_notice(
        InterBotDeliveryStore(private_app_pg), bot, ASK, key=f"first-hello:{USER}", kind="FIRST_HELLO",
        user=USER, metadata={"first_hello": True})
    table, engine = backend._messages_table_name, backend._backend.engine

    def add(role, content, at, *, id=None, meta=None):
        id = id or str(uuid.uuid4())
        with engine.begin() as conn:
            conn.execute(text(f"""INSERT INTO {table} (id, bot_id, role, content, timestamp, session_id, summary_metadata)
                VALUES (:id, :bot, :role, :content, :at, :session, CAST(:meta AS jsonb))"""),
                {"id": id, "bot": bot, "role": role, "content": content, "at": at, "session": session,
                 "meta": json.dumps(meta) if meta else None})
        return id

    ids = [add("user", ASK, 1000.0, id=sent.user_message_id), add("assistant", HELLO, 1001.0),
           add("user", QUESTION, 1002.0), add("assistant", ANSWER, 1003.0)]

    def context(delivery="seed", *, load=None, then=None, **options):
        history = HistoryManager(
            client=None, config=SimpleNamespace(HISTORY_FILE=None, SYSTEM_MESSAGE="system"), db_backend=backend,
            bot_id=bot, user_id=USER, settings_getter=settings_reader(
                {"summary_count": 3, "history_tokens": 12000, "history_max_age_hours": 0}))
        history.load_history(**(load or {}))
        if then:
            then(history.messages)
        payload = history.build_context_payload(delivery=delivery, max_tokens=50_000, **options)
        rows = payload.seed_messages if delivery == "seed" else payload.inline_history
        return [(m.role, m.content) for m in rows]

    return SimpleNamespace(backend=backend, engine=engine, table=table, session=session, sent=sent, ids=ids,
                           add=add, context=context)


REAL = [("assistant", HELLO), ("user", QUESTION), ("assistant", ANSWER)]


@pytest.mark.parametrize("load", ["full", "window", "thread"])
@pytest.mark.parametrize("delivery", ["seed", "inline"])
def test_a_later_chat_carries_the_hello_but_not_the_request_for_it(chat, load, delivery):
    how = {"full": {}, "window": {"window": (12000, 3)}, "thread": {"session_id": chat.session}}[load]
    assert chat.context(delivery, load=how) == REAL
    # The chat itself still shows every row.
    assert [m.content for m in chat.backend.get_messages(user_id=USER)][0] == ASK


def test_new_opens_a_summary_back_into_its_messages_without_the_request(chat):
    with chat.engine.begin() as conn:
        conn.execute(text(f"UPDATE {chat.table} SET summarized = TRUE WHERE id = ANY(:ids)"), {"ids": chat.ids})
    chat.add("summary", "They met.", 1003.0, meta={
        "message_ids": chat.ids, "session_start": 1000.0, "session_end": 1003.0})
    assert chat.context() == REAL


def test_the_turn_that_says_hello_still_gets_its_request(chat):
    with chat.engine.begin() as conn:
        conn.execute(text(f"DELETE FROM {chat.table} WHERE id = ANY(:ids)"), {"ids": chat.ids[1:]})
    assert chat.context("inline") == [("user", ASK)]


def test_a_message_sent_during_the_hello_is_carried(chat):
    waiting = "Help me get your reports on my phone"
    chat.add("user", waiting, 1000.5)
    assert ("user", waiting) in chat.context()


def test_a_person_typing_the_same_words_is_kept(chat):
    chat.add("user", ASK, 1004.0)
    assert chat.context() == [*REAL, ("user", ASK)]


def test_a_row_that_also_holds_other_waiting_messages_is_kept(chat):
    with chat.engine.begin() as conn:
        conn.execute(text("""UPDATE inter_bot_deliveries SET metadata_json = metadata_json
            || jsonb_build_object('batch_member_ids', jsonb_build_array('another')) WHERE id = :id"""),
            {"id": chat.sent.id})
    assert chat.context() == [("user", ASK), *REAL]
