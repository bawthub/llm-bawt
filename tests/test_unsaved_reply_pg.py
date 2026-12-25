"""TASK-4223: a stopped reply that only its turn log holds can be deleted, and stays deleted."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from llm_bawt.service.routes.turn_logs import _hidden_message_ids
from llm_bawt.service.turn_wipe import wipe_turn
from llm_bawt.service.unsaved_reply import ReplyNotSettled, hide_unsaved_reply
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)
from tests.test_turn_wipe_pg import Chat

pytestmark = pytest.mark.integration

OWNER = "sample-user"


@pytest.fixture
def chat(private_app_pg):  # noqa: F811
    c = Chat(private_app_pg)
    c.session = str(uuid.uuid4())
    with c.engine.begin() as conn:
        conn.execute(text("INSERT INTO sessions (id, bot_id, user_id, started_at, status) "
                          "VALUES (:id, :bot, :user, NOW(), 'active')"),
                     {"id": c.session, "bot": c.bot, "user": OWNER})
    return c


def stopped(chat, *, ended=True, said=None):
    """A stopped turn whose reply has no message row: (turn id, prompt id, reply id)."""
    prompt, reply = chat.say("q"), str(uuid.uuid4())
    turn = chat.turn(prompt, reply, status="aborted" if ended else "cancelling", ended=ended)
    with chat.engine.begin() as conn:
        conn.execute(text("UPDATE messages SET session_id = :s WHERE id = :id"), {"s": chat.session, "id": prompt})
        conn.execute(text("UPDATE turn_logs SET user_id = :u, reasoning = 'thinking', response_text = :said "
                          "WHERE id = :id"), {"u": OWNER, "said": said, "id": turn})
    return turn, prompt, reply


def hidden(chat, turn, prompt, reply):
    row = SimpleNamespace(id=turn, bot_id=chat.bot, trigger_message_id=prompt, assistant_message_id=reply)
    return {mid for _, mid in _hidden_message_ids(SimpleNamespace(engine=chat.engine), [row])}


def test_a_deleted_reply_is_flagged_and_its_prompt_is_not(chat):
    turn, prompt, reply = stopped(chat)
    assert hidden(chat, turn, prompt, reply) == set()

    assert hide_unsaved_reply(chat.engine, chat.bot, reply, OWNER) == {"turn_id": turn, "user_id": OWNER}

    assert hidden(chat, turn, prompt, reply) == {reply}
    assert chat.ids() == {prompt}
    # Deleting it again from another window finds nothing left to do.
    assert hide_unsaved_reply(chat.engine, chat.bot, reply, OWNER) is None


@pytest.mark.parametrize("state", [{"ended": False}, {"said": "Some text"}])
def test_a_reply_that_may_still_be_saved_is_refused(chat, state):
    turn, prompt, reply = stopped(chat, **state)
    with pytest.raises(ReplyNotSettled):
        hide_unsaved_reply(chat.engine, chat.bot, reply, OWNER)
    assert hidden(chat, turn, prompt, reply) == set()


def test_unknown_ids_and_other_users_replies_are_not_found(chat):
    turn, prompt, reply = stopped(chat)
    assert hide_unsaved_reply(chat.engine, chat.bot, str(uuid.uuid4()), OWNER) is None
    assert hide_unsaved_reply(chat.engine, chat.bot, reply, "other-user") is None
    assert hidden(chat, turn, prompt, reply) == set()


def test_restoring_brings_it_back_without_an_empty_message(chat):
    turn, prompt, reply = stopped(chat)
    hide_unsaved_reply(chat.engine, chat.bot, reply, OWNER)
    assert chat.backend.ignore_message_by_id(prompt) is True

    assert chat.backend.restore_ignored_messages(user_id="other-user") == 0
    assert hidden(chat, turn, prompt, reply) == {prompt, reply}
    assert chat.backend.restore_ignored_messages(user_id=OWNER) == 2

    assert hidden(chat, turn, prompt, reply) == set()
    assert chat.ids() == {prompt}


def test_wiping_the_turn_takes_the_marker(chat):
    turn, prompt, reply = stopped(chat)
    hide_unsaved_reply(chat.engine, chat.bot, reply, OWNER)
    wipe_turn(chat.engine, turn)
    assert chat.ids("forgotten_messages") == set()
