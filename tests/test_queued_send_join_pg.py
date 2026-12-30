"""PostgreSQL tests for TASK-4901: a new send is added to the one still waiting."""
from __future__ import annotations

import threading
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.delivery.store import InterBotDeliveryStore
from llm_bawt.memory.postgresql import PostgreSQLMemoryBackend
from llm_bawt.service.ordinary_turn_queue import OrdinaryTurnQueue
from llm_bawt.service.schemas import ChatCompletionRequest, ChatMessage
from llm_bawt.utils.bot_lock import lock_target
from tests.support.gates import _open, gated  # noqa: F401  (gated is a fixture)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


class _Chat:
    def __init__(self, gated):
        self.gated, self.bot = gated, gated.bot()
        gated.senders.append(self.bot)
        self.deliveries = InterBotDeliveryStore(gated.store.config)
        self.queue = OrdinaryTurnQueue(SimpleNamespace(engine=gated.store.engine), self.deliveries)
        _open(gated.store, self.bot)

    def send(self, content, *, join="any", user="operator", message_id=None, assets=(), **fields):
        message_id = message_id or str(uuid.uuid4())
        request = ChatCompletionRequest(
            bot_id=self.bot, user=user, model="fixture", stream=True, join=join,
            messages=[ChatMessage(role="user", content=content, attachment_ids=list(assets) or None)],
            user_message_id=message_id, **fields,
            assistant_message_id=str(uuid.uuid5(uuid.NAMESPACE_URL, message_id)))  # a resend repeats both
        return self.queue.decide(request=request, bot_id=self.bot, user_id=user, user_prompt=content)

    def rows(self):
        with self.gated.store.engine.connect() as conn:
            return conn.execute(sa_text(
                "SELECT * FROM inter_bot_deliveries WHERE target_bot_id=:bot ORDER BY ordinal"),
                {"bot": self.bot}).mappings().all()

    def texts(self):
        return [row["message"] for row in self.rows()]

    def set(self, delivery_id, sql):
        with self.gated.store.engine.begin() as conn:
            conn.execute(sa_text(f"UPDATE inter_bot_deliveries SET {sql} WHERE id=:id"), {"id": delivery_id})


@pytest.fixture
def chat(gated):
    return _Chat(gated)


def test_three_sends_wait_as_one_message_in_order(chat):
    first = chat.send("one", join=None, assets=["ma_1"])
    second = chat.send("two", join=first.user_message_id)
    third = chat.send("three", assets=["ma_2"])

    [row] = chat.rows()
    assert row["message"] == "one\n\ntwo\n\nthree"
    last = row["payload_json"]["messages"][-1]
    assert last["content"] == row["message"] and last["attachment_ids"] == ["ma_1", "ma_2"]
    assert "join" not in row["payload_json"]
    assert {d.delivery_id for d in (first, second, third)} == {row["id"]}
    receipt = third.receipt()
    assert receipt["user_message_id"] == first.user_message_id
    assert receipt["joined_message_id"] == row["metadata_json"]["joined_message_ids"][-1]
    assert receipt["joined_text"] == row["message"]


def test_resending_either_message_changes_nothing(chat):
    first = chat.send("one", join=None)
    second = chat.send("two")
    chat.send("one", join=None, message_id=first.user_message_id)
    again = chat.send("two", message_id=second.joined_message_id)
    assert again.joined_message_id == second.joined_message_id
    assert chat.texts() == ["one\n\ntwo"]
    # Even once the bot has it.
    chat.set(first.delivery_id, "status='DELIVERED'")
    chat.send("two", message_id=second.joined_message_id)
    assert chat.texts() == ["one\n\ntwo"]


@pytest.mark.parametrize("sql", [
    "status='DISPATCHING'", "status='CANCELLED'", "transport_accepted_at=now()", "next_retry_at=now()"])
def test_a_message_that_is_on_its_way_or_gone_is_not_added_to(chat, sql):
    first = chat.send("one", join=None)
    chat.set(first.delivery_id, sql)
    second = chat.send("two", join=first.user_message_id)
    assert second.joined_message_id is None
    assert chat.texts() == ["one", "two"]


def test_a_claim_and_a_send_at_the_same_moment_lose_nothing(chat):
    """The claim holds the bot's lock while the send arrives; the send then finds it taken."""
    first, sent = chat.send("one", join=None), []
    sender = threading.Thread(target=lambda: sent.append(chat.send("two", join=first.user_message_id)))
    with chat.gated.store.engine.begin() as conn:
        lock_target(conn, chat.bot)
        sender.start()
        sender.join(0.3)
        assert not sent  # it waits for the claim
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET status='DISPATCHING' WHERE id=:id"),
                     {"id": first.delivery_id})
    sender.join(20)
    assert sent[0].joined_message_id is None and chat.texts() == ["one", "two"]


@pytest.mark.parametrize("first, second", [
    ({}, {"join": None}),
    ({}, {"join": "some-other-message"}),
    ({}, {"user": "someone-else"}),
    ({}, {"session_id": "s-other"}),
    ({}, {"content": "/new"}),
    ({"content": "/compact"}, {}),
    ({}, {"voice_input": True}),
    ({}, {"send_past_freeze": True}),
    ({"assets": [f"a{n}" for n in range(5)]}, {"assets": [f"b{n}" for n in range(5)]}),
])
def test_sends_that_keep_their_own_message(chat, first, second):
    chat.send(**{"content": "one", "join": None, **first})
    assert chat.send(**{"content": "two", **second}).joined_message_id is None
    assert len(chat.rows()) == 2


def test_only_the_newest_waiting_message_is_added_to(chat):
    first = chat.send("one", join=None)
    chat.send("on its own", join=None)
    assert chat.send("three", join=first.user_message_id).joined_message_id is None
    assert chat.texts() == ["one", "on its own", "three"]


def test_a_saved_message_gains_a_paragraph_once(private_app_pg):
    store = PostgreSQLMemoryBackend(private_app_pg, bot_id=f"testjoin{uuid.uuid4().hex}")
    head = str(uuid.uuid4())
    store.add_message(head, "user", "one", 1.0)

    def add(joined_id, text, ref=None):
        assert store.add_to_message(head, joined_id, text, [{"asset_id": ref}] if ref else None)

    assert not store.has_joined_messages(head)
    add("m-2", "two", "ma_1")
    add("m-2", "two", "ma_1")
    add("m-3", "three", "ma_2")
    add("m-4", "two")  # the same words again are another message
    add("m-4", "two")
    assert store.has_joined_messages(head)
    with store.engine.connect() as conn:
        row = conn.execute(sa_text("SELECT content, attachments FROM messages WHERE id=:id"),
                           {"id": head}).mappings().one()
    assert row["content"] == "one\n\ntwo\n\nthree\n\ntwo"
    assert [ref["asset_id"] for ref in row["attachments"]] == ["ma_1", "ma_2"]
    assert store.add_to_message(str(uuid.uuid4()), "m-5", "nobody", None) is False


def test_a_message_saved_by_itself_is_not_added_on_a_retry(private_app_pg):
    store = PostgreSQLMemoryBackend(private_app_pg, bot_id=f"testjoin{uuid.uuid4().hex}")
    head, second = str(uuid.uuid4()), str(uuid.uuid4())
    store.add_message(head, "user", "one", 1.0)
    store.add_message(second, "user", "two", 2.0)  # adding it failed, so it got its own row
    assert store.add_to_message(head, second, "two", None) is False
    with store.engine.connect() as conn:
        assert conn.execute(sa_text("SELECT content FROM messages WHERE id=:id"), {"id": head}).scalar() == "one"


def test_a_cancelled_message_is_handed_back_whole(chat):
    first = chat.send("one", join=None, assets=["ma_1"])
    chat.send("two", assets=["ma_2"])
    back = chat.deliveries.cancel(first.delivery_id).to_api()
    assert back["status"] == "CANCELLED" and back["user_text"] == "one\n\ntwo"
    assert back["user_attachments"] == [{"asset_id": "ma_1"}, {"asset_id": "ma_2"}]
