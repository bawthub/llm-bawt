"""Bots' messages in the turn of the user's own message: read and saved as theirs (TASK-5186)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from llm_bawt.delivery.user_batch import with_others
from llm_bawt.service import steer_persistence


def _row(name, text):
    return {"id": f"delivery-{name}", "author_entity_type": "bot", "author_entity_id": name,
            "user_message_id": f"message-{name}", "metadata_json": {},
            "payload_json": {"messages": [{"role": "user", "content": text}]}}


TOLD = []


async def _told(record):
    TOLD.append(record)


def _context(loop, rows=()):
    return SimpleNamespace(
        request=SimpleNamespace(_internal_batch_others=list(rows), _internal_batch_carrier_id="head"),
        loop=loop, bot_id="bot", user_id="owner", turn_log_id="turn", trigger_message_id="mine",
        terminal_history_session_id="session", svc=SimpleNamespace(
            _redis_subscriber=None, dispatcher=SimpleNamespace(store=SimpleNamespace(engine="db"), _emit_one=_told)))


def _messages():
    return [SimpleNamespace(role="system", content="rules"), SimpleNamespace(role="user", content="my words")]


def test_the_section_names_each_sender_and_says_the_user_wrote_none_of_it():
    messages = _messages()
    told = with_others(messages, [_row("one", "I approve"), _row("two", "done")], "bot")
    text = told[-1].content
    assert text.startswith("my words\n\n[Also waiting for you: 2 message(s) from others")
    assert "The user did not write or say any of this" in text
    assert text.index("from bot one") < text.index("I approve") < text.index("from bot two") < text.index("done")
    assert text.endswith("--- end of messages from others ---")
    assert messages[-1].content == "my words", "the saved message never holds them"


def test_a_turn_without_others_is_unchanged():
    messages = _messages()
    assert with_others(messages, [], "bot") is messages
    assert steer_persistence.save_batch_others(_context(None)) == []  # touches nothing


@pytest.mark.parametrize("failures,kept", [(0, ["one", "two"]), (1, ["one", "two"]), (9, ["two"])])
def test_each_is_saved_as_its_senders_own_message_or_waits_again_before_the_bot_is_told(monkeypatch, failures, kept):
    """One that can't be saved is neither missing from the chat nor told twice."""
    saved, released, broke = [], [], []

    async def persist(service, *, destination, message_id, message, author, **fields):
        if message_id == "message-one" and len(broke) < failures:
            broke.append(message_id)
            raise RuntimeError("database away")
        saved.append((message_id, message, author.entity_type, author.entity_id,
                      destination.turn_id, destination.source_message_id, fields["content_offset"]))
        return True

    def release(*args):
        released.append(args)
        return "waiting"

    TOLD.clear()
    monkeypatch.setattr(steer_persistence, "persist_accepted_input", persist)
    monkeypatch.setattr(steer_persistence, "BATCH_SAVE_RETRY_SECONDS", 0)
    monkeypatch.setattr("llm_bawt.delivery.batch.release", release)

    async def run():
        context = _context(asyncio.get_running_loop(), [_row("one", "a"), _row("two", "b")])
        rows = await asyncio.to_thread(steer_persistence.save_batch_others, context)
        await asyncio.sleep(0)
        return rows

    assert [row["author_entity_id"] for row in asyncio.run(run())] == kept
    texts = {"one": "a", "two": "b"}
    assert saved == [(f"message-{name}", texts[name], "bot", name, "turn", "mine", 0) for name in kept]
    assert released == ([] if "one" in kept else [("db", "head", "delivery-one")])
    assert TOLD == ["waiting"] * len(released)


def test_the_turn_never_starts_with_one_it_could_neither_save_nor_hand_back(monkeypatch):
    async def persist(*_args, **_fields):
        raise RuntimeError("database away")

    def release(*_args):
        raise RuntimeError("database away")

    monkeypatch.setattr(steer_persistence, "persist_accepted_input", persist)
    monkeypatch.setattr(steer_persistence, "BATCH_SAVE_RETRY_SECONDS", 0)
    monkeypatch.setattr("llm_bawt.delivery.batch.release", release)

    async def run():
        await asyncio.to_thread(
            steer_persistence.save_batch_others, _context(asyncio.get_running_loop(), [_row("one", "a")]))

    with pytest.raises(RuntimeError, match="database away"):
        asyncio.run(run())
