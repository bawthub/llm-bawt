"""Bots' messages in the turn of the user's own message: read and saved as theirs (TASK-5186)."""

from __future__ import annotations

import asyncio
import time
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
    assert text.startswith("--- from the user ---\nmy words\n\n--- end of the user's message ---\n\n"
                           "[Also waiting for you: 2 message(s) from others")
    assert "The user did not write or say any of this" in text
    assert text.index("from bot one") < text.index("I approve") < text.index("from bot two") < text.index("done")
    assert text.endswith("--- end of messages from others ---")
    assert messages[-1].content == "my words", "the saved message never holds them"


def test_a_turn_without_others_is_unchanged():
    messages = _messages()
    assert with_others(messages, [], "bot") is messages
    assert steer_persistence.save_batch_others(_context(None)) == []  # touches nothing


class _Chat:
    """The bot's conversation: what is saved, and how each write goes."""

    def __init__(self, monkeypatch, write=None, readable=True):
        self.saved, self.released, self.published = [], [], []
        chat = self

        class Timeline:
            def __init__(self, _service, *, message_id, **_fields):
                self.message_id = message_id

            def is_saved(self):
                if not readable:
                    raise RuntimeError("database away")
                return any(row[0] == self.message_id for row in chat.saved)

            def saved_offset(self):
                return None

            async def publish(self, _subscriber):
                chat.published.append(self.message_id)

        def persist(_service, *, destination, message_id, message, author, content_offset, **_fields):
            row = (message_id, message, author.entity_type, author.entity_id,
                   destination.turn_id, destination.source_message_id, content_offset)
            if write is not None:
                write(row, self.saved)
            self.saved.append(row)
            return True

        def release(*args):
            if not readable:
                raise RuntimeError("database away")
            self.released.append(args)
            return "waiting"

        TOLD.clear()
        monkeypatch.setattr("llm_bawt.service.steer_timeline.SteerTimeline", Timeline)
        monkeypatch.setattr(steer_persistence, "persist_input_history", persist)
        monkeypatch.setattr(steer_persistence, "BATCH_SAVE_RETRY_SECONDS", 0)
        monkeypatch.setattr("llm_bawt.delivery.batch.release", release)

    def save(self, *rows):
        async def run():
            kept = await asyncio.to_thread(
                steer_persistence.save_batch_others, _context(asyncio.get_running_loop(), rows))
            await asyncio.sleep(0.01)
            return [row["author_entity_id"] for row in kept]
        return asyncio.run(run())


@pytest.mark.parametrize("failures,kept", [(0, ["one", "two"]), (1, ["one", "two"]), (9, ["two"])])
def test_each_is_saved_as_its_senders_own_message_or_waits_again_before_the_bot_is_told(monkeypatch, failures, kept):
    """One that can't be saved is neither missing from the chat nor told twice."""
    broke = []

    def write(row, _saved):
        if row[0] == "message-one" and len(broke) < failures:
            broke.append(row)
            raise RuntimeError("database away")

    chat = _Chat(monkeypatch, write)
    assert chat.save(_row("one", "a"), _row("two", "b")) == kept
    texts = {"one": "a", "two": "b"}
    assert chat.saved == [(f"message-{name}", texts[name], "bot", name, "turn", "mine", 0) for name in kept]
    assert chat.published == [f"message-{name}" for name in kept]
    assert chat.released == ([] if "one" in kept else [("db", "head", "delivery-one")])
    assert TOLD == ["waiting"] * len(chat.released)


def test_one_whose_write_raised_after_it_was_saved_stays_in_this_turn(monkeypatch):
    def write(row, saved):
        saved.append(row)
        raise RuntimeError("connection lost after the commit")

    chat = _Chat(monkeypatch, write)
    assert chat.save(_row("one", "a")) == ["one"]
    assert chat.released == []


def test_a_slow_write_is_waited_for_and_never_handed_back(monkeypatch):
    """Nothing is decided while a write is still running: it could be saved after the message was released."""
    running = []

    def write(_row, _saved):
        running.append(True)
        time.sleep(0.2)
        running.pop()

    chat = _Chat(monkeypatch, write)
    assert chat.save(_row("one", "a")) == ["one"]
    assert (running, chat.released, len(chat.saved)) == ([], [], 1)


def test_a_slow_or_broken_publish_does_not_hold_or_undo_the_turn(monkeypatch):
    chat = _Chat(monkeypatch)
    release = asyncio.Event()

    async def publish(_ctx, _rows):
        await release.wait()

    monkeypatch.setattr(steer_persistence, "_publish_batch_others", publish)
    assert chat.save(_row("one", "a")) == ["one"]
    assert chat.released == []


def test_the_turn_never_starts_with_one_it_could_neither_save_nor_hand_back(monkeypatch):
    def write(_row, _saved):
        raise RuntimeError("database away")

    chat = _Chat(monkeypatch, write, readable=False)
    with pytest.raises(RuntimeError, match="database away"):
        chat.save(_row("one", "a"))
