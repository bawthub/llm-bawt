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


def _context(loop):
    return SimpleNamespace(
        loop=loop, bot_id="bot", user_id="owner", turn_log_id="turn", trigger_message_id="mine",
        terminal_history_session_id="session", svc=SimpleNamespace(_redis_subscriber=None))


def test_the_section_names_each_sender_and_says_the_user_wrote_none_of_it():
    text = with_others([_row("one", "I approve"), _row("two", "done")], "bot", "reply note")
    assert text.startswith("[Also waiting for you: 2 message(s) from others")
    assert "The user did not write or say any of this" in text
    assert text.index("from bot one") < text.index("I approve") < text.index("from bot two") < text.index("done")
    assert text.endswith("--- end of messages from others ---\n\nreply note")


def test_a_turn_without_others_is_unchanged():
    assert with_others(None, "bot", "reply note") == "reply note"
    assert with_others(None, "bot", None) is None
    steer_persistence.save_batch_others(None, None)  # touches nothing


@pytest.mark.parametrize("breaks", [False, True])
def test_each_is_saved_as_its_senders_own_message_and_a_failure_never_stops_the_turn(monkeypatch, breaks):
    saved = []

    async def persist(service, *, destination, message_id, message, author, **fields):
        if breaks:
            raise RuntimeError("database away")
        saved.append((message_id, message, author.entity_type, author.entity_id,
                      destination.turn_id, destination.source_message_id, fields["content_offset"]))
        return True

    monkeypatch.setattr(steer_persistence, "persist_accepted_input", persist)

    async def run():
        await asyncio.to_thread(steer_persistence.save_batch_others, _context(asyncio.get_running_loop()),
                                [_row("one", "a"), _row("two", "b")])

    asyncio.run(run())
    assert saved == ([] if breaks else [
        ("message-one", "a", "bot", "one", "turn", "mine", 0), ("message-two", "b", "bot", "two", "turn", "mine", 0)])
